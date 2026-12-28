"""
HRSeek Vector Service
Gap 1: BM25 + Dense Hybrid Retrieval with RRF Fusion + Cross-Encoder Reranker
Gap 2: ChromaDB persistent vector store (replaces in-memory numpy)
Gap 4: RAPTOR hierarchical chunking (solves Blinkered Chunk Effect)
"""
import os, re, math, logging, threading
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

# Globals (lazy-loaded)
_chroma_client = None
_col_employees = None
_col_raptor = None
_embed_model = None
_reranker = None
_bm25_index = None
_bm25_docs: List[str] = []
_bm25_ids: List[str] = []
_embed_failed = False          # don't retry a failing model download on every query

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]|[a-z0-9]")


def _tokenize(text: str) -> List[str]:
    """Lower-case word tokens with punctuation stripped, so 'Python,' in a profile matches the query 'python'.
    Keeps C++, C#, node.js, scikit-learn style tokens intact."""
    return _TOKEN_RE.findall((text or "").lower())

RRF_K = int(os.getenv("RRF_CONSTANT", "60"))
BM25_K = int(os.getenv("BM25_TOP_K", "20"))
DENSE_K = int(os.getenv("DENSE_TOP_K", "20"))
RERANK_K = int(os.getenv("RERANKER_TOP_K", "5"))


def _get_embed_model():
    global _embed_model, _embed_failed
    if _embed_model is None and not _embed_failed:
        for model_name in ["BAAI/bge-small-en-v1.5", "all-MiniLM-L6-v2"]:
            try:
                from sentence_transformers import SentenceTransformer
                _embed_model = SentenceTransformer(model_name)
                logger.info(f"✅ Embedding model loaded: {model_name}")
                break
            except Exception as e:
                logger.warning(f"Could not load {model_name}: {e}")
        if _embed_model is None:
            _embed_failed = True
            logger.error("❌ No embedding model could be loaded (first run needs internet to download it). "
                         "Search continues with BM25 keyword retrieval only.")
    return _embed_model


def _get_chroma():
    global _chroma_client, _col_employees, _col_raptor
    if _chroma_client is None:
        try:
            import chromadb
            persist = os.getenv("CHROMA_PERSIST_DIR") or os.path.join(_BACKEND_DIR, "chroma_db")
            if not os.path.isabs(persist):
                persist = os.path.join(_BACKEND_DIR, persist)
            _chroma_client = chromadb.PersistentClient(path=persist)
            _col_employees = _chroma_client.get_or_create_collection(
                name="hrseek_employees", metadata={"hnsw:space": "cosine"})
            _col_raptor = _chroma_client.get_or_create_collection(
                name="hrseek_raptor", metadata={"hnsw:space": "cosine"})
            logger.info("✅ ChromaDB initialized (persistent)")
        except Exception as e:
            logger.error(f"ChromaDB init failed: {e}")
    return _col_employees, _col_raptor


def _get_reranker():
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
            logger.info("✅ Cross-encoder reranker loaded")
        except Exception as e:
            logger.warning(f"Reranker unavailable: {e}")
    return _reranker


def _get_bm25():
    global _bm25_index
    if _bm25_index is None and _bm25_docs:
        try:
            from rank_bm25 import BM25Okapi
            tokenized = [_tokenize(doc) for doc in _bm25_docs]
            _bm25_index = BM25Okapi(tokenized)
            logger.info(f"✅ BM25 index built: {len(_bm25_docs)} docs")
        except Exception as e:
            logger.warning(f"BM25 build failed: {e}")
    return _bm25_index


def _build_raptor_summary(employee_id: str, profile_text: str, skills: List[str]) -> str:
    """
    Gap 4 / RAPTOR Level-2: Build a department-level cluster summary.
    In production, cluster embeddings with k-means and summarize with LLM.
    Here: structured abstractive summary that preserves key attributes.
    """
    skills_str = ", ".join(skills[:5]) if skills else "various skills"
    lines = {line.split(":")[0].strip(): line.split(":", 1)[1].strip()
             for line in profile_text.split("\n") if ":" in line}
    role = lines.get("Job Role", "Unknown").split("|")[0].strip()
    dept = lines.get("Job Role", "").split("|")[1].strip() if "|" in lines.get("Job Role", "") else lines.get("Department", "Unknown")
    exp = lines.get("Total Work Experience", "0 years")
    perf = lines.get("Performance Rating", "High")
    avail = lines.get("Availability", "Available")
    return (
        f"RAPTOR Summary [{employee_id}]: {role} in {dept} with {exp} experience. "
        f"Key capabilities: {skills_str}. Performance level: {perf}. Status: {avail}. "
        f"This profile covers skills, projects, satisfaction metrics, and availability for talent matching."
    )


def _meta_for(emp) -> Dict[str, Any]:
    """ChromaDB rejects None metadata values, so every field gets a safe default."""
    skills_list = emp.skills.split("|") if emp.skills else []
    return {
        "employee_id": emp.employee_id,
        "department": emp.department or "",
        "job_role": emp.job_role or "",
        "job_level": int(emp.job_level or 0),
        "availability": emp.availability_status or "available",
        "performance": int(emp.performance_rating or 0),
        "skills": ",".join(skills_list[:10]),
        "chunk_type": "level1",
    }


def _reset_collections():
    """Drop and recreate both collections (used for a clean rebuild)."""
    global _col_employees, _col_raptor
    for name in ("hrseek_employees", "hrseek_raptor"):
        try:
            _chroma_client.delete_collection(name)
        except Exception:
            pass
    _col_employees = _chroma_client.get_or_create_collection(name="hrseek_employees", metadata={"hnsw:space": "cosine"})
    _col_raptor = _chroma_client.get_or_create_collection(name="hrseek_raptor", metadata={"hnsw:space": "cosine"})


def get_index_status() -> Dict[str, Any]:
    col, raptor = (_col_employees, _col_raptor)
    try:
        c1 = col.count() if col is not None else 0
        c2 = raptor.count() if raptor is not None else 0
    except Exception:
        c1 = c2 = -1
    return {"bm25_docs": len(_bm25_docs), "chroma_docs": c1, "raptor_docs": c2,
            "embedding_model_loaded": _embed_model is not None}


def init_vector_store(force: bool = False):
    """Build the search indexes from the SQL database.
    1) BM25 keyword index — ALWAYS built from SQL, so chat works even if the embedding model can't load.
    2) ChromaDB dense + RAPTOR indexes — rebuilt whenever they don't match the SQL row count (or force=True)."""
    global _bm25_docs, _bm25_ids, _bm25_index

    from services.db_service import SessionLocal
    from models.db_models import Employee
    db = SessionLocal()
    try:
        employees = db.query(Employee).all()
        # Make sure every row has its RAG text (repairs rows created without one)
        from services.db_service import build_profile_document
        fixed = 0
        for e in employees:
            if not e.profile_document:
                e.profile_document = build_profile_document(e)
                fixed += 1
        if fixed:
            db.commit()
            employees = db.query(Employee).all()      # commit expired the objects — reload them
        rows = [e for e in employees if e.profile_document]
        db.expunge_all()                              # keep loaded values usable after the session closes
    finally:
        db.close()

    if not rows:
        logger.warning("No employees found in DB for vector indexing")
        return

    with _index_lock:
        _bm25_docs = [e.profile_document for e in rows]
        _bm25_ids = [e.employee_id for e in rows]
        _bm25_index = None
    _get_bm25()
    logger.info(f"✅ BM25 keyword index ready: {len(rows)} employees")

    col, raptor = _get_chroma()
    model = _get_embed_model()
    if col is None or model is None:
        logger.warning("Dense index unavailable — running with BM25 keyword search only")
        return

    try:
        if not force and col.count() == len(rows) and raptor.count() == len(rows):
            logger.info(f"✅ ChromaDB already in sync ({len(rows)} docs)")
            return
        logger.info(f"🔄 Rebuilding ChromaDB (SQL has {len(rows)} employees, Chroma had {col.count()}) …")
        _reset_collections()
        col, raptor = _col_employees, _col_raptor

        BATCH = 100
        ok_docs = 0
        for i in range(0, len(rows), BATCH):
            chunk = rows[i:i + BATCH]
            docs = [e.profile_document for e in chunk]
            ids = [e.employee_id for e in chunk]
            metas = [_meta_for(e) for e in chunk]
            summaries = [_build_raptor_summary(e.employee_id, e.profile_document,
                                               e.skills.split("|") if e.skills else []) for e in chunk]
            try:
                emb = model.encode(docs, normalize_embeddings=True).tolist()
                col.add(documents=docs, embeddings=emb, ids=ids, metadatas=metas)
                r_emb = model.encode(summaries, normalize_embeddings=True).tolist()
                raptor.add(documents=summaries, embeddings=r_emb, ids=[f"RAPTOR_{x}" for x in ids],
                           metadatas=[{"employee_id": e.employee_id, "department": e.department or "",
                                       "chunk_type": "level2_raptor"} for e in chunk])
                ok_docs += len(chunk)
            except Exception as be:
                logger.error(f"Indexing batch {i}-{i + len(chunk)} failed: {be}")
        logger.info(f"✅ Vector store initialized: {ok_docs}/{len(rows)} docs + RAPTOR summaries")
    except Exception as e:
        logger.error(f"Vector store init error: {e}")


_index_lock = threading.Lock()


def index_employee(emp) -> bool:
    """Add or update ONE employee in ChromaDB (level-1 + RAPTOR) and the BM25 index, live,
    so newly registered / edited employees are searchable immediately without a restart."""
    global _bm25_docs, _bm25_ids, _bm25_index
    if not emp.profile_document:
        return False
    col, raptor = _get_chroma()
    model = _get_embed_model()
    skills_list = emp.skills.split("|") if emp.skills else []

    with _index_lock:
        # BM25 (in-memory) — works even if the dense models are unavailable
        if emp.employee_id in _bm25_ids:
            _bm25_docs[_bm25_ids.index(emp.employee_id)] = emp.profile_document
        else:
            _bm25_docs.append(emp.profile_document)
            _bm25_ids.append(emp.employee_id)
        _bm25_index = None          # rebuilt lazily on the next search

        if col is None or model is None:
            logger.warning(f"Dense index unavailable — {emp.employee_id} only added to BM25")
            return False
        try:
            emb = model.encode([emp.profile_document], normalize_embeddings=True).tolist()
            col.upsert(
                documents=[emp.profile_document], embeddings=emb, ids=[emp.employee_id],
                metadatas=[_meta_for(emp)],
            )
            summary = _build_raptor_summary(emp.employee_id, emp.profile_document, skills_list)
            r_emb = model.encode([summary], normalize_embeddings=True).tolist()
            raptor.upsert(
                documents=[summary], embeddings=r_emb, ids=[f"RAPTOR_{emp.employee_id}"],
                metadatas=[{"employee_id": emp.employee_id, "department": emp.department or "",
                            "chunk_type": "level2_raptor"}],
            )
            logger.info(f"✅ Indexed {emp.employee_id} in ChromaDB + BM25")
            return True
        except Exception as e:
            logger.error(f"Indexing {emp.employee_id} failed: {e}")
            return False


def _rrf_fusion(bm25_results: List[Tuple[str, float]], dense_results: List[Tuple[str, float]], k: int = 60) -> List[Tuple[str, float]]:
    """
    Reciprocal Rank Fusion (RRF) — Gap 1 fix.
    RRF(d) = Σ 1 / (k + rank_i(d))
    """
    scores: Dict[str, float] = {}
    for rank, (emp_id, _) in enumerate(bm25_results, 1):
        scores[emp_id] = scores.get(emp_id, 0) + 1.0 / (k + rank)
    for rank, (emp_id, _) in enumerate(dense_results, 1):
        scores[emp_id] = scores.get(emp_id, 0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(query: str, top_k: int = 5, use_raptor: bool = True) -> List[Dict[str, Any]]:
    """
    Full hybrid retrieval pipeline:
    BM25 + ChromaDB Dense → RRF Fusion → Cross-Encoder Reranker
    Optionally augmented with RAPTOR summaries for multi-hop queries.
    """
    model = _get_embed_model()
    col, raptor_col = _get_chroma()
    bm25 = _get_bm25()
    reranker = _get_reranker()

    bm25_hits: List[Tuple[str, float]] = []
    dense_hits: List[Tuple[str, float]] = []
    raptor_hits: List[str] = []

    # ── BM25 Retrieval ──────────────────────────────────────────────────
    if bm25 and _bm25_ids:
        try:
            tokens = _tokenize(query)
            scores = bm25.get_scores(tokens)
            top_idx = np.argsort(scores)[::-1][:BM25_K]
            bm25_hits = [(
                _bm25_ids[i], float(scores[i])
            ) for i in top_idx if scores[i] > 0]
        except Exception as e:
            logger.warning(f"BM25 search error: {e}")

    # ── Dense Retrieval ──────────────────────────────────────────────────
    if col and model:
        try:
            query_emb = model.encode([query], normalize_embeddings=True).tolist()
            results = col.query(query_embeddings=query_emb, n_results=min(DENSE_K, col.count()))
            ids = results.get("ids", [[]])[0]
            dists = results.get("distances", [[]])[0]
            dense_hits = [(emp_id, 1.0 - dist) for emp_id, dist in zip(ids, dists)]
        except Exception as e:
            logger.warning(f"Dense search error: {e}")

    # ── RAPTOR Augmentation ──────────────────────────────────────────────
    if use_raptor and raptor_col and model:
        try:
            query_emb = model.encode([query], normalize_embeddings=True).tolist()
            raptor_results = raptor_col.query(query_embeddings=query_emb, n_results=min(10, raptor_col.count()))
            raptor_meta = raptor_results.get("metadatas", [[]])[0]
            raptor_hits = [m.get("employee_id", "") for m in raptor_meta]
        except Exception as e:
            logger.warning(f"RAPTOR search error: {e}")

    # ── RRF Fusion ───────────────────────────────────────────────────────
    if bm25_hits or dense_hits:
        fused = _rrf_fusion(bm25_hits, dense_hits, k=RRF_K)
    elif dense_hits:
        fused = dense_hits
    elif bm25_hits:
        fused = bm25_hits
    else:
        return []

    # Boost RAPTOR matches
    raptor_set = set(raptor_hits)
    fused_boosted = [(emp_id, score * 1.15 if emp_id in raptor_set else score)
                     for emp_id, score in fused]
    fused_boosted.sort(key=lambda x: x[1], reverse=True)

    candidate_ids = [emp_id for emp_id, _ in fused_boosted[:max(top_k * 3, 15)]]
    candidate_scores = {emp_id: score for emp_id, score in fused_boosted}

    # ── Cross-Encoder Reranking ──────────────────────────────────────────
    if reranker and col and candidate_ids:
        try:
            # Fetch documents for candidates
            doc_map = {}
            results = col.get(ids=candidate_ids, include=["documents", "metadatas"])
            for cid, doc, meta in zip(results["ids"], results["documents"], results["metadatas"]):
                doc_map[cid] = (doc, meta)

            pairs = [(query, doc_map[cid][0]) for cid in candidate_ids if cid in doc_map]
            rerank_scores = reranker.predict(pairs)

            reranked = sorted(
                zip([cid for cid in candidate_ids if cid in doc_map], rerank_scores),
                key=lambda x: x[1], reverse=True
            )[:top_k]

            # Build output with all metadata
            output = []
            for rank, (emp_id, rerank_score) in enumerate(reranked, 1):
                doc, meta = doc_map.get(emp_id, ("", {}))
                output.append({
                    "employee_id": emp_id,
                    "document": doc,
                    "metadata": meta,
                    "score": float(rerank_score),
                    "rrf_score": candidate_scores.get(emp_id, 0),
                    "rank": rank,
                    "retrieval_method": "hybrid_bm25_dense_rrf_reranker",
                    "raptor_boosted": emp_id in raptor_set,
                })
            return output
        except Exception as e:
            logger.warning(f"Reranker error: {e}")

    # Fallback without reranker
    output = []
    for rank, (emp_id, score) in enumerate(fused_boosted[:top_k], 1):
        if col:
            try:
                result = col.get(ids=[emp_id], include=["documents", "metadatas"])
                doc = result["documents"][0] if result["documents"] else ""
                meta = result["metadatas"][0] if result["metadatas"] else {}
            except Exception:
                doc, meta = "", {}
        else:
            doc, meta = "", {}
        output.append({
            "employee_id": emp_id,
            "document": doc,
            "metadata": meta,
            "score": float(score),
            "rrf_score": float(score),
            "rank": rank,
            "retrieval_method": "hybrid_bm25_dense_rrf",
            "raptor_boosted": emp_id in raptor_set,
        })
    return output


def dense_only_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Dense-only search (ChromaDB cosine similarity)."""
    model = _get_embed_model()
    col, _ = _get_chroma()
    if not model or not col:
        return []
    try:
        query_emb = model.encode([query], normalize_embeddings=True).tolist()
        results = col.query(query_embeddings=query_emb, n_results=min(top_k, col.count()))
        output = []
        for rank, (emp_id, doc, meta, dist) in enumerate(zip(
            results["ids"][0], results["documents"][0],
            results["metadatas"][0], results["distances"][0]
        ), 1):
            output.append({
                "employee_id": emp_id, "document": doc, "metadata": meta,
                "score": 1.0 - dist, "rrf_score": 1.0 - dist, "rank": rank,
                "retrieval_method": "dense_only", "raptor_boosted": False,
            })
        return output
    except Exception as e:
        logger.error(f"Dense search error: {e}")
        return []


def bm25_only_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """BM25-only search."""
    bm25 = _get_bm25()
    col, _ = _get_chroma()
    if not bm25 or not _bm25_ids:
        return []
    try:
        tokens = _tokenize(query)
        scores = bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:top_k]
        output = []
        for rank, idx in enumerate(top_idx, 1):
            emp_id = _bm25_ids[idx]
            doc = _bm25_docs[idx]
            score = float(scores[idx])
            if score <= 0:
                continue
            output.append({
                "employee_id": emp_id, "document": doc, "metadata": {},
                "score": score, "rrf_score": score, "rank": rank,
                "retrieval_method": "bm25_only", "raptor_boosted": False,
            })
        return output
    except Exception as e:
        logger.error(f"BM25 search error: {e}")
        return []


def search_employees(query: str, mode: str = "hybrid", top_k: int = 5, use_raptor: bool = True) -> List[Dict[str, Any]]:
    """Unified search dispatcher."""
    if mode == "hybrid":
        return hybrid_search(query, top_k, use_raptor)
    elif mode == "dense":
        return dense_only_search(query, top_k)
    elif mode == "bm25":
        return bm25_only_search(query, top_k)
    else:
        return hybrid_search(query, top_k, use_raptor)
