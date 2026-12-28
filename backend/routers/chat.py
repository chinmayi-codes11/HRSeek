"""
HRSeek Chat Router — Main RAG Pipeline
Orchestrates: Retrieval → Graph augmentation → LLM generation → Grounded response
"""
import uuid, time, logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from models.schemas import ChatRequest, ChatResponse, Citation, EmployeeResult
from models.db_models import Employee, QueryLog
from services.vector_service import search_employees
from services.graph_service import graph_search, get_graph_context
from services.llm_service import generate_response
from services.auth_service import require_hr, get_db

logger = logging.getLogger(__name__)
router = APIRouter()

SAT_MAP = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}


def _db_emp_to_result(emp: Employee, vector_result: dict, rank: int) -> EmployeeResult:
    skills = emp.skills.split("|") if emp.skills else []
    return EmployeeResult(
        employee_id=emp.employee_id,
        job_role=emp.job_role,
        department=emp.department,
        age=emp.age or 0,
        monthly_income=emp.monthly_income or 0,
        performance_rating=emp.performance_rating or 0,
        job_satisfaction=emp.job_satisfaction or 0,
        total_working_years=emp.total_working_years or 0,
        skills=skills[:8],
        availability_status=emp.availability_status,
        score=round(vector_result.get("score", 0), 4),
        rank=rank,
        retrieval_method=vector_result.get("retrieval_method", "hybrid"),
        matched_fields=[l.strip() for l in (vector_result.get("document", "") or "").split("\n")
                        if ":" in l and any(k in l for k in ["Skills:", "Role:", "Performance:"])][:4],
        attrition_risk={"Yes": "High", "No": "Low"}.get(emp.attrition, "Unknown"),
        full_name=emp.full_name,
        email=emp.email,
    )


@router.post("/query", response_model=ChatResponse)
async def chat_query(
    request: ChatRequest,
    db: Session = Depends(get_db),
    current_user=Depends(require_hr),
):
    start = time.time()
    session_id = request.session_id or str(uuid.uuid4())

    try:
        # ── Step 1: Vector Retrieval (BM25 + Dense + RRF + Reranker) ──────────
        vector_results = search_employees(
            query=request.query,
            mode=request.retrieval_mode,
            top_k=request.top_k,
            use_raptor=request.use_raptor,
        )

        # ── Step 2: Graph Augmentation (GraphRAG) ─────────────────────────────
        graph_ids: set = set()
        if request.use_graph:
            graph_ids = set(graph_search(request.query, top_k=10))

        # Merge graph results into vector results
        all_ids = {r["employee_id"] for r in vector_results}
        extra_graph_ids = graph_ids - all_ids
        for gid in list(extra_graph_ids)[:3]:  # Add up to 3 graph-only results
            vector_results.append({
                "employee_id": gid,
                "document": "",
                "metadata": {},
                "score": 0.3,
                "rrf_score": 0.3,
                "rank": len(vector_results) + 1,
                "retrieval_method": "graph_augment",
                "raptor_boosted": False,
            })

        if not vector_results:
            return ChatResponse(
                answer="No matching employee profiles found. Try rephrasing your query with different skills or department names.",
                citations=[],
                retrieved_employees=[],
                session_id=session_id,
                query_time_ms=(time.time() - start) * 1000,
                retrieval_mode=request.retrieval_mode,
            )

        # ── Step 3: Fetch full employee records from SQLite ────────────────────
        retrieved_emp_ids = [r["employee_id"] for r in vector_results]
        emp_map = {
            emp.employee_id: emp
            for emp in db.query(Employee).filter(Employee.employee_id.in_(retrieved_emp_ids)).all()
        }

        # ── Step 4: LLM Generation with Grounding ─────────────────────────────
        # Filter vector_results to those that have documents
        llm_input = [r for r in vector_results if r.get("document")][:request.top_k]
        if not llm_input:
            # Rebuild documents from DB
            for r in vector_results[:request.top_k]:
                emp = emp_map.get(r["employee_id"])
                if emp and emp.profile_document:
                    r["document"] = emp.profile_document
            llm_input = [r for r in vector_results[:request.top_k] if r.get("document")]

        llm_result = generate_response(
            query=request.query,
            retrieved_results=llm_input,
            conversation_history=request.conversation_history,
        )

        # ── Step 5: Build Citations (Gap 3) ───────────────────────────────────
        graph_context = get_graph_context(retrieved_emp_ids[:5])
        citations = []
        for raw_cit in llm_result.get("citations", [])[:5]:
            emp = emp_map.get(raw_cit.get("employee_id", ""))
            gc = graph_context.get(raw_cit.get("employee_id", ""), {})
            if emp:
                citations.append(Citation(
                    employee_id=raw_cit["employee_id"],
                    job_role=emp.job_role,
                    department=emp.department,
                    matched_fields=raw_cit.get("matched_fields", [])[:4],
                    relevance_score=raw_cit.get("relevance_score", 0),
                ))

        # ── Step 6: Build employee result objects ─────────────────────────────
        employee_results = []
        for rank, vr in enumerate(vector_results[:request.top_k], 1):
            emp = emp_map.get(vr["employee_id"])
            if emp:
                employee_results.append(_db_emp_to_result(emp, vr, rank))

        query_ms = (time.time() - start) * 1000

        # ── Step 7: Log query ─────────────────────────────────────────────────
        try:
            log = QueryLog(
                user_id=current_user.id if current_user else None,
                query_text=request.query,
                response_text=llm_result["answer"][:500],
                retrieval_method=request.retrieval_mode,
                num_results=len(employee_results),
                latency_ms=query_ms,
                faithfulness_score=llm_result.get("faithfulness_score"),
                answer_relevance_score=llm_result.get("answer_relevance_score"),
                session_id=session_id,
            )
            db.add(log)
            db.commit()
        except Exception as log_err:
            logger.warning(f"Query log failed: {log_err}")

        return ChatResponse(
            answer=llm_result["answer"],
            citations=citations,
            retrieved_employees=employee_results,
            session_id=session_id,
            query_time_ms=round(query_ms, 2),
            retrieval_mode=request.retrieval_mode
                + ("+graph" if request.use_graph else "")
                + ("+raptor" if request.use_raptor else ""),
            faithfulness_score=llm_result.get("faithfulness_score"),
            answer_relevance_score=llm_result.get("answer_relevance_score"),
        )

    except Exception as e:
        logger.error(f"Chat query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")
