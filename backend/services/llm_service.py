"""
HRSeek LLM Service — Ollama Integration
Gap 3: Source grounding — every answer cites employee_id + matched fields
Gap 5: Llama 3.1 / Mistral 7B (replaces outdated Llama 2)
Gap 6: Domain guardrails — responses restricted to retrieved HR context
"""
import os, logging, time, re
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


# ── Guardrail Prompt Template (Gap 6) ─────────────────────────────────────────
SYSTEM_PROMPT = """You are HRSeek, a specialized enterprise talent discovery assistant.

CRITICAL RULES:
1. Answer ONLY based on the employee profiles provided below.
2. NEVER invent information about employees not in the context.
3. Always cite specific Employee IDs (e.g., EMP0042) when recommending someone.
4. If the answer cannot be found in the provided profiles, say: "Based on the available profiles, I cannot find an exact match. The closest candidates are..."
5. Be concise, professional, and structured in your responses.
6. When listing employees, include: Employee ID, Role, Department, Key Skills, and Availability.

Your response must be grounded in the retrieved profiles below."""

COT_INSTRUCTION = """
Think step by step:
1. Understand what the query is asking (role, skills, experience, availability)
2. Review which retrieved profiles best match
3. Rank them by fit
4. Provide a grounded recommendation with citations
"""


def _build_context_block(retrieved_results: List[Dict[str, Any]]) -> Tuple[str, List[Dict]]:
    """Build context block for LLM prompt and extract citation metadata."""
    context_parts = []
    citations = []

    for i, result in enumerate(retrieved_results, 1):
        emp_id = result.get("employee_id", "Unknown")
        doc = result.get("document", "")
        score = result.get("score", 0)
        method = result.get("retrieval_method", "hybrid")

        # Extract key fields for citation
        matched_fields = []
        lines = doc.split("\n")
        for line in lines:
            if any(key in line for key in ["Skills:", "Job Role:", "Performance:", "Availability:"]):
                matched_fields.append(line.strip())

        citations.append({
            "employee_id": emp_id,
            "relevance_score": round(score, 3),
            "matched_fields": matched_fields[:4],
            "retrieval_method": method,
        })

        context_parts.append(f"--- Profile #{i} (Relevance: {score:.3f}) ---\n{doc}\n")

    return "\n".join(context_parts), citations


def _extract_cited_employees(response: str, candidate_ids: List[str]) -> List[str]:
    """Extract which employee IDs were actually mentioned in the response."""
    mentioned = []
    for emp_id in candidate_ids:
        if emp_id in response:
            mentioned.append(emp_id)
    return mentioned


def _simple_faithfulness_score(response: str, context: str) -> float:
    """
    Gap 6 / Evaluation: Simple faithfulness check.
    Checks what fraction of key response claims are grounded in context.
    (Full RAGAS requires LLM-as-judge — this is a fast approximation.)
    """
    response_sentences = [s.strip() for s in response.split(".") if len(s.strip()) > 20]
    if not response_sentences:
        return 0.5
    grounded = sum(
        1 for sent in response_sentences
        if any(word in context.lower() for word in sent.lower().split() if len(word) > 4)
    )
    return min(1.0, grounded / max(len(response_sentences), 1))


def _answer_relevance_score(query: str, response: str) -> float:
    """Simple answer relevance: keyword overlap between query and response."""
    query_words = set(query.lower().split())
    response_words = set(response.lower().split())
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "who", "what", "with", "for", "in", "to", "of"}
    query_keywords = query_words - stop_words
    if not query_keywords:
        return 0.5
    overlap = len(query_keywords & response_words)
    return min(1.0, overlap / len(query_keywords))


def generate_response(
    query: str,
    retrieved_results: List[Dict[str, Any]],
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Generate a grounded, cited response using Ollama LLM.
    Falls back to structured template if Ollama is unavailable.
    """
    context_block, raw_citations = _build_context_block(retrieved_results)
    candidate_ids = [r.get("employee_id", "") for r in retrieved_results]

    full_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"RETRIEVED EMPLOYEE PROFILES:\n{context_block}\n"
        f"{COT_INSTRUCTION}\n"
        f"USER QUERY: {query}\n\n"
        f"GROUNDED RESPONSE (cite Employee IDs):"
    )

    start_time = time.time()

    # Try Ollama
    try:
        import httpx
        messages = []
        if conversation_history:
            messages.extend(conversation_history[-4:])  # Last 4 turns for context
        messages.append({"role": "user", "content": full_prompt})

        response = httpx.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 800},
            },
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        answer = data.get("message", {}).get("content", "").strip()

        if not answer:
            raise ValueError("Empty response from Ollama")

    except Exception as e:
        logger.warning(f"Ollama unavailable ({e}) — using structured template response")
        answer = _generate_template_response(query, retrieved_results)

    elapsed_ms = (time.time() - start_time) * 1000

    # Post-process citations (Gap 3)
    cited_ids = _extract_cited_employees(answer, candidate_ids)
    # If none cited explicitly, include top-3 from retrieved
    if not cited_ids:
        cited_ids = candidate_ids[:3]

    # Build final citation objects
    from models.schemas import Citation
    final_citations = []
    for raw_cit in raw_citations:
        if raw_cit["employee_id"] in cited_ids or raw_cit["relevance_score"] > 0.5:
            # Look up employee details from DB
            try:
                from services.db_service import SessionLocal
                from models.db_models import Employee
                db = SessionLocal()
                emp = db.query(Employee).filter(Employee.employee_id == raw_cit["employee_id"]).first()
                db.close()
                if emp:
                    final_citations.append({
                        "employee_id": raw_cit["employee_id"],
                        "job_role": emp.job_role,
                        "department": emp.department,
                        "matched_fields": raw_cit["matched_fields"],
                        "relevance_score": raw_cit["relevance_score"],
                    })
            except Exception:
                final_citations.append({
                    "employee_id": raw_cit["employee_id"],
                    "job_role": "Unknown",
                    "department": "Unknown",
                    "matched_fields": raw_cit["matched_fields"],
                    "relevance_score": raw_cit["relevance_score"],
                })

    faithfulness = _simple_faithfulness_score(answer, context_block)
    relevance = _answer_relevance_score(query, answer)

    return {
        "answer": answer,
        "citations": final_citations,
        "query_time_ms": elapsed_ms,
        "faithfulness_score": round(faithfulness, 3),
        "answer_relevance_score": round(relevance, 3),
    }


def _generate_template_response(query: str, results: List[Dict[str, Any]]) -> str:
    """
    Structured template response when Ollama is unavailable.
    Still grounded (Gap 3) — based purely on retrieved data.
    """
    if not results:
        return "No matching employee profiles found for your query. Please try a different search term."

    lines = [f"Based on the retrieved profiles, here are the top matches for: **{query}**\n"]

    for i, result in enumerate(results[:5], 1):
        emp_id = result.get("employee_id", "Unknown")
        doc = result.get("document", "")
        score = result.get("score", 0)
        method = result.get("retrieval_method", "hybrid")

        # Parse key fields from document
        fields = {}
        for line in doc.split("\n"):
            if ":" in line:
                parts = line.split(":", 1)
                key = parts[0].strip()
                val = parts[1].strip()
                if "|" in val:
                    parts2 = val.split("|")
                    val = parts2[0].strip()
                    for part in parts2[1:]:
                        if ":" in part:
                            k2, v2 = part.split(":", 1)
                            fields[k2.strip()] = v2.strip()
                fields[key] = val

        role = fields.get("Job Role", "Unknown Role")
        dept = fields.get("Department", "Unknown Dept")
        exp = fields.get("Total Work Experience", "N/A")
        skills = fields.get("Technical Skills & Competencies", "N/A")[:80]
        avail = fields.get("Availability", "N/A")
        perf = fields.get("Performance Rating", "N/A")
        income = fields.get("Monthly Income", "N/A")

        lines.append(
            f"**#{i} — {emp_id}** (Relevance: {score:.3f} | Method: {method})\n"
            f"- **Role:** {role} | **Department:** {dept}\n"
            f"- **Experience:** {exp} | **Performance:** {perf}\n"
            f"- **Skills:** {skills}\n"
            f"- **Availability:** {avail} | **Income:** {income}\n"
        )

    lines.append(
        "\n*Note: This response is generated from retrieved employee profiles. "
        "For full LLM-powered responses, ensure Ollama is running with llama3.1:8b or mistral:7b.*"
    )
    return "\n".join(lines)
