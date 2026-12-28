"""
HRSeek Graph Service — NetworkX GraphRAG
Gap 7: skill → project → employee knowledge graph traversal.
Novel: Multi-hop reasoning (e.g., "who worked with Python AND Kubernetes?")
"""
import logging
from typing import List, Dict, Any, Set, Optional

logger = logging.getLogger(__name__)

_graph = None


def _add_employee_to_graph(G, emp):
    """Insert one employee (and its skill / project / dept / role edges) into graph G."""
    emp_node = f"EMP:{emp.employee_id}"
    dept_node = f"DEPT:{emp.department}"
    role_node = f"ROLE:{emp.job_role}"

    G.add_node(emp_node, type="employee", id=emp.employee_id,
               role=emp.job_role, department=emp.department,
               level=emp.job_level, performance=emp.performance_rating,
               availability=emp.availability_status, income=emp.monthly_income)
    G.add_node(dept_node, type="department", name=emp.department)
    G.add_node(role_node, type="role", name=emp.job_role)

    G.add_edge(emp_node, dept_node, relation="belongs_to", weight=1.0)
    G.add_edge(emp_node, role_node, relation="has_role", weight=1.0)

    skills = emp.skills.split("|") if emp.skills else []
    for skill in skills:
        skill_node = f"SKILL:{skill.strip()}"
        G.add_node(skill_node, type="skill", name=skill.strip())
        G.add_edge(emp_node, skill_node, relation="has_skill", weight=1.0)
        G.add_edge(dept_node, skill_node, relation="dept_uses_skill", weight=0.5)

    projects = emp.projects.split("|") if emp.projects else []
    for proj in projects:
        proj_node = f"PROJECT:{proj.strip()}"
        G.add_node(proj_node, type="project", name=proj.strip())
        G.add_edge(emp_node, proj_node, relation="worked_on", weight=1.0)
        G.add_edge(dept_node, proj_node, relation="dept_project", weight=0.5)
        # Skills ↔ Projects (cross-edges for multi-hop)
        for skill in skills[:5]:
            skill_node = f"SKILL:{skill.strip()}"
            if G.has_node(skill_node):
                G.add_edge(skill_node, proj_node, relation="skill_used_in", weight=0.3)


def _build_graph_from_db():
    """Build NetworkX knowledge graph: Employee ↔ Skill ↔ Project ↔ Department."""
    try:
        import networkx as nx
        from services.db_service import SessionLocal
        from models.db_models import Employee

        db = SessionLocal()
        employees = db.query(Employee).all()
        db.close()

        G = nx.Graph()

        for emp in employees:
            _add_employee_to_graph(G, emp)

        logger.info(f"✅ Knowledge graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        return G

    except Exception as e:
        logger.error(f"Graph build failed: {e}")
        return None


def init_knowledge_graph():
    global _graph
    _graph = _build_graph_from_db()


def _extract_entities(query: str) -> Dict[str, List[str]]:
    """Simple entity extraction from HR query (no NER needed — rule-based)."""
    from services.db_service import SKILL_MAP
    query_lower = query.lower()

    entities = {"skills": [], "departments": [], "roles": []}

    # Match skills
    all_skills = set(s for skills in SKILL_MAP.values() for s in skills)
    for skill in all_skills:
        if skill.lower() in query_lower:
            entities["skills"].append(skill)

    # Match departments
    dept_keywords = {
        "Information Technology": ["it", "tech", "software", "developer", "devops", "cloud", "engineer"],
        "Research & Development": ["research", "r&d", "ml", "ai", "data science", "machine learning"],
        "Human Resources": ["hr", "human resources", "talent", "recruiter", "people"],
        "Finance": ["finance", "financial", "accounting", "budget", "audit"],
        "Marketing": ["marketing", "brand", "digital", "seo", "content"],
        "Sales": ["sales", "business development", "account manager"],
        "Manufacturing": ["manufacturing", "production", "quality", "lean", "six sigma"],
        "Healthcare": ["healthcare", "medical", "clinical", "health"],
    }
    for dept, keywords in dept_keywords.items():
        if any(kw in query_lower for kw in keywords):
            entities["departments"].append(dept)

    return entities


def graph_search(query: str, top_k: int = 10) -> List[str]:
    """
    GraphRAG traversal: Extract entities → Find graph nodes → BFS traversal → Return employee IDs.
    Gap 7 implementation: multi-hop skill→employee and dept→employee paths.
    """
    if _graph is None:
        return []

    try:
        import networkx as nx
        entities = _extract_entities(query)
        candidate_employees: Dict[str, float] = {}

        # Skill-based traversal
        for skill in entities["skills"]:
            skill_node = f"SKILL:{skill}"
            if _graph.has_node(skill_node):
                # Direct neighbors (employees with this skill)
                for neighbor in _graph.neighbors(skill_node):
                    if neighbor.startswith("EMP:"):
                        emp_id = neighbor.replace("EMP:", "")
                        candidate_employees[emp_id] = candidate_employees.get(emp_id, 0) + 2.0
                    elif neighbor.startswith("PROJECT:"):
                        # 2-hop: skill → project → employees
                        for hop2 in _graph.neighbors(neighbor):
                            if hop2.startswith("EMP:"):
                                emp_id = hop2.replace("EMP:", "")
                                candidate_employees[emp_id] = candidate_employees.get(emp_id, 0) + 1.0

        # Department-based traversal
        for dept in entities["departments"]:
            dept_node = f"DEPT:{dept}"
            if _graph.has_node(dept_node):
                for neighbor in _graph.neighbors(dept_node):
                    if neighbor.startswith("EMP:"):
                        emp_id = neighbor.replace("EMP:", "")
                        candidate_employees[emp_id] = candidate_employees.get(emp_id, 0) + 1.5

        # Boost by graph node attributes (performance, availability)
        final_scores: Dict[str, float] = {}
        for emp_id, base_score in candidate_employees.items():
            emp_node = f"EMP:{emp_id}"
            if _graph.has_node(emp_node):
                attrs = _graph.nodes[emp_node]
                perf_boost = attrs.get("performance", 3) / 4.0
                avail_boost = 1.2 if attrs.get("availability") == "available" else 1.0
                final_scores[emp_id] = base_score * perf_boost * avail_boost

        # Sort and return top_k
        ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        return [emp_id for emp_id, _ in ranked[:top_k]]

    except Exception as e:
        logger.error(f"Graph search error: {e}")
        return []


def get_graph_context(employee_ids: List[str]) -> Dict[str, Any]:
    """Get graph neighborhood context for citation enrichment."""
    if _graph is None:
        return {}
    context = {}
    for emp_id in employee_ids:
        emp_node = f"EMP:{emp_id}"
        if not _graph.has_node(emp_node):
            continue
        neighbors = list(_graph.neighbors(emp_node))
        skills = [n.replace("SKILL:", "") for n in neighbors if n.startswith("SKILL:")]
        projects = [n.replace("PROJECT:", "") for n in neighbors if n.startswith("PROJECT:")]
        dept = next((n.replace("DEPT:", "") for n in neighbors if n.startswith("DEPT:")), "Unknown")
        context[emp_id] = {"skills": skills, "projects": projects, "department": dept}
    return context


def get_graph_stats() -> Dict[str, Any]:
    """Return knowledge graph statistics for analytics."""
    if _graph is None:
        return {"status": "not_initialized"}
    try:
        import networkx as nx
        nodes_by_type: Dict[str, int] = {}
        for _, attrs in _graph.nodes(data=True):
            t = attrs.get("type", "unknown")
            nodes_by_type[t] = nodes_by_type.get(t, 0) + 1
        return {
            "total_nodes": _graph.number_of_nodes(),
            "total_edges": _graph.number_of_edges(),
            "nodes_by_type": nodes_by_type,
            "status": "ready",
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


def add_employee_to_graph(emp):
    """Add or refresh a single employee in the live knowledge graph."""
    global _graph
    if _graph is None:
        init_knowledge_graph()
        return
    node = f"EMP:{emp.employee_id}"
    if _graph.has_node(node):
        _graph.remove_node(node)       # drop stale skill/project edges before re-adding
    _add_employee_to_graph(_graph, emp)
    logger.info(f"✅ Graph updated for {emp.employee_id}")
