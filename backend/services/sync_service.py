"""Keep every search layer (ChromaDB, BM25, knowledge graph) in step with the SQL database."""
import logging

logger = logging.getLogger(__name__)


def sync_employee_everywhere(emp) -> None:
    """Best-effort: the SQL row is the source of truth, so a failure here never loses data
    (everything is rebuilt from SQL on the next backend start)."""
    try:
        from services.vector_service import index_employee
        index_employee(emp)
    except Exception as e:
        logger.error(f"Vector sync failed for {emp.employee_id}: {e}")
    try:
        from services.graph_service import add_employee_to_graph
        add_employee_to_graph(emp)
    except Exception as e:
        logger.error(f"Graph sync failed for {emp.employee_id}: {e}")
