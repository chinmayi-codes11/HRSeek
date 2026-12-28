"""
HRSeek Backend — FastAPI Application
"""
import logging, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from dotenv import load_dotenv          # must run before the services read their settings
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 HRSeek starting...")
    from services.db_service import init_db, DB_URL
    logger.info(f"🗄  Database: {DB_URL.split('@')[-1] if '@' in DB_URL else DB_URL}")
    init_db()                                   # a failure here is fatal on purpose
    try:
        from services.vector_service import init_vector_store
        init_vector_store()
    except Exception as e:                      # search degrades, the app still starts
        logger.error(f"Vector store init failed: {e}", exc_info=True)
    try:
        from services.graph_service import init_knowledge_graph
        init_knowledge_graph()
    except Exception as e:
        logger.error(f"Knowledge graph init failed: {e}", exc_info=True)
    logger.info("✅ All services ready")
    yield

app = FastAPI(title="HRSeek API", version="3.0.0", lifespan=lifespan)
# Auth uses Bearer tokens (no cookies), so credentials aren't needed. Restrict origins in production:
#   CORS_ORIGINS=https://hr.yourcompany.com,http://localhost:8501
_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

from routers import auth, chat, employees, analytics, jobs, messages
app.include_router(auth.router, prefix="/api/auth", tags=["Auth"])
app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
app.include_router(employees.router, prefix="/api/employees", tags=["Employees"])
app.include_router(analytics.router, prefix="/api/analytics", tags=["Analytics"])
app.include_router(jobs.router, prefix="/api/jobs", tags=["Jobs"])
app.include_router(messages.router, prefix="/api/messages", tags=["Messages"])

@app.get("/api/health")
async def health():
    """Status + record counts — open http://localhost:8000/api/health to see what is actually loaded."""
    out = {"status": "healthy", "system": "HRSeek", "version": "3.0.0"}
    try:
        from services.db_service import SessionLocal, DB_URL
        from models.db_models import Employee, User
        db = SessionLocal()
        try:
            out["database"] = DB_URL.split("://")[0]
            out["employees_in_database"] = db.query(Employee).count()
            out["imported_employees"] = db.query(Employee).filter(Employee.source == "seed").count()
            out["registered_employees"] = db.query(Employee).filter(Employee.source == "registered").count()
            out["user_accounts"] = db.query(User).count()
        finally:
            db.close()
        from services.vector_service import get_index_status
        out.update(get_index_status())
        from services.graph_service import get_graph_stats
        out["graph_nodes"] = get_graph_stats().get("total_nodes", 0)
    except Exception as e:
        out["status"] = "degraded"
        out["error"] = str(e)
    return out
