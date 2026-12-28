"""
HRSeek repair tool — fixes a broken / half-filled database and rebuilds every search index.

    cd backend
    python repair.py

What it does
  1. Makes sure employees EMP0001–EMP1470 exist (adds any that are missing; never deletes anything)
  2. Builds missing profile documents
  3. Rebuilds BM25 + ChromaDB + RAPTOR + the knowledge graph from the database
  4. Prints the counts, which should all match
"""
import os, sys, logging
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

from services.db_service import init_db, SessionLocal, DB_URL
from models.db_models import Employee, User

print(f"\nDatabase: {DB_URL}\n")
init_db()
from services.vector_service import init_vector_store, get_index_status
init_vector_store(force=True)
from services.graph_service import init_knowledge_graph, get_graph_stats
init_knowledge_graph()

db = SessionLocal()
total = db.query(Employee).count()
print("\n──────── RESULT ────────")
print(f"Employees in database : {total}")
print(f"  imported            : {db.query(Employee).filter(Employee.source == 'seed').count()}")
print(f"  self-registered     : {db.query(Employee).filter(Employee.source == 'registered').count()}")
print(f"User accounts         : {db.query(User).count()}")
db.close()
st = get_index_status()
print(f"BM25 documents        : {st['bm25_docs']}")
print(f"ChromaDB documents    : {st['chroma_docs']}   (embedding model loaded: {st['embedding_model_loaded']})")
print(f"Graph nodes           : {get_graph_stats().get('total_nodes', 0)}")
print("OK ✅" if st["bm25_docs"] == total else "⚠️  counts differ — see messages above")
