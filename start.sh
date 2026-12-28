#!/bin/bash
# HRSeek — starts backend (port 8000) and Streamlit frontend (port 8501)
set -e
cd "$(dirname "$0")"

echo "╔════════════════════════════════════════╗"
echo "║   HRSeek — Enterprise Talent Discovery ║"
echo "╚════════════════════════════════════════╝"

# Needs Python 3.10–3.12 (3.13/3.14 cannot install the AI libraries yet)
PY=""
for c in python3.11 python3.12 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "❌ Python not found. Install it:  brew install python@3.11"; exit 1; }
VER=$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$VER" in
  3.10|3.11|3.12) ;;
  *) echo "❌ Python $VER is not supported. Install 3.11:  brew install python@3.11  then run ./start.sh again"; exit 1;;
esac

if [ ! -f .env ]; then
  cp .env.example .env
  echo "📝 Created .env from .env.example — open it, set SECRET_KEY, BOOTSTRAP_HR_EMAIL/PASSWORD,"
  echo "   HR_SIGNUP_CODE and (for real emails) SMTP_USER/SMTP_PASSWORD. Then run ./start.sh again."
  exit 0
fi

if [ -d venv ] && ! venv/bin/python -c "import sys; assert sys.version_info[:2] < (3,13)" 2>/dev/null; then
  echo "♻️  Existing venv uses an unsupported Python — recreating it"; rm -rf venv
fi
[ -d venv ] || { echo "📦 Creating virtual environment (Python $VER)..."; $PY -m venv venv; }
source venv/bin/activate
echo "📦 Installing dependencies (first run may take ~5 minutes)..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
case "${DATABASE_URL:-$(grep -E '^DATABASE_URL=' .env | cut -d= -f2-)}" in
  postgres*) pip install -q -r requirements-postgres.txt ;;
esac

echo "🚀 Backend  → http://localhost:8000/api/health   (docs: /docs)"
echo "🖥  Frontend → http://localhost:8501"
(cd backend && uvicorn main:app --host 0.0.0.0 --port 8000) &
BACK=$!
trap "kill $BACK 2>/dev/null" EXIT
cd frontend && streamlit run app.py --server.port 8501
