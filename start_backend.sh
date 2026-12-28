#!/bin/bash
cd /Users/manjunathmb/Desktop/hrseek_final/backend
exec /Users/manjunathmb/Desktop/hrseek_final/.venv312_new/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
