@echo off
echo HRSeek - Enterprise Talent Discovery
echo =====================================
cd /d "%~dp0"
if not exist .env (
    copy .env.example .env >nul
    echo Created .env - open it, set SECRET_KEY / BOOTSTRAP_HR_EMAIL / BOOTSTRAP_HR_PASSWORD / HR_SIGNUP_CODE / SMTP_*, then run start.bat again.
    pause
    exit /b
)
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate
echo Installing dependencies...
pip install -q -r requirements.txt
echo Backend  - http://localhost:8000/docs
echo Frontend - http://localhost:8501
start "HRSeek Backend" cmd /k "cd /d %~dp0backend && ..\venv\Scripts\activate && uvicorn main:app --host 0.0.0.0 --port 8000"
cd frontend
streamlit run app.py --server.port 8501
