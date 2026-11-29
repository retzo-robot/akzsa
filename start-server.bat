@echo off
cd /d "%~dp0"
if not exist .env (
  copy .env.example .env
  echo Fill in .env, then run this again.
  pause
  exit /b 1
)
if not exist .venv python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt || (pause & exit /b 1)
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
