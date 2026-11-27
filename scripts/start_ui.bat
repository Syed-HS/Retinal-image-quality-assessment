@echo off
:: OptymEdge UI - Start FastAPI backend
:: Run from project root: scripts\start_ui.bat

cd /d "%~dp0.."

if not exist ".venv311\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .venv311\Scripts\python.exe
    pause
    exit /b 1
)

echo Starting OptymEdge Triage API...
echo Dashboard will be at: http://127.0.0.1:8000
echo API docs at:          http://127.0.0.1:8000/docs
echo.

".venv311\Scripts\python.exe" -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000