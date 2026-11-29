@echo off
REM Opt Edge Clinical Workspace — start FastAPI backend
REM Run from project root: scripts\start_ui.bat

echo Starting Opt Edge Triage API...
echo Dashboard will be at: http://127.0.0.1:8000
echo API docs at:          http://127.0.0.1:8000/docs
echo.

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
) else (
    python -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
)
