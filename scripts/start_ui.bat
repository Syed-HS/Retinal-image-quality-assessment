@echo off
REM OptymEdge UI — start FastAPI backend
REM Run from project root: scripts\start_ui.bat

echo Starting OptymEdge Triage API...
echo Dashboard will be at: http://127.0.0.1:8000
echo API docs at:          http://127.0.0.1:8000/docs
echo.
.venv311\Scripts\uvicorn.exe src.api.main:app --reload --host 127.0.0.1 --port 8000
