#!/bin/bash
# OptymEdge UI — start FastAPI backend (Linux/Mac)
# Run from project root: bash scripts/start_ui.sh

echo "Starting OptymEdge Triage API..."
echo "Dashboard: http://127.0.0.1:8000"
echo "API docs:  http://127.0.0.1:8000/docs"
.venv311/bin/uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
