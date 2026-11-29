#!/usr/bin/env bash
# Opt Edge Clinical Workspace — start FastAPI backend (Linux/macOS)
# Run from project root: bash scripts/start_ui.sh

set -euo pipefail

echo "Starting Opt Edge Triage API..."
echo "Dashboard: http://127.0.0.1:8000"
echo "API docs:  http://127.0.0.1:8000/docs"

if [ -x ".venv/bin/python" ]; then
  exec .venv/bin/python -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port "${PORT:-8000}"
else
  exec python3 -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port "${PORT:-8000}"
fi
