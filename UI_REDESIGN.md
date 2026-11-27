# OptymEdge UI Redesign

> **Branch:** `ui-redesign` — React + Tailwind CSS frontend served by FastAPI. The original Streamlit app remains intact on `main`.

## What Changed

| Issue (Streamlit) | Fix (New UI) |
|---|---|
| Tab-switch rerender flicker | Full SPA — no page reloads, instant transitions |
| Competing metric cards | Single triage hero card + grouped prob bars |
| Wide tables with 10+ columns | Compact tables with key columns only; detail on click |
| Stacked review queues | Priority / Normal split queues + right-side detail panel |
| Sidebar clutter / duplicate labels | Clean sidebar nav with icons + no repeated labels |
| Wide empty header space | Tight topbar with live timestamp |

## Architecture

```
src/
├── api/
│   ├── main.py           # FastAPI backend — all triage logic as REST endpoints
│   └── static/
│       └── index.html    # React 18 SPA (Tailwind CDN + Babel standalone)
└── app/
    └── streamlit_app.py  # Original Streamlit app — unchanged on main
```

## Running the New UI

```bash
# From project root (Windows)
scripts\start_ui.bat

# Or directly
.venv311\Scripts\uvicorn.exe src.api.main:app --reload --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

## API Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/` | Serves the React SPA |
| GET | `/health` | Backend health check |
| GET | `/config` | Thresholds, model list, drift summary |
| POST | `/analyze` | Upload image → full triage pipeline |
| GET | `/history` | Assessment history (filterable by status) |
| POST | `/review/{visit_id}` | Submit clinician override + notes |
| GET | `/monitoring` | Site drift + comparison data |
| GET | `/reports/summary` | Model benchmark + calibration summary |

## UI Pages

1. **Triage Scanner** — drag-drop upload, side-by-side original + heatmap, single triage hero card, 3-class probability bars
2. **Site Monitoring** — KPI strip, drift comparison table, reject rate alerts, grader time savings
3. **Clinician Review** — priority/normal split queues, right panel with override + notes form
4. **Configuration** — threshold grid, routing rules card, model benchmark rankings, calibration metrics

## Future: Migrate to Vite + React (optional)

If Node.js is available:

```bash
npm create vite@latest ui -- --template react
cd ui
npm install
npm install -D tailwindcss @tailwindcss/vite
npm run dev
```

The existing `src/api/main.py` backend works unchanged with any frontend.
