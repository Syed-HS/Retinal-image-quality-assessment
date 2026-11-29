"""
Opt Edge FastAPI Backend
Exposes all Python triage logic as REST endpoints consumed by the React UI.
"""
from __future__ import annotations
import base64
import hashlib
import json
import logging
import math
import sqlite3
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
import pandas as pd

logger = logging.getLogger("optedge.api")

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent.parent          # project root
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"
DB_PATH = ROOT / "src" / "app" / "assessment_history.db"
ASSESSMENT_IMG_DIR = DB_PATH.parent / "assessment_images"

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG"}
MAX_UPLOAD_MB = 25.0

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Opt Edge Triage API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve React SPA & static assets
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if REPORTS.exists():
    app.mount("/reports-assets", StaticFiles(directory=str(REPORTS)), name="reports_assets")
ASSESSMENT_IMG_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/assessment-images", StaticFiles(directory=str(ASSESSMENT_IMG_DIR)), name="assessment_images")

@app.get("/", include_in_schema=False)
def serve_spa():
    return FileResponse(str(STATIC_DIR / "index.html"))


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Infinity/numpy scalars into strict JSON-safe primitives."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ── Helpers ───────────────────────────────────────────────────────────────────
def _load_thresholds() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "accept_threshold": 0.75,
        "review_threshold": 0.50,
        "reject_threshold": 0.50,
        "reject_class": 2,
    }
    p = REPORTS / "triage_thresholds.json"
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if k == "reject_class":
                        defaults[k] = int(v)
                    elif isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0:
                        defaults[k] = float(v)
        except Exception:
            pass
    return defaults


def _load_model(model_name: str):
    """Load a PyTorch full-module or state_dict checkpoint if available; return None on fallback."""
    ckpt_map = {
        "mobilenet_v2": [CHECKPOINTS / "mobilenet_v2_3class_best.pt"],
        "efficientnet_b0": [CHECKPOINTS / "efficientnet_b0_site_c_3class_best.pt", CHECKPOINTS / "efficientnet_b0_3class_best.pt"],
        "resnet50": [CHECKPOINTS / "resnet50_site_b_3class_best.pt", CHECKPOINTS / "resnet50_3class_best.pt"],
    }
    candidates = ckpt_map.get(model_name, []) + [
        CHECKPOINTS / f"{model_name}.pt",
        CHECKPOINTS / "mobilenet_v2_3class_best.pt",
    ]
    for p in candidates:
        if p.exists():
            try:
                import torch
                obj = torch.load(str(p), map_location="cpu", weights_only=False)
                if hasattr(obj, "eval"):
                    obj.eval()
                    return obj
                if isinstance(obj, dict):
                    from src.decision_engine.load_selected_model import build_model_by_name
                    arch = model_name if model_name in ckpt_map else (
                        "efficientnet_b0" if "efficientnet" in p.stem else
                        "resnet50" if "resnet50" in p.stem else "mobilenet_v2"
                    )
                    m = build_model_by_name(arch, num_classes=3)
                    sd = obj.get("model_state_dict", obj)
                    m.load_state_dict(sd)
                    m.eval()
                    return m
            except Exception as exc:
                logger.warning("Checkpoint load failed for %s: %s", p, exc)
    return None


_MODEL_CACHE: dict[str, Any] = {}

def _get_model(model_name: str = "default_triage_model"):
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = _load_model(model_name)
    return _MODEL_CACHE[model_name]


def _preprocess(raw_bytes: bytes) -> dict[str, Any]:
    with Image.open(BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        if orig_w < 8 or orig_h < 8:
            raise ValueError(f"Image too small: {orig_w}x{orig_h}")

        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
        mean_luma = float(np.mean(gray))
        std_luma  = float(np.std(gray))

        gx = np.diff(gray, axis=1)
        gy = np.diff(gray, axis=0)
        sharpness = float(np.sqrt(np.mean(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))

        flags: list[str] = []
        if mean_luma < 45.0:
            flags.append("Q_LOW_LIGHT")
        elif mean_luma > 215.0:
            flags.append("Q_OVEREXPOSED")
        if sharpness < 6.0:
            flags.append("Q_BLUR")
        if std_luma < 20.0:
            flags.append("Q_LOW_CONTRAST")

        resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
        norm_arr = np.asarray(resized, dtype=np.float32) / 255.0

    return {
        "original_size": [orig_w, orig_h],
        "mean_luma": round(mean_luma, 2),
        "std_luma":  round(std_luma, 2),
        "sharpness": round(sharpness, 2),
        "quality_class": "GRADABLE" if not flags else "QUALITY_ISSUE",
        "quality_flags": flags,
        "normalized_array": norm_arr,
    }


def _predict(model_obj, prep: dict[str, Any]) -> dict[str, Any]:
    probs = None
    inference_mode = "quality_heuristic_fallback"
    if model_obj is not None:
        try:
            import torch
            arr = prep["normalized_array"]
            norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
            chw = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
            with torch.no_grad():
                logits = model_obj(torch.from_numpy(chw))
                p = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            if p.shape[0] >= 3 and np.all(np.isfinite(p[:3])):
                probs = p[:3] / p[:3].sum()
                inference_mode = "pytorch_checkpoint"
        except Exception as exc:
            logger.warning("PyTorch forward pass failed, using heuristic fallback: %s", exc)
            probs = None

    if probs is None:
        luma_factor = abs((prep["mean_luma"] / 255.0) - 0.5)
        blur_factor  = max(0.0, 1.0 - (prep["sharpness"] / 20.0))
        p2 = float(np.clip(0.10 + 0.45 * blur_factor + 0.25 * luma_factor, 0.02, 0.85))
        p1 = float(np.clip(0.20 + 0.15 * blur_factor, 0.05, 0.60))
        p0 = max(0.02, 1.0 - p1 - p2)
        probs_arr = np.array([p0, p1, p2])
        probs = probs_arr / probs_arr.sum()

    pred_class = int(np.argmax(probs))
    max_conf   = float(np.max(probs))
    return {
        "pred_class":   pred_class,
        "pred_label":   ["Class 0 (Non-Referable)", "Class 1 (Referable / Review)", "Class 2 (Reject / Ungradable)"][pred_class],
        "max_confidence": round(max_conf, 4),
        "inference_mode": inference_mode,
        "class_probabilities": {
            "class_0": round(float(probs[0]), 4),
            "class_1": round(float(probs[1]), 4),
            "class_2": round(float(probs[2]), 4),
        },
    }


def _triage(pred: dict[str, Any], prep: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    reject_class = int(thresholds.get("reject_class", 2))
    accept_t  = float(thresholds.get("accept_threshold", 0.75))
    review_t  = float(thresholds.get("review_threshold", 0.50))
    reject_t  = float(thresholds.get("reject_threshold", 0.50))

    pred_class = pred["pred_class"]
    conf       = pred["max_confidence"]
    q_flags    = list(prep["quality_flags"])
    reasons: list[str] = list(q_flags)

    if pred_class == reject_class and conf >= reject_t:
        decision = "REJECT"
        reasons.append("M_REJECT_CLASS")
    elif q_flags and conf < accept_t:
        decision = "REJECT" if ("Q_BLUR" in q_flags and conf < review_t) else "HUMAN_REVIEW"
        reasons.append("Q_AFFECTS_TRIAGE")
    elif conf >= accept_t and pred_class != reject_class:
        decision = "ACCEPT"
        reasons.append("AUTO_ACCEPT_CONFIDENT")
    elif conf >= review_t:
        decision = "HUMAN_REVIEW"
        reasons.append("UNCERTAIN_REVIEW_BAND")
    else:
        decision = "REJECT"
        reasons.append("LOW_CONFIDENCE_REJECT")

    if conf < review_t:
        reasons.append("M_LOW_CONFIDENCE")

    return {
        "triage_decision":   decision,
        "primary_reason_code": reasons[0] if reasons else "STANDARD_PASS",
        "reason_codes":      list(dict.fromkeys(reasons)),
    }


def _compute_heatmap_and_defects(prep: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    arr = prep["normalized_array"]
    gray_arr = (arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114).astype(np.float32)
    gx = np.abs(np.diff(gray_arr, axis=1, prepend=gray_arr[:, :1]))
    gy = np.abs(np.diff(gray_arr, axis=0, prepend=gray_arr[:1, :]))
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    exposure_anomaly = np.abs(gray_arr - float(np.mean(gray_arr)))
    combined = 0.6 * exposure_anomaly + 0.4 * grad_mag
    c_min, c_max = float(np.min(combined)), float(np.max(combined))
    norm_dev = (combined - c_min) / max(1e-6, c_max - c_min)

    r = np.clip(norm_dev * 2.5, 0, 1)
    g = np.clip(0.6 - np.abs(norm_dev - 0.5), 0, 1)
    b = np.clip(0.9 - norm_dev * 2.0, 0, 1)
    overlay_rgb = (arr * 0.6 + np.stack([r, g, b], axis=-1) * 0.4)
    overlay_rgb = np.clip(overlay_rgb * 255, 0, 255).astype(np.uint8)
    img_out = Image.fromarray(overlay_rgb)
    buf = BytesIO()
    img_out.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    h, w = gray_arr.shape
    quads = [
        ("Top-Left", 0, h // 2, 0, w // 2),
        ("Top-Right", 0, h // 2, w // 2, w),
        ("Bottom-Left", h // 2, h, 0, w // 2),
        ("Bottom-Right", h // 2, h, w // 2, w),
    ]
    defects: list[dict[str, Any]] = []
    for label, r0, r1, c0, c1 in quads:
        q_gray = gray_arr[r0:r1, c0:c1] * 255.0
        q_heat = float(np.mean(norm_dev[r0:r1, c0:c1]))
        q_luma = float(np.mean(q_gray))
        q_std = float(np.std(q_gray))
        indicators: list[str] = []
        if q_luma < 45.0:
            indicators.append("Dim / Underexposed")
        elif q_luma > 215.0:
            indicators.append("Glare / Overexposed")
        if q_std < 18.0:
            indicators.append("Low Contrast / Blur")
        if q_heat >= 0.62:
            indicators.append("High Anomaly Hot-Spot")
        if indicators:
            defects.append({
                "region": label,
                "anomaly_score": round(q_heat, 3),
                "mean_luma": round(q_luma, 1),
                "indicators": indicators,
            })

    summary = {
        "peak_anomaly_score": round(float(np.max(norm_dev)), 3),
        "mean_anomaly_score": round(float(np.mean(norm_dev)), 3),
        "region_defects": defects,
    }
    return b64, summary


def _ensure_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(DB_PATH)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assessment_visits (
                visit_id TEXT PRIMARY KEY,
                timestamp TEXT,
                image_name TEXT,
                image_hash TEXT,
                model_name TEXT,
                predicted_class INTEGER,
                confidence REAL,
                class_probabilities TEXT,
                quality_class TEXT,
                quality_flags TEXT,
                triage_decision TEXT,
                primary_reason_code TEXT,
                reason_codes TEXT,
                mean_luma REAL,
                sharpness REAL,
                review_status TEXT DEFAULT 'PENDING',
                clinician_override TEXT,
                clinician_notes TEXT,
                reviewed_at TEXT,
                image_path TEXT
            )
        """)
        existing = {row[1] for row in conn.execute("PRAGMA table_info(assessment_visits)").fetchall()}
        extra_cols = {
            "inference_mode": "TEXT",
            "std_luma": "REAL",
            "mean_anomaly_score": "REAL",
            "peak_anomaly_score": "REAL",
            "region_defects": "TEXT",
        }
        for col, col_type in extra_cols.items():
            if col not in existing:
                conn.execute(f"ALTER TABLE assessment_visits ADD COLUMN {col} {col_type}")
        conn.commit()


# ══════════════════════════════════════════════════════════════════════════════
#  API Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": _utc_iso()}


@app.get("/config")
def get_config():
    thresholds = _load_thresholds()
    drift_path = REPORTS / "drift_monitoring_report.json"
    drift = {}
    if drift_path.exists():
        try:
            drift = json.loads(drift_path.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    default_model_loaded = _get_model("default_triage_model") is not None
    return _sanitize_json({
        "thresholds": thresholds,
        "models": ["default_triage_model", "mobilenet_v2", "efficientnet_b0", "resnet50"],
        "active_inference_mode": "pytorch_checkpoint" if default_model_loaded else "quality_heuristic_fallback",
        "drift_summary": drift,
    })


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    model_name: str = Form(default="default_triage_model"),
):
    # Validate extension
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    raw = await file.read()
    size_mb = len(raw) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise HTTPException(400, f"File too large: {size_mb:.1f} MB > {MAX_UPLOAD_MB} MB")

    # Validate PIL format
    try:
        with Image.open(BytesIO(raw)) as img:
            img.verify()
        with Image.open(BytesIO(raw)) as img2:
            fmt = (img2.format or "").upper()
        if fmt not in ALLOWED_PIL_FORMATS:
            raise HTTPException(400, f"Invalid image format: {fmt}")
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"Corrupted or unreadable image: {e}")

    # Core pipeline
    try:
        prep  = _preprocess(raw)
        model = _get_model(model_name)
        pred  = _predict(model, prep)
        thresholds = _load_thresholds()
        triage = _triage(pred, prep, thresholds)
        heatmap_b64, heatmap_summary = _compute_heatmap_and_defects(prep)
    except Exception as e:
        raise HTTPException(500, f"Pipeline error: {e}")

    # Persist to DB
    img_hash = hashlib.sha256(raw).hexdigest()
    now_iso = _utc_iso()
    visit_id = f"{img_hash[:16]}_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
    saved_image_url = None
    try:
        _ensure_db()
        ASSESSMENT_IMG_DIR.mkdir(parents=True, exist_ok=True)
        img_fname = f"{img_hash}.{ext.lstrip('.')}"
        img_path = ASSESSMENT_IMG_DIR / img_fname
        if not img_path.exists():
            img_path.write_bytes(raw)
        saved_image_url = f"/assessment-images/{img_fname}"

        with sqlite3.connect(str(DB_PATH)) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO assessment_visits (
                    visit_id, timestamp, image_name, image_hash, model_name,
                    predicted_class, confidence, class_probabilities,
                    quality_class, quality_flags, triage_decision,
                    primary_reason_code, reason_codes,
                    mean_luma, std_luma, sharpness, review_status, image_path,
                    inference_mode, mean_anomaly_score, peak_anomaly_score, region_defects
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                visit_id,
                now_iso,
                file.filename,
                img_hash,
                model_name,
                pred["pred_class"],
                pred["max_confidence"],
                json.dumps(pred["class_probabilities"]),
                prep["quality_class"],
                json.dumps(prep["quality_flags"]),
                triage["triage_decision"],
                triage["primary_reason_code"],
                json.dumps(triage["reason_codes"]),
                prep["mean_luma"],
                prep["std_luma"],
                prep["sharpness"],
                "PENDING",
                str(img_path),
                pred["inference_mode"],
                heatmap_summary["mean_anomaly_score"],
                heatmap_summary["peak_anomaly_score"],
                json.dumps(heatmap_summary["region_defects"]),
            ))
            conn.commit()
    except Exception as exc:
        logger.warning("Failed to persist assessment visit %s: %s", visit_id, exc)

    # Build thumbnail b64
    thumb_b64 = ""
    try:
        with Image.open(BytesIO(raw)) as im:
            im.thumbnail((320, 320))
            buf = BytesIO()
            im.save(buf, format="PNG")
            thumb_b64 = base64.b64encode(buf.getvalue()).decode()
    except Exception:
        pass

    return _sanitize_json({
        "visit_id": visit_id,
        "image_name": file.filename,
        "image_hash": img_hash,
        "image_url": saved_image_url,
        "model_name": model_name,
        "inference_mode": pred["inference_mode"],
        "thumbnail_b64": thumb_b64,
        "heatmap_b64": heatmap_b64,
        "heatmap_summary": heatmap_summary,
        "preprocessing": {
            "original_size":  prep["original_size"],
            "mean_luma":      prep["mean_luma"],
            "std_luma":       prep["std_luma"],
            "sharpness":      prep["sharpness"],
            "quality_class":  prep["quality_class"],
            "quality_flags":  prep["quality_flags"],
        },
        "prediction": {
            "pred_class":        pred["pred_class"],
            "pred_label":        pred["pred_label"],
            "max_confidence":    pred["max_confidence"],
            "inference_mode":    pred["inference_mode"],
            "class_probabilities": pred["class_probabilities"],
        },
        "triage": triage,
        "thresholds": thresholds,
    })


def _hydrate_history_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for col in ("class_probabilities", "quality_flags", "reason_codes", "region_defects"):
        if isinstance(d.get(col), str):
            try:
                d[col] = json.loads(d[col])
            except Exception:
                pass
    img_path_str = d.get("image_path")
    image_url = None
    if img_path_str:
        p = Path(str(img_path_str))
        if p.exists():
            image_url = f"/assessment-images/{p.name}"
    if not image_url and d.get("image_hash"):
        for ext in ("png", "jpg", "jpeg"):
            cand = ASSESSMENT_IMG_DIR / f"{d['image_hash']}.{ext}"
            if cand.exists():
                image_url = f"/assessment-images/{cand.name}"
                break
    d["image_url"] = image_url
    return d


@app.get("/history")
def get_history(limit: int = 200, status: str = "", decision: str = ""):
    if not DB_PATH.exists():
        return {"records": [], "total": 0}
    try:
        _ensure_db()
        with sqlite3.connect(str(DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            clauses: list[str] = []
            params: list[Any] = []
            if status:
                clauses.append("UPPER(review_status) = ?")
                params.append(status.upper())
            if decision:
                clauses.append("UPPER(triage_decision) = ?")
                params.append(decision.upper())
            q = "SELECT * FROM assessment_visits"
            if clauses:
                q += " WHERE " + " AND ".join(clauses)
            q += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(q, params).fetchall()
            records = [_hydrate_history_row(r) for r in rows]
        return _sanitize_json({"records": records, "total": len(records)})
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/review/{visit_id}")
def submit_review(
    visit_id: str,
    override: str = Form(...),
    notes: str = Form(default=""),
):
    if not DB_PATH.exists():
        raise HTTPException(404, "No assessment history found")
    allowed = {"ACCEPT", "HUMAN_REVIEW", "REJECT"}
    norm_override = override.upper().strip()
    if norm_override not in allowed:
        raise HTTPException(400, f"override must be one of {allowed}")
    try:
        _ensure_db()
        reviewed_at = _utc_iso()
        with sqlite3.connect(str(DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute("""
                UPDATE assessment_visits
                SET review_status='REVIEWED', clinician_override=?, clinician_notes=?, reviewed_at=?
                WHERE visit_id=?
            """, (norm_override, notes, reviewed_at, visit_id))
            if cur.rowcount == 0:
                raise HTTPException(404, f"Visit '{visit_id}' not found")
            conn.commit()
            updated_row = conn.execute(
                "SELECT * FROM assessment_visits WHERE visit_id=?", (visit_id,)
            ).fetchone()

            # Sync reviewed records to reports/human_review_log.csv
            try:
                reviewed_rows = conn.execute(
                    "SELECT visit_id, timestamp, image_name, model_name, predicted_class, confidence, triage_decision, review_status, clinician_override, clinician_notes, reviewed_at FROM assessment_visits WHERE UPPER(review_status) = 'REVIEWED' ORDER BY reviewed_at DESC"
                ).fetchall()
                if reviewed_rows:
                    REPORTS.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame([dict(r) for r in reviewed_rows]).to_csv(
                        REPORTS / "human_review_log.csv", index=False
                    )
            except Exception as csv_exc:
                logger.warning("Failed syncing human_review_log.csv: %s", csv_exc)

        record = _hydrate_history_row(updated_row) if updated_row else None
        return _sanitize_json({"ok": True, "visit_id": visit_id, "record": record})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/monitoring")
def get_monitoring():
    result: dict[str, Any] = {}
    # Site comparison
    site_csv = REPORTS / "site_a_b_c_comparison.csv"
    if site_csv.exists():
        try:
            df = pd.read_csv(site_csv)
            result["site_comparison"] = df.to_dict(orient="records")
        except Exception:
            result["site_comparison"] = []
    # Drift report
    drift_json = REPORTS / "drift_monitoring_report.json"
    if drift_json.exists():
        try:
            result["drift"] = json.loads(drift_json.read_text(encoding="utf-8-sig"))
        except Exception:
            result["drift"] = {}
    # Recent predictions log
    pred_log = REPORTS / "monitoring_predictions_log.csv"
    if pred_log.exists():
        try:
            df2 = pd.read_csv(pred_log)
            result["prediction_log"] = df2.tail(500).to_dict(orient="records")
        except Exception:
            result["prediction_log"] = []
    return _sanitize_json(result)


@app.get("/reports/summary")
def get_reports_summary():
    best_model = {}
    model_cmp = REPORTS / "all_three_models_comparison.json"
    if model_cmp.exists():
        try:
            best_model = json.loads(model_cmp.read_text(encoding="utf-8-sig"))
        except Exception:
            pass

    triage_report = {}
    triage_j = REPORTS / "triage_test_report.json"
    if triage_j.exists():
        try:
            triage_report = json.loads(triage_j.read_text(encoding="utf-8-sig"))
        except Exception:
            pass

    unusable = {}
    unusable_j = REPORTS / "unusable_image_recall_report.json"
    if unusable_j.exists():
        try:
            unusable = json.loads(unusable_j.read_text(encoding="utf-8-sig"))
        except Exception:
            pass

    calib = {}
    calib_j = REPORTS / "temperature_scaling_summary.json"
    if calib_j.exists():
        try:
            calib = json.loads(calib_j.read_text(encoding="utf-8-sig"))
        except Exception:
            pass

    return _sanitize_json({
        "best_model": best_model,
        "triage_report": triage_report,
        "unusable_recall": unusable,
        "calibration": calib,
    })


@app.get("/gallery")
def get_gallery():
    """Return display-card metadata for fundus audit scans and report charts."""
    audit_items: list[dict[str, Any]] = []
    manifest_path = REPORTS / "error_image_audit" / "error_image_audit_manifest.json"
    if manifest_path.exists():
        try:
            raw_list = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            for item in raw_list:
                fname = Path(str(item.get("staged_path", ""))).name
                if fname and (REPORTS / "error_image_audit" / fname).exists():
                    audit_items.append({
                        "id": f"audit_{item.get('rank', fname)}",
                        "kind": "fundus_scan",
                        "title": item.get("image_col", fname),
                        "filename": fname,
                        "url": f"/reports-assets/error_image_audit/{fname}",
                        "rank": item.get("rank"),
                        "y_true": item.get("y_true_3c"),
                        "y_pred": item.get("y_pred_3c"),
                        "confidence": item.get("max_confidence"),
                        "reason_code": item.get("primary_reason_code"),
                        "triage_decision": item.get("triage_decision"),
                    })
        except Exception:
            pass

    chart_meta = {
        "all_three_models_combined_comparison.png": ("Model Benchmark Dashboard", "Combined comparison of MobileNetV2, EfficientNet-B0, and ResNet50."),
        "pipeline_block_diagram_and_winners.png": ("Pipeline Architecture & Winners", "End-to-end RIQA pipeline flow and top-performing model summary."),
        "calibration_reliability_diagram.png": ("Pre-Calibration Reliability", "Expected Calibration Error (ECE) reliability diagram before scaling."),
        "post_calibration_reliability.png": ("Post-Calibration Reliability", "Reliability curve after temperature scaling evaluation."),
        "site_a_b_c_comparison_chart.png": ("Multi-Site Comparison", "Performance and distribution metrics across Sites A, B, and C."),
        "site_simulations_grid.png": ("Site Simulations Grid", "Simulated site-level quality and prediction distributions."),
        "final_monitoring_summary_chart.png": ("Monitoring & Drift Summary", "Cross-site drift indicators and reject-rate surveillance."),
        "class_distribution.png": ("POC Class Distribution", "Balanced 1,200-image distribution across severity levels 0–4."),
        "mobilenet_v2_test_confusion_matrix.png": ("MobileNetV2 Confusion Matrix", "Site A test-set 3-class confusion matrix."),
        "efficientnet_b0_site_c_confusion_matrix.png": ("EfficientNet-B0 Confusion Matrix", "Site C test-set 3-class confusion matrix."),
        "resnet50_site_b_confusion_matrix.png": ("ResNet50 Confusion Matrix", "Site B test-set 3-class confusion matrix."),
    }

    chart_items: list[dict[str, Any]] = []
    if REPORTS.exists():
        for png in sorted(REPORTS.glob("*.png")):
            title, desc = chart_meta.get(
                png.name,
                (png.stem.replace("_", " ").title(), "Generated diagnostic visualization from reports/."),
            )
            chart_items.append({
                "id": f"chart_{png.stem}",
                "kind": "diagnostic_chart",
                "title": title,
                "description": desc,
                "filename": png.name,
                "url": f"/reports-assets/{png.name}",
            })

    return _sanitize_json({
        "fundus_scans": audit_items,
        "diagnostic_charts": chart_items,
        "total": len(audit_items) + len(chart_items),
    })
