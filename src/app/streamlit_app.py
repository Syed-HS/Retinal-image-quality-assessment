from datetime import datetime
from io import BytesIO
import json
import html as pyhtml
import logging
from pathlib import Path
import traceback
from typing import Any
from matplotlib import colormaps
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import textwrap
import hashlib
import sqlite3

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG"}
MAX_UPLOAD_MB = 25.0
DECISION_OPTIONS = ["ACCEPT", "HUMAN_REVIEW", "REJECT"]

HUMAN_LABELS: dict[str, str] = {
    # Decisions & Statuses
    "ACCEPT": "Accept",
    "ACCEPTED": "Accepted",
    "HUMAN_REVIEW": "Human Review",
    "REVIEW": "Human Review",
    "REQUIRES_REVIEW": "Requires Review",
    "REJECT": "Reject",
    "REJECTED": "Rejected",
    "PENDING": "Pending",
    "REVIEWED": "Reviewed",
    # Quality & Drift
    "GRADABLE": "Gradable",
    "QUALITY_ISSUE": "Quality Issue",
    "STABLE": "Stable",
    "NO_DRIFT": "No Drift",
    "NONE": "None",
    "MODERATE_SHIFT": "Moderate Shift",
    "MODERATE": "Moderate",
    "DRIFT": "Drift Detected",
    "HIGH_DRIFT": "High Drift",
    "ALERT": "Alert",
    "INVALID": "Invalid",
    "LOW": "Low Risk",
    "LOW_RISK": "Low Risk",
    "MEDIUM": "Medium Risk",
    "HIGH": "High Risk",
    "HIGH_RISK": "High Risk",
    # Reason & Quality Flags
    "Q_LOW_LIGHT": "Low Illumination",
    "Q_OVEREXPOSED": "Overexposed",
    "Q_BLUR": "Motion or Focus Blur",
    "Q_LOW_CONTRAST": "Low Contrast",
    "Q_AFFECTS_TRIAGE": "Quality Impacts Triage",
    "M_REJECT_CLASS": "Model Reject Class",
    "M_LOW_CONFIDENCE": "Low Model Confidence",
    "AUTO_ACCEPT_CONFIDENT": "Auto-Accept Threshold Met",
    "UNCERTAIN_REVIEW_BAND": "Uncertain Review Band",
    "LOW_CONFIDENCE_REJECT": "Low Confidence Reject",
    "STANDARD_PASS": "Standard Pass",
    # Models
    "default_triage_model": "Default Triage Model",
    "model_v1": "Triage Model v1",
    "model_v2": "Triage Model v2",
}


def humanize_label(raw: Any, fallback: str = "Not Available") -> str:
    """Convert snake_case, UPPER_CASE, or code tokens into clean Title Case."""
    if raw is None:
        return fallback
    text = str(raw).strip()
    if not text or text.lower() in {"none", "nan", "null", "n/a"}:
        return fallback
    if text in HUMAN_LABELS:
        return HUMAN_LABELS[text]
    upper_key = text.upper().replace(" ", "_").replace("-", "_")
    if upper_key in HUMAN_LABELS:
        return HUMAN_LABELS[upper_key]
    cleaned = text.replace("_", " ").replace("-", " ")
    # Preserve common acronyms while title-casing
    words = []
    for word in cleaned.split():
        if word.upper() in {"ID", "AI", "CSV", "PNG", "JPG", "JPEG", "MB", "PX"}:
            words.append(word.upper())
        else:
            words.append(word.capitalize())
    return " ".join(words)


def humanize_flag_list(raw_flags: Any) -> str:
    """Convert comma-separated or list quality flags into readable Title Case."""
    if raw_flags is None:
        return "None"
    if isinstance(raw_flags, list):
        items = raw_flags
    else:
        items = [part.strip() for part in str(raw_flags).split(",") if part.strip()]
    if not items or (len(items) == 1 and items[0].lower() == "none"):
        return "None"
    return ", ".join(humanize_label(item, item) for item in items)


def build_theme_css() -> str:
    """Opt Edge Clinical Workspace Design System — Scaled Typography & High-Contrast Surfaces."""
    return textwrap.dedent("""
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap" rel="stylesheet">
    <style>
      :root {
        --oe-ink: #102a38;
        --oe-ink-soft: #334e5c;
        --oe-muted: #5b727e;
        --oe-muted-2: #7a8f9a;
        --oe-teal: #005f75;
        --oe-teal-bright: #087f96;
        --oe-teal-soft: #e6f4f6;
        --oe-canvas: #f3f7f8;
        --oe-surface: #ffffff;
        --oe-border: #dce6e9;
        --oe-border-strong: #c4d4d9;
        --oe-success: #127a52;
        --oe-warning: #9c5d0c;
        --oe-danger: #b02a37;
        --oe-radius: 12px;
        --oe-radius-sm: 8px;
        --oe-shadow: 0 4px 14px rgba(16, 42, 56, 0.05);
        --oe-shadow-hover: 0 8px 22px rgba(16, 42, 56, 0.09);
        --oe-font: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --oe-font-display: 'Manrope', 'DM Sans', sans-serif;
      }

      html {
        font-size: 16px;
      }

      html, body, [class*="css"], button, input, textarea, select {
        font-family: var(--oe-font);
        color: var(--oe-ink);
      }

      .stApp {
        background: var(--oe-canvas) !important;
      }

      .block-container {
        max-width: 1580px;
        padding: 1.75rem 2.4rem 3.5rem;
      }

      p, li, label, .stMarkdown {
        font-size: 0.98rem;
        line-height: 1.6;
      }

      h1, h2, h3 {
        color: var(--oe-ink);
        font-family: var(--oe-font-display);
        letter-spacing: -0.025em;
      }
      h1 { font-size: 2.05rem !important; font-weight: 800 !important; }
      h2 { font-size: 1.45rem !important; font-weight: 700 !important; }
      h3 { font-size: 1.18rem !important; font-weight: 700 !important; margin-bottom: 0.65rem !important; }

      /* Sidebar Navigation & Controls */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #005469 0%, #004354 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.12);
      }

      section[data-testid="stSidebar"] > div {
        padding-top: 1.5rem;
        padding-left: 1.25rem;
        padding-right: 1.25rem;
      }

      section[data-testid="stSidebar"] * {
        color: #f4f9fb;
      }

      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
      section[data-testid="stSidebar"] .stCaption,
      section[data-testid="stSidebar"] small {
        color: #d4e5ec !important;
        font-size: 0.92rem !important;
        line-height: 1.5;
      }

      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #ffffff !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        letter-spacing: 0 !important;
        text-transform: none !important;
        margin-bottom: 0.35rem !important;
      }

      /* Fix Sidebar Selectbox Contrast */
      section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.14) !important;
        border: 1px solid rgba(255, 255, 255, 0.32) !important;
        border-radius: 10px !important;
        min-height: 44px;
      }
      section[data-testid="stSidebar"] div[data-baseweb="select"] span,
      section[data-testid="stSidebar"] div[data-baseweb="select"] div {
        color: #ffffff !important;
        font-size: 0.95rem !important;
        font-weight: 600 !important;
      }

      /* Fix Sidebar File Uploader Contrast */
      section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: rgba(255, 255, 255, 0.10) !important;
        border: 1.5px dashed rgba(132, 232, 236, 0.7) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
      }
      section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span,
      section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small {
        color: #eef7fa !important;
        font-size: 0.88rem !important;
      }
      section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background: #ffffff !important;
        color: #004d60 !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.45rem 0.9rem !important;
      }

      section[data-testid="stSidebar"] hr {
        border-color: rgba(255, 255, 255, 0.16);
        margin: 1.35rem 0;
      }

      section[data-testid="stSidebar"] [data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.10) !important;
        border: 1px solid rgba(255, 255, 255, 0.20) !important;
        border-radius: 12px !important;
        padding: 14px 16px !important;
      }
      section[data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
        color: #d4e5ec !important;
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        text-transform: none !important;
        letter-spacing: 0 !important;
      }
      section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.75rem !important;
      }

      /* Executive Header */
      .oe-dashboard-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 14px;
        background: #ffffff;
        padding: 20px 26px;
        border: 1px solid var(--oe-border);
        border-radius: 12px 12px 0 0;
        box-shadow: 0 2px 10px rgba(16, 42, 56, 0.04);
      }

      .oe-header-title {
        font-family: var(--oe-font-display);
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--oe-ink);
        letter-spacing: -0.02em;
      }

      .oe-header-subtitle {
        font-size: 0.95rem;
        color: var(--oe-muted);
        margin-top: 3px;
      }

      .oe-header-status {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #e6f6ef;
        color: #127a52;
        border: 1px solid #b6e3cf;
        padding: 7px 14px;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 700;
      }

      .oe-status-dot {
        width: 8px;
        height: 8px;
        background: #127a52;
        border-radius: 50%;
      }

      .oe-header-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 24px;
        background: #f9fbfc;
        padding: 11px 26px;
        border: 1px solid var(--oe-border);
        border-top: none;
        border-radius: 0 0 12px 12px;
        color: var(--oe-ink-soft);
        font-size: 0.88rem;
        font-weight: 500;
      }

      /* Section Headers */
      .oe-section-eyebrow {
        color: var(--oe-teal-bright);
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        margin: 6px 0 3px;
      }

      .oe-section-title {
        color: var(--oe-ink);
        font-family: var(--oe-font-display);
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 14px;
        line-height: 1.3;
      }

      /* Containers & Native Metrics */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid var(--oe-border);
        border-radius: 14px;
        box-shadow: var(--oe-shadow);
        padding: 14px;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
      }

      div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: var(--oe-border-strong);
        box-shadow: var(--oe-shadow-hover);
      }

      [data-testid="stHorizontalBlock"] {
        gap: 1.15rem;
      }

      [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--oe-border);
        border-top: 3px solid var(--oe-teal-bright);
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: var(--oe-shadow);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
      }

      [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: var(--oe-shadow-hover);
      }

      [data-testid="stMetricLabel"] p {
        color: var(--oe-muted) !important;
        font-size: 0.9rem !important;
        font-weight: 700 !important;
        letter-spacing: 0 !important;
        text-transform: none !important;
      }

      [data-testid="stMetricValue"] {
        color: var(--oe-ink) !important;
        font-family: var(--oe-font-display);
        font-size: 1.95rem !important;
        font-weight: 800 !important;
        font-variant-numeric: tabular-nums;
      }

      /* Custom Clinical KPI Grid */
      .oe-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 16px;
        margin: 20px 0 24px;
        width: 100%;
      }

      .oe-kpi-card {
        background: #ffffff;
        border: 1px solid var(--oe-border);
        border-top: 3px solid var(--oe-teal);
        border-radius: 12px;
        padding: 20px 22px;
        min-height: 126px;
        box-shadow: var(--oe-shadow);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
      }

      .oe-kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: var(--oe-shadow-hover);
      }

      .oe-kpi-label {
        color: var(--oe-muted);
        font-size: 0.9rem;
        font-weight: 700;
        margin-bottom: 10px;
      }

      .oe-kpi-value {
        color: var(--oe-ink);
        font-family: var(--oe-font-display);
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
      }

      .oe-kpi-hint {
        color: var(--oe-muted-2);
        font-size: 0.85rem;
        margin-top: 10px;
      }

      /* Surveillance Summary Grid */
      .oe-summary-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin: 4px 0 1.25rem;
      }

      .oe-summary-card {
        min-width: 0;
        background: #ffffff;
        border: 1px solid var(--oe-border);
        border-top: 3px solid var(--oe-teal-bright);
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: var(--oe-shadow);
      }

      .oe-summary-label {
        color: var(--oe-muted);
        font-size: 0.9rem;
        font-weight: 700;
        margin-bottom: 8px;
      }

      .oe-summary-value {
        color: var(--oe-ink);
        font-family: var(--oe-font-display);
        font-size: 1.85rem;
        line-height: 1.15;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
      }

      .oe-summary-hint {
        color: var(--oe-muted-2);
        font-size: 0.84rem;
        margin-top: 8px;
      }

      /* Structured Clinical Assessment Detail Grid */
      .oe-clinical-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
        margin-top: 10px;
      }

      .oe-clinical-item {
        background: #f8fbfc;
        border: 1px solid var(--oe-border);
        border-radius: 10px;
        padding: 12px 15px;
      }

      .oe-clinical-item-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: var(--oe-muted);
        margin-bottom: 4px;
      }

      .oe-clinical-item-value {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--oe-ink);
        word-break: break-word;
      }

      /* Detail Rows, Badges, & Status Pills */
      .oe-detail-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 8px 14px;
        padding: 12px 4px;
        border-bottom: 1px solid #edf2f4;
        font-size: 0.95rem;
      }
      .oe-detail-row:last-child { border-bottom: 0; }
      .oe-detail-label { color: var(--oe-muted); font-weight: 600; }

      .oe-code-list {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 8px 0 14px;
      }

      .oe-code-pill {
        display: inline-flex;
        align-items: center;
        padding: 6px 12px;
        border-radius: 8px;
        background: #eef5f7;
        border: 1px solid #d5e4e8;
        color: #1f4556;
        font-size: 0.88rem;
        font-weight: 600;
      }

      .oe-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.88rem;
        font-weight: 700;
        line-height: 1.3;
        border: 1px solid transparent;
      }
      .oe-pill-stable { background: #e6f6ef; color: #127a52; border-color: #b6e3cf; }
      .oe-pill-moderate { background: #fef4e6; color: #9c5d0c; border-color: #f3d2a2; }
      .oe-pill-alert { background: #fdecec; color: #b02a37; border-color: #f2bec3; }
      .oe-pill-neutral { background: #eef3f6; color: #3b5362; border-color: #d4dfe5; }

      .oe-guidance-box {
        background: #f8fbfc;
        border: 1px solid var(--oe-border);
        border-left: 4px solid var(--oe-teal-bright);
        border-radius: 12px;
        padding: 20px 22px;
        color: var(--oe-ink-soft);
        font-size: 0.96rem;
        line-height: 1.65;
      }
      .oe-guidance-title {
        color: var(--oe-ink);
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 6px;
      }

      /* Tabs, Buttons & DataFrames */
      [data-testid="stDataFrame"] {
        border: 1px solid var(--oe-border);
        border-radius: 12px;
        overflow: hidden;
      }

      [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid var(--oe-border);
      }

      [data-testid="stTabs"] button[role="tab"] {
        font-size: 0.98rem !important;
        font-weight: 700 !important;
        padding: 10px 16px !important;
        color: var(--oe-muted);
      }

      [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--oe-teal) !important;
      }

      .stButton > button {
        border-radius: 10px;
        min-height: 44px;
        font-size: 0.95rem !important;
        font-weight: 700;
        border: 1px solid var(--oe-border-strong);
      }

      .stButton > button[kind="primary"] {
        background: linear-gradient(105deg, #00667d, #08889e);
        border: 1px solid #00667d;
        color: #ffffff;
      }

      [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid var(--oe-border);
        box-shadow: 0 4px 14px rgba(16, 42, 56, 0.07);
      }

      @media (max-width: 1100px) {
        .oe-kpi-grid, .oe-summary-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
      }
      @media (max-width: 680px) {
        .block-container { padding: 1.25rem 1rem 2.5rem; }
        .oe-kpi-grid, .oe-summary-grid, .oe-clinical-grid {
          grid-template-columns: 1fr;
        }
      }
    </style>
    """).strip()


def status_pill_html(label: str) -> str:
    norm = (label or "PENDING").strip().upper().replace(" ", "_")
    if norm in {
        "STABLE",
        "NO_DRIFT",
        "NONE",
        "GRADABLE",
        "ACCEPT",
        "ACCEPTED",
        "LOW",
        "LOW_RISK",
        "REVIEWED",
    }:
        cls = "oe-pill-stable"
    elif norm in {
        "MODERATE_SHIFT",
        "MODERATE",
        "HUMAN_REVIEW",
        "QUALITY_ISSUE",
        "MEDIUM",
    }:
        cls = "oe-pill-moderate"
    elif norm in {
        "DRIFT",
        "HIGH_DRIFT",
        "REJECT",
        "REJECTED",
        "HIGH",
        "HIGH_RISK",
        "ALERT",
        "INVALID",
    }:
        cls = "oe-pill-alert"
    else:
        cls = "oe-pill-neutral"
    display_label = pyhtml.escape(humanize_label(norm, "Pending"))
    return f'<span class="oe-pill {cls}">{display_label}</span>'


def configure_logger() -> logging.Logger:
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "streamlit_app_errors.log"
    logger = logging.getLogger("fundus_triage_app")
    logger.setLevel(logging.ERROR)
    if not logger.handlers:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
        logger.addHandler(fh)
    return logger


LOGGER = configure_logger()


def record_app_error(
    stage: str, message: str, exc: Exception | None = None, show_ui: bool = True
) -> None:
    detail = f"{message}: {exc}" if exc is not None else message
    LOGGER.error("[%s] %s", stage, detail)
    if exc is not None:
        LOGGER.error("[%s] Traceback:\n%s", stage, traceback.format_exc())
    errors: list[dict[str, str]] = st.session_state.get("error_history", [])
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "message": detail,
    }
    if not errors or errors[-1] != entry:
        errors.append(entry)
        st.session_state["error_history"] = errors[-25:]
    if show_ui:
        st.error(f"[{stage}] {detail}")


DB_PATH = Path(__file__).resolve().parent / "assessment_history.db"


def assessment_image_exists(image_hash: str) -> bool:
    """Check whether this image has already been recorded as a visit."""
    if not DB_PATH.exists():
        return False

    with sqlite3.connect(str(DB_PATH)) as conn:
        result = conn.execute(
            """
            SELECT 1
            FROM assessment_visits
            WHERE image_hash = ?
            LIMIT 1
            """,
            (image_hash,),
        ).fetchone()

    return result is not None


def save_assessment_record(
    record: dict[str, Any],
    image_hash: str,
    model_name: str,
    image_bytes: bytes,
) -> None:
    """Save an assessment and its original image for future clinical review."""
    conn = sqlite3.connect(str(DB_PATH))
    image_dir = DB_PATH.parent / "assessment_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    extension = Path(record.get("image_name", "")).suffix.lower()
    if extension not in {".png", ".jpg", ".jpeg"}:
        extension = ".jpg"

    image_path = image_dir / f"{image_hash}{extension}"

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS assessment_visits (
                visit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                image_name TEXT,
                model_name TEXT,
                image_hash TEXT,
                predicted_class TEXT,
                confidence REAL,
                class_probabilities TEXT,
                quality_class TEXT,
                quality_flags TEXT,
                mean_luma REAL,
                contrast REAL,
                sharpness REAL,
                triage_decision TEXT,
                primary_reason TEXT,
                mean_anomaly_score REAL,
                peak_anomaly_score REAL,
                image_path TEXT,
                review_status TEXT DEFAULT 'PENDING',
                priority INTEGER DEFAULT 0,
                priority_timestamp TEXT,
                reviewer_decision TEXT,
                reviewer_id TEXT,
                review_notes TEXT,
                review_timestamp TEXT,
                override_applied INTEGER DEFAULT 0
            )
            """)

        existing_columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(assessment_visits)").fetchall()
        }

        new_columns = {
            "image_path": "TEXT",
            "review_status": "TEXT DEFAULT 'PENDING'",
            "priority": "INTEGER DEFAULT 0",
            "priority_timestamp": "TEXT",
            "reviewer_decision": "TEXT",
            "reviewer_id": "TEXT",
            "review_notes": "TEXT",
            "review_timestamp": "TEXT",
            "override_applied": "INTEGER DEFAULT 0",
        }

        for column_name, column_type in new_columns.items():
            if column_name not in existing_columns:
                conn.execute(
                    f"ALTER TABLE assessment_visits ADD COLUMN {column_name} {column_type}"
                )

        if not image_path.exists():
            image_path.write_bytes(image_bytes)

        conn.execute(
            """
            INSERT INTO assessment_visits (
                timestamp,
                image_name,
                model_name,
                image_hash,
                predicted_class,
                confidence,
                class_probabilities,
                quality_class,
                quality_flags,
                mean_luma,
                contrast,
                sharpness,
                triage_decision,
                primary_reason,
                mean_anomaly_score,
                peak_anomaly_score,
                image_path,
                review_status,
                priority
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["image_name"],
                model_name,
                image_hash,
                record["predicted_class"],
                record["confidence"],
                json.dumps(record["class_probabilities"]),
                record["quality_class"],
                record["quality_flags"],
                record["mean_luma"],
                record["contrast"],
                record["sharpness"],
                record["triage_decision"],
                record["primary_reason"],
                record["mean_anomaly_score"],
                record["peak_anomaly_score"],
                str(image_path),
                "PENDING",
                0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "selected_model": "default_triage_model",
        "uploaded_image_bytes": None,
        "uploaded_image_name": None,
        "format_valid": False,
        "format_message": "No image uploaded.",
        "size_valid": False,
        "size_mb": 0.0,
        "size_message": "No image uploaded.",
        "preprocessed_data": None,
        "prediction_result": None,
        "triage_result": None,
        "defect_analysis": None,
        "human_review_records": [],
        "error_history": [],
        "monitoring_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def validate_image_format(file_name: str, raw_bytes: bytes) -> tuple[bool, str]:
    try:
        if not file_name or not isinstance(file_name, str):
            return False, "Missing or invalid file name."
        ext = Path(file_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return (
                False,
                f"Unsupported extension '{ext or 'none'}'. Allowed: PNG, JPG, JPEG.",
            )
        with Image.open(BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(BytesIO(raw_bytes)) as check:
            fmt = (check.format or "").upper()
        if fmt not in ALLOWED_PIL_FORMATS:
            return (
                False,
                f"Invalid decoded format '{fmt or 'UNKNOWN'}'. Allowed: PNG, JPEG.",
            )
        return True, f"Valid {fmt} ({ext})"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        record_app_error(
            "Format Validation",
            f"Failed to inspect image '{file_name}'",
            exc,
            show_ui=False,
        )
        return False, f"Unreadable or corrupted file: {exc}"
    except Exception as exc:
        record_app_error(
            "Format Validation",
            f"Unexpected error validating '{file_name}'",
            exc,
            show_ui=False,
        )
        return False, f"Unexpected format validation error: {exc}"


def validate_upload_size(
    raw_bytes: bytes, max_mb: float = MAX_UPLOAD_MB
) -> tuple[bool, float, str]:
    try:
        if raw_bytes is None:
            return False, 0.0, "No file payload received."
        size_bytes = len(raw_bytes)
        size_mb = size_bytes / (1024.0 * 1024.0)
        if size_bytes == 0:
            return False, 0.0, "Uploaded file is empty (0 bytes)."
        if size_mb > max_mb:
            return (
                False,
                round(size_mb, 2),
                f"Size ({size_mb:.2f} MB) exceeds {max_mb:.1f} MB limit.",
            )
        return (
            True,
            round(size_mb, 2),
            f"Valid size ({size_mb:.2f} MB / {max_mb:.1f} MB max)",
        )
    except Exception as exc:
        record_app_error(
            "Size Validation", "Failed to evaluate upload size", exc, show_ui=False
        )
        return False, 0.0, f"Size validation error: {exc}"


@st.cache_resource
def load_selected_model(model_name: str) -> dict[str, Any]:
    thresholds: dict[str, Any] = {
        "accept_threshold": 0.75,
        "review_threshold": 0.50,
        "reject_threshold": 0.50,
        "reject_class": 2,
    }
    warnings: list[str] = []
    thresh_file = Path("reports") / "triage_thresholds.json"
    if thresh_file.exists():
        try:
            loaded = json.loads(thresh_file.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if k == "reject_class":
                        thresholds[k] = int(v)
                    elif isinstance(v, (int, float)):
                        fval = float(v)
                        if 0.0 <= fval <= 1.0:
                            thresholds[k] = fval
                        else:
                            warnings.append(
                                f"Ignored out-of-range {k}={fval}; using default."
                            )
                    else:
                        thresholds[k] = v
            else:
                warnings.append(
                    "triage_thresholds.json was not a JSON object; using defaults."
                )
        except Exception as exc:
            warnings.append(
                f"Could not parse triage_thresholds.json ({exc}); using defaults."
            )
    ckpt_candidates = [
        Path("models") / f"{model_name}.pt",
        Path("models") / f"{model_name}.pth",
        Path("models") / "best_model.pt",
        Path("checkpoints") / f"{model_name}.pt",
    ]
    ckpt_path = next((str(p) for p in ckpt_candidates if p.exists()), None)
    model_obj = None
    if ckpt_path:
        try:
            import torch

            loaded_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if hasattr(loaded_obj, "eval"):
                loaded_obj.eval()
                model_obj = loaded_obj
            else:
                warnings.append(
                    f"Checkpoint '{ckpt_path}' is not a callable model; using fallback scoring."
                )
        except Exception as exc:
            warnings.append(
                f"Failed to load checkpoint '{ckpt_path}' ({exc}); using fallback scoring."
            )
    return {
        "model_name": model_name,
        "checkpoint_path": ckpt_path,
        "model_obj": model_obj,
        "thresholds": thresholds,
        "load_warnings": warnings,
    }


@st.cache_data(ttl=15)
def load_monitoring_artifacts() -> dict[str, Any]:
    reports_dir = Path("reports")
    site_csv = reports_dir / "site_a_b_c_comparison.csv"
    drift_json = reports_dir / "drift_monitoring_report.json"
    chart_png = reports_dir / "final_monitoring_summary_chart.png"
    site_df: pd.DataFrame | None = None
    drift_payload: dict[str, Any] = {}
    notes: list[str] = []
    if site_csv.exists():
        try:
            site_df = pd.read_csv(site_csv)
        except Exception as exc:
            notes.append(f"Failed reading site_a_b_c_comparison.csv: {exc}")
    else:
        notes.append("site_a_b_c_comparison.csv not found yet.")
    if drift_json.exists():
        try:
            drift_payload = json.loads(drift_json.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            notes.append(f"Failed reading drift_monitoring_report.json: {exc}")
    else:
        notes.append("drift_monitoring_report.json not found yet.")
    return {
        "site_df": site_df,
        "drift_payload": drift_payload,
        "chart_path": str(chart_png) if chart_png.exists() else None,
        "notes": notes,
    }


def preprocess_image(
    raw_bytes: bytes, target_size: tuple[int, int] = (224, 224)
) -> dict[str, Any]:
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            orig_w, orig_h = rgb.size

            if orig_w < 8 or orig_h < 8:
                raise ValueError(f"Image dimensions ({orig_w}x{orig_h}) are too small.")

            gray = np.asarray(rgb.convert("L"), dtype=np.float32)
            mean_luma = float(np.mean(gray))
            std_luma = float(np.std(gray))

            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            sharpness = float(np.sqrt(np.mean(gx[:-1, :] ** 2 + gy[:, :-1] ** 2)))

            quality_flags: list[str] = []
            if mean_luma < 45.0:
                quality_flags.append("Q_LOW_LIGHT")
            elif mean_luma > 215.0:
                quality_flags.append("Q_OVEREXPOSED")

            if sharpness < 6.0:
                quality_flags.append("Q_BLUR")

            if std_luma < 20.0:
                quality_flags.append("Q_LOW_CONTRAST")

            quality_class = "GRADABLE" if not quality_flags else "QUALITY_ISSUE"

            resized = rgb.resize(target_size, Image.Resampling.BILINEAR)
            norm_arr = np.asarray(resized, dtype=np.float32) / 255.0

        return {
            "original_size": (orig_w, orig_h),
            "tensor_shape": (1, 3, target_size[1], target_size[0]),
            "normalized_array": norm_arr,
            "mean_luma": round(mean_luma, 2),
            "std_luma": round(std_luma, 2),
            "sharpness": round(sharpness, 2),
            "quality_class": quality_class,
            "quality_flags": quality_flags,
        }
    except Exception as exc:
        record_app_error(
            "Preprocessing",
            "Image preprocessing failed",
            exc,
            show_ui=True,
        )
        raise


def run_prediction_pipeline(
    model_bundle: dict[str, Any], prep: dict[str, Any]
) -> dict[str, Any]:
    try:
        probs = None
        model_obj = model_bundle.get("model_obj")
        if model_obj is not None:
            try:
                import torch

                chw = np.transpose(prep["normalized_array"], (2, 0, 1))[
                    None, ...
                ].astype(np.float32)
                with torch.no_grad():
                    logits = model_obj(torch.from_numpy(chw))
                    p = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                if p.shape[0] >= 3 and np.all(np.isfinite(p[:3])):
                    probs = p[:3] / np.sum(p[:3])
            except Exception as exc:
                record_app_error(
                    "Model Inference",
                    "Model forward pass failed; using fallback estimate",
                    exc,
                    show_ui=False,
                )
                probs = None
        if probs is None:
            luma_factor = abs((prep["mean_luma"] / 255.0) - 0.5)
            blur_factor = max(0.0, 1.0 - (prep["sharpness"] / 20.0))
            p2 = float(
                np.clip(0.10 + 0.45 * blur_factor + 0.25 * luma_factor, 0.02, 0.85)
            )
            p1 = float(np.clip(0.20 + 0.15 * blur_factor, 0.05, 0.60))
            p0 = max(0.02, 1.0 - p1 - p2)
            arr = np.array([p0, p1, p2], dtype=np.float64)
            probs = arr / np.sum(arr)
        pred_class = int(np.argmax(probs))
        max_conf = float(np.max(probs))
        class_labels = {
            0: "Class 0 (Non-Referable)",
            1: "Class 1 (Referable / Review)",
            2: "Class 2 (Reject / Ungradable)",
        }
        return {
            "pred_class": pred_class,
            "pred_label": class_labels.get(pred_class, f"Class {pred_class}"),
            "max_confidence": round(max_conf, 4),
            "class_probabilities": {
                "class_0": round(float(probs[0]), 4),
                "class_1": round(float(probs[1]), 4),
                "class_2": round(float(probs[2]), 4),
            },
        }
    except Exception as exc:
        record_app_error(
            "Prediction Pipeline",
            "Failed to compute class predictions",
            exc,
            show_ui=True,
        )
        raise


def run_triage_engine(
    model_bundle: dict[str, Any], prep: dict[str, Any], pred: dict[str, Any]
) -> dict[str, Any]:
    try:
        cfg = model_bundle["thresholds"]
        reject_class = int(cfg.get("reject_class", 2))
        accept_t = float(
            cfg.get("accept_threshold", cfg.get("confidence_threshold", 0.75))
        )
        review_t = float(cfg.get("review_threshold", 0.50))
        reject_t = float(cfg.get("reject_threshold", 0.50))
        pred_class = int(pred["pred_class"])
        conf = float(pred["max_confidence"])
        q_flags = list(prep["quality_flags"])
        reasons: list[str] = list(q_flags)
        if pred_class == reject_class and conf >= reject_t:
            decision = "REJECT"
            reasons.append("M_REJECT_CLASS")
        elif q_flags and conf < accept_t:
            decision = (
                "REJECT"
                if ("Q_BLUR" in q_flags and conf < review_t)
                else "HUMAN_REVIEW"
            )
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
        reasons = list(dict.fromkeys(reasons))
        return {
            "triage_decision": decision,
            "primary_reason_code": reasons[0] if reasons else "STANDARD_PASS",
            "reason_codes": reasons,
        }
    except Exception as exc:
        record_app_error(
            "Triage Engine", "Failed to evaluate triage decision", exc, show_ui=True
        )
        raise


def compute_heatmap_and_defects(
    prep: dict[str, Any], alpha: float = 0.45
) -> dict[str, Any]:
    try:
        arr = prep["normalized_array"]
        gray = np.mean(arr, axis=2).astype(np.float32)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        grad_mag = np.sqrt(gx**2 + gy**2)
        local_mean = float(np.mean(gray))
        exposure_anomaly = np.abs(gray - local_mean)
        h, w = gray.shape
        combined = 0.6 * exposure_anomaly + 0.4 * grad_mag
        c_min, c_max = float(np.min(combined)), float(np.max(combined))
        norm_map = (combined - c_min) / max(1e-6, c_max - c_min)
        map_img = Image.fromarray((norm_map * 255.0).astype(np.uint8), mode="L")
        smooth_map = (
            np.asarray(
                map_img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32
            )
            / 255.0
        )
        colored = colormaps.get_cmap("jet")(smooth_map)[:, :, :3]
        overlay = np.clip((1.0 - alpha) * arr + alpha * colored, 0.0, 1.0)
        overlay_pil = Image.fromarray((overlay * 255.0).astype(np.uint8), mode="RGB")
        quad_names = [
            ("Top-Left", 0, h // 2, 0, w // 2),
            ("Top-Right", 0, h // 2, w // 2, w),
            ("Bottom-Left", h // 2, h, 0, w // 2),
            ("Bottom-Right", h // 2, h, w // 2, w),
        ]
        defects: list[dict[str, Any]] = []
        for q_label, r0, r1, c0, c1 in quad_names:
            q_gray = gray[r0:r1, c0:c1] * 255.0
            q_heat = float(np.mean(smooth_map[r0:r1, c0:c1]))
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
                defects.append(
                    {
                        "region": q_label,
                        "anomaly_score": round(q_heat, 3),
                        "mean_luma": round(q_luma, 1),
                        "indicators": indicators,
                    }
                )
        return {
            "overlay_image": overlay_pil,
            "peak_anomaly_score": round(float(np.max(smooth_map)), 3),
            "mean_anomaly_score": round(float(np.mean(smooth_map)), 3),
            "region_defects": defects,
        }
    except Exception as exc:
        record_app_error(
            "Defect Heatmap",
            "Failed to generate heatmap or defect indicators",
            exc,
            show_ui=True,
        )
        raise


def save_review_log_csv(records: list[dict[str, Any]]) -> Path:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_csv = reports_dir / "human_review_log.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    return out_csv


def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding-bottom: 0.6rem;">
                <div style="display:flex; align-items:center; gap:12px; margin-bottom:14px;">
                    <div style="width:40px; height:40px; border-radius:12px; background:linear-gradient(135deg,#17b8be,#087f8c); display:flex; align-items:center; justify-content:center; font-size:20px; color:#fff; font-weight:800; box-shadow:0 4px 12px rgba(0,0,0,0.18);">O</div>
                    <div>
                      <div style="display:flex; align-items:baseline; gap:4px; line-height:1;"><span style="font-size:1.55rem; font-weight:800; color:#8ceae6; letter-spacing:-0.02em;">OPT</span><span style="font-size:1.05rem; font-weight:700; color:#ffffff;">Edge</span></div>
                      <div style="font-size:1.02rem; font-weight:700; color:#ffffff; line-height:1.2;">Clinical Workspace</div>
                    </div>
                </div>
                <div style="font-size:0.92rem; color:#d4e5ec; line-height:1.55;">
                    Configure the inference engine, upload a retinal scan, and manage clinical triage.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        st.markdown(
            '<div style="font-size:1.02rem; font-weight:700; color:#ffffff; margin-bottom:0.4rem;">Model Configuration</div>',
            unsafe_allow_html=True,
        )
        st.selectbox(
            "Active Triage Model",
            options=["default_triage_model", "model_v1", "model_v2"],
            format_func=humanize_label,
            key="selected_model",
        )
        try:
            model_bundle = load_selected_model(st.session_state["selected_model"])
        except Exception as exc:
            record_app_error(
                "Model Loader",
                "Failed to load selected model configuration",
                exc,
                show_ui=True,
            )
            model_bundle = {
                "model_name": st.session_state["selected_model"],
                "checkpoint_path": None,
                "model_obj": None,
                "thresholds": {
                    "accept_threshold": 0.75,
                    "review_threshold": 0.50,
                    "reject_threshold": 0.50,
                    "reject_class": 2,
                },
                "load_warnings": [],
            }
        engine_display = (
            model_bundle["checkpoint_path"] or "Threshold & Signal Heuristic"
        )
        st.caption(f"Inference Engine: {engine_display}")
        for warn in model_bundle.get("load_warnings", []):
            st.warning(warn)

        st.markdown("---")
        st.markdown(
            '<div style="font-size:1.02rem; font-weight:700; color:#ffffff; margin-bottom:0.4rem;">Fundus Scan Upload</div>',
            unsafe_allow_html=True,
        )
        try:
            uploaded = st.file_uploader(
                "Select Retinal Image (PNG, JPG, JPEG)",
                type=["png", "jpg", "jpeg"],
                key="fundus_uploader",
            )
            if uploaded is not None:
                raw = uploaded.getvalue()
                st.session_state["uploaded_image_bytes"] = raw
                st.session_state["uploaded_image_name"] = uploaded.name
                fmt_ok, fmt_msg = validate_image_format(uploaded.name, raw)
                size_ok, size_mb, size_msg = validate_upload_size(raw, MAX_UPLOAD_MB)
                st.session_state["format_valid"] = fmt_ok
                st.session_state["format_message"] = fmt_msg
                st.session_state["size_valid"] = size_ok
                st.session_state["size_mb"] = size_mb
                st.session_state["size_message"] = size_msg
                if fmt_ok:
                    st.success(fmt_msg)
                else:
                    st.error(fmt_msg)
                if size_ok:
                    st.success(size_msg)
                else:
                    st.error(size_msg)
            else:
                st.session_state["uploaded_image_bytes"] = None
                st.session_state["uploaded_image_name"] = None
                st.session_state["last_monitoring_image_hash"] = None
                st.session_state["last_duplicate_notice_hash"] = None
                st.session_state["format_valid"] = False
                st.session_state["format_message"] = "No image uploaded."
                st.session_state["size_valid"] = False
                st.session_state["size_mb"] = 0.0
                st.session_state["size_message"] = "No image uploaded."
                st.caption("Accepted formats: PNG, JPG, or JPEG up to 25 MB.")
        except Exception as exc:
            record_app_error(
                "Upload Component", "Error handling uploaded file", exc, show_ui=True
            )

        st.markdown("---")
        st.markdown(
            '<div style="font-size:1.02rem; font-weight:700; color:#ffffff; margin-bottom:0.5rem;">Session Activity</div>',
            unsafe_allow_html=True,
        )
        total_db_reviews = 0
        if DB_PATH.exists():
            try:
                with sqlite3.connect(str(DB_PATH)) as conn:
                    row = conn.execute(
                        "SELECT COUNT(*) FROM assessment_visits WHERE UPPER(COALESCE(review_status, '')) = 'REVIEWED'"
                    ).fetchone()
                    if row:
                        total_db_reviews = int(row[0])
            except Exception:
                total_db_reviews = len(st.session_state["human_review_records"])
        st.metric(
            "Completed Reviews",
            max(total_db_reviews, len(st.session_state["human_review_records"])),
        )

        if st.session_state["error_history"]:
            st.markdown("---")
            st.caption(
                f"{len(st.session_state['error_history'])} system error(s) logged."
            )
            if st.button("Clear Error Log", use_container_width=True):
                st.session_state["error_history"] = []
                st.rerun()
    return model_bundle


def render_top_banner(model_bundle: dict[str, Any]) -> None:
    model_name = pyhtml.escape(
        humanize_label(model_bundle.get("model_name"), "Default Triage Model")
    )
    checkpoint = model_bundle.get("checkpoint_path")
    engine_label = "Trained Checkpoint" if checkpoint else "Signal-Based Heuristic"
    workspace = pyhtml.escape(humanize_label(Path.cwd().name, "Clinical Workspace"))

    st.html(
        f"""
        <div class="oe-dashboard-header">
            <div>
                <div class="oe-header-title">
                    Clinical Intelligence Dashboard
                </div>
                <div class="oe-header-subtitle">
                    Automated Retinal Fundus Triage &amp; Image Quality Surveillance
                </div>
            </div>
            <div class="oe-header-status">
                <span class="oe-status-dot"></span>
                Workspace Ready
            </div>
        </div>
        <div class="oe-header-meta">
            <span><strong>Platform:</strong> Opt Edge Clinical Workspace</span>
            <span><strong>Active Model:</strong> {model_name}</span>
            <span><strong>Inference Mode:</strong> {pyhtml.escape(engine_label)}</span>
            <span><strong>Environment:</strong> {workspace}</span>
        </div>
        """,
    )


def format_probability_summary(raw_probs: Any) -> str:
    """Turn JSON class probability dictionary into a scannable percentage summary."""
    if not raw_probs:
        return "Not Available"
    try:
        parsed = json.loads(raw_probs) if isinstance(raw_probs, str) else raw_probs
        if not isinstance(parsed, dict):
            return str(raw_probs)
        p0 = float(parsed.get("class_0", 0.0)) * 100
        p1 = float(parsed.get("class_1", 0.0)) * 100
        p2 = float(parsed.get("class_2", 0.0)) * 100
        return f"Non-Ref: {p0:.0f}% · Review: {p1:.0f}% · Reject: {p2:.0f}%"
    except Exception:
        return str(raw_probs)


def render_monitoring_section() -> None:
    st.markdown(
        '<div class="oe-section-eyebrow">Image Assessment Surveillance</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="oe-section-title">Live Assessment History</div>',
        unsafe_allow_html=True,
    )

    history_df = pd.DataFrame()
    if DB_PATH.exists():
        try:
            with sqlite3.connect(str(DB_PATH)) as conn:
                history_df = pd.read_sql_query(
                    """
                    SELECT
                        visit_id,
                        timestamp,
                        image_name,
                        model_name,
                        predicted_class,
                        confidence,
                        class_probabilities,
                        quality_class,
                        quality_flags,
                        triage_decision,
                        primary_reason,
                        mean_luma,
                        contrast,
                        sharpness,
                        mean_anomaly_score,
                        peak_anomaly_score
                    FROM assessment_visits
                    ORDER BY visit_id DESC
                    """,
                    conn,
                )
        except sqlite3.OperationalError as exc:
            st.warning(f"Assessment history table is not available yet: {exc}")

    if history_df.empty:
        session_history = st.session_state.get("monitoring_history", [])
        if session_history:
            history_df = pd.DataFrame(session_history)

    with st.container(border=True):
        if not history_df.empty:
            decisions = (
                history_df["triage_decision"]
                .fillna("")
                .astype(str)
                .str.strip()
                .str.upper()
                .str.replace(" ", "_", regex=False)
                .str.replace("-", "_", regex=False)
            )

            accepted = int(decisions.isin(["ACCEPT", "ACCEPTED"]).sum())
            human_review = int(
                decisions.isin(["HUMAN_REVIEW", "REVIEW", "REQUIRES_REVIEW"]).sum()
            )
            rejected = int(decisions.isin(["REJECT", "REJECTED"]).sum())
            total_images = len(history_df)

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Images Assessed", f"{total_images:,}")
            col2.metric("Accepted", f"{accepted:,}")
            col3.metric("Human Review", f"{human_review:,}")
            col4.metric("Rejected", f"{rejected:,}")

            st.markdown("### Individual Image Assessment Records")

            clean_history = history_df.copy()
            if "model_name" in clean_history.columns:
                clean_history["model_name"] = clean_history["model_name"].apply(
                    humanize_label
                )
            if "quality_class" in clean_history.columns:
                clean_history["quality_class"] = clean_history["quality_class"].apply(
                    humanize_label
                )
            if "quality_flags" in clean_history.columns:
                clean_history["quality_flags"] = clean_history["quality_flags"].apply(
                    humanize_flag_list
                )
            if "triage_decision" in clean_history.columns:
                clean_history["triage_decision"] = clean_history[
                    "triage_decision"
                ].apply(humanize_label)
            if "primary_reason" in clean_history.columns:
                clean_history["primary_reason"] = clean_history["primary_reason"].apply(
                    humanize_label
                )
            if "class_probabilities" in clean_history.columns:
                clean_history["class_probabilities"] = clean_history[
                    "class_probabilities"
                ].apply(format_probability_summary)
            if "confidence" in clean_history.columns:
                clean_history["confidence"] = (
                    pd.to_numeric(clean_history["confidence"], errors="coerce") * 100.0
                )

            display_columns = [
                "visit_id",
                "timestamp",
                "image_name",
                "predicted_class",
                "confidence",
                "triage_decision",
                "quality_class",
                "primary_reason",
                "quality_flags",
                "class_probabilities",
                "mean_anomaly_score",
                "peak_anomaly_score",
                "mean_luma",
                "contrast",
                "sharpness",
                "model_name",
            ]
            available_columns = [
                col for col in display_columns if col in clean_history.columns
            ]

            st.dataframe(
                clean_history[available_columns],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "visit_id": st.column_config.NumberColumn(
                        "Visit ID", format="#%d", width="small"
                    ),
                    "timestamp": st.column_config.TextColumn(
                        "Assessment Time", width="medium"
                    ),
                    "image_name": st.column_config.TextColumn(
                        "Image File", width="medium"
                    ),
                    "predicted_class": st.column_config.TextColumn(
                        "Predicted Class", width="medium"
                    ),
                    "confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                        width="small",
                    ),
                    "triage_decision": st.column_config.TextColumn(
                        "Triage Decision", width="small"
                    ),
                    "quality_class": st.column_config.TextColumn(
                        "Image Quality", width="small"
                    ),
                    "primary_reason": st.column_config.TextColumn(
                        "Primary Reason", width="medium"
                    ),
                    "quality_flags": st.column_config.TextColumn(
                        "Quality Flags", width="medium"
                    ),
                    "class_probabilities": st.column_config.TextColumn(
                        "Class Probability Split", width="large"
                    ),
                    "mean_anomaly_score": st.column_config.NumberColumn(
                        "Mean Anomaly", format="%.3f", width="small"
                    ),
                    "peak_anomaly_score": st.column_config.NumberColumn(
                        "Peak Anomaly", format="%.3f", width="small"
                    ),
                    "mean_luma": st.column_config.NumberColumn(
                        "Brightness", format="%.1f", width="small"
                    ),
                    "contrast": st.column_config.NumberColumn(
                        "Contrast", format="%.1f", width="small"
                    ),
                    "sharpness": st.column_config.NumberColumn(
                        "Sharpness", format="%.1f", width="small"
                    ),
                    "model_name": st.column_config.TextColumn(
                        "Model Version", width="medium"
                    ),
                },
            )
        else:
            st.markdown(
                """
                <div class="oe-guidance-box">
                    <div class="oe-guidance-title">
                        No Image Assessments Recorded Yet
                    </div>
                    Upload and validate a retinal fundus image in the sidebar to populate the assessment history table automatically.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown(
        '<div class="oe-section-title">Multi-Site Surveillance</div>',
        unsafe_allow_html=True,
    )

    mon = load_monitoring_artifacts()
    site_df: pd.DataFrame | None = mon.get("site_df")
    drift_payload: dict[str, Any] = mon.get("drift_payload") or {}

    with st.container(border=True):
        if site_df is not None and not site_df.empty:
            drift_comps = drift_payload.get("site_drift_comparisons", [])
            drifted_count = sum(
                1
                for d in drift_comps
                if str(d.get("drift_status", "")).upper()
                not in {"", "NO_DRIFT", "NONE", "STABLE"}
            )
            overall_status = str(
                drift_payload.get("overall_status")
                or ("MODERATE_SHIFT" if drifted_count > 0 else "STABLE")
            ).upper()

            minutes_saved = (
                f"{float(site_df['estimated_grader_minutes_saved'].sum()):,.1f} min"
                if "estimated_grader_minutes_saved" in site_df.columns
                else "Not Available"
            )
            site_count = f"{len(site_df):,}"
            drift_count = f"{drifted_count if drift_comps else 0:,}"

            st.markdown(
                f"""
                <div class="oe-summary-grid">
                    <div class="oe-summary-card">
                        <div class="oe-summary-label">Monitored Sites</div>
                        <div class="oe-summary-value">{site_count}</div>
                        <div class="oe-summary-hint">Active clinic locations</div>
                    </div>
                    <div class="oe-summary-card">
                        <div class="oe-summary-label">Grader Time Recovered</div>
                        <div class="oe-summary-value">{minutes_saved}</div>
                        <div class="oe-summary-hint">Estimated cumulative time saved</div>
                    </div>
                    <div class="oe-summary-card">
                        <div class="oe-summary-label">Drift Flags</div>
                        <div class="oe-summary-value">{drift_count}</div>
                        <div class="oe-summary-hint">Sites requiring monitoring attention</div>
                    </div>
                    <div class="oe-summary-card">
                        <div class="oe-summary-label">Surveillance Status</div>
                        <div style="padding-top:4px">
                            {status_pill_html(overall_status)}
                        </div>
                        <div class="oe-summary-hint">Aggregate population-shift signal</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("### Site Comparison Records")
            formatted_site_df = site_df.copy()
            formatted_site_df.columns = [
                humanize_label(c) for c in formatted_site_df.columns
            ]
            for col in formatted_site_df.columns:
                if formatted_site_df[col].dtype == object:
                    formatted_site_df[col] = formatted_site_df[col].apply(
                        lambda x: (
                            humanize_label(x, str(x))
                            if isinstance(x, str) and "_" in x
                            else x
                        )
                    )

            st.dataframe(
                formatted_site_df,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.markdown(
                """
                <div class="oe-guidance-box">
                    <div class="oe-guidance-title">
                        Site Telemetry Awaiting Report Artifacts
                    </div>
                    Clinic comparison metrics for Site A, Site B, and Site C will populate automatically once the site comparison report is generated.
                </div>
                """,
                unsafe_allow_html=True,
            )

        if drift_payload.get("site_drift_comparisons"):
            st.markdown("### Site-Level Drift Status")
            badges_html = '<div class="oe-code-list">'
            for item in drift_payload["site_drift_comparisons"]:
                site_name = pyhtml.escape(
                    humanize_label(item.get("site", "Site"), "Site")
                )
                drift_status = str(item.get("drift_status", "STABLE"))
                badges_html += (
                    f'<span class="oe-code-pill" style="gap:10px; padding:8px 14px;">'
                    f"<strong>{site_name}</strong> "
                    f"{status_pill_html(drift_status)}</span>"
                )
            badges_html += "</div>"
            st.markdown(badges_html, unsafe_allow_html=True)

        notes = mon.get("notes", [])
        if notes:
            with st.expander("Monitoring Artifact Notes", expanded=False):
                for note in notes:
                    st.caption(note)


def render_human_review_section(
    model_bundle: dict[str, Any],
    prep: dict[str, Any] | None,
    pred: dict[str, Any] | None,
    triage: dict[str, Any] | None,
) -> None:
    st.markdown(
        '<div class="oe-section-eyebrow">Clinician Sign-Off &amp; Override</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="oe-section-title">Clinical Review Dashboard</div>',
        unsafe_allow_html=True,
    )

    if not DB_PATH.exists():
        st.info("No assessment history database is available yet.")
        return

    try:
        with sqlite3.connect(str(DB_PATH)) as conn:
            all_df = pd.read_sql_query(
                """
                SELECT *
                FROM assessment_visits
                ORDER BY visit_id DESC
                """,
                conn,
            )
    except Exception as exc:
        record_app_error(
            "Clinical Review",
            "Failed to load assessment history",
            exc,
            show_ui=True,
        )
        return

    if all_df.empty:
        st.info(
            "No assessments are available. Upload an image through the sidebar to create the first assessment."
        )
        return

    all_df["review_status"] = (
        all_df["review_status"].fillna("PENDING").astype(str).str.strip().str.upper()
    )
    all_df["priority"] = (
        pd.to_numeric(all_df["priority"], errors="coerce").fillna(0).astype(int)
    )

    pending_df = all_df[all_df["review_status"] != "REVIEWED"].copy()
    reviewed_df = all_df[all_df["review_status"] == "REVIEWED"].copy()

    priority_df = (
        pending_df[pending_df["priority"] == 1]
        .copy()
        .sort_values(
            ["priority_timestamp", "visit_id"],
            ascending=[False, False],
            na_position="last",
        )
    )

    normal_df = (
        pending_df[pending_df["priority"] != 1]
        .copy()
        .sort_values("visit_id", ascending=False)
    )

    # Summary KPIs
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Assessments", f"{len(all_df):,}")
    m2.metric("Pending Reviews", f"{len(pending_df):,}")
    m3.metric("Priority Reviews", f"{len(priority_df):,}")
    m4.metric("Completed Reviews", f"{len(reviewed_df):,}")

    st.markdown("---")

    # Priority Queue
    st.markdown("### Priority Review Queue")
    if priority_df.empty:
        st.info("There are currently no priority assessments pending review.")
    else:
        priority_display = priority_df[
            [
                "visit_id",
                "image_name",
                "timestamp",
                "priority_timestamp",
                "triage_decision",
            ]
        ].copy()
        priority_display["triage_decision"] = priority_display["triage_decision"].apply(
            humanize_label
        )

        st.dataframe(
            priority_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "visit_id": st.column_config.NumberColumn(
                    "Visit ID", format="#%d", width="small"
                ),
                "image_name": st.column_config.TextColumn("Image File", width="medium"),
                "timestamp": st.column_config.TextColumn(
                    "Assessment Time", width="medium"
                ),
                "priority_timestamp": st.column_config.TextColumn(
                    "Priority Flagged Time", width="medium"
                ),
                "triage_decision": st.column_config.TextColumn(
                    "AI Recommendation", width="small"
                ),
            },
        )

    # Normal Review Queue
    st.markdown("### Normal Review Queue")
    if normal_df.empty:
        st.info("There are currently no standard pending assessments.")
    else:
        normal_display = normal_df[
            [
                "visit_id",
                "image_name",
                "timestamp",
                "quality_class",
                "confidence",
                "triage_decision",
            ]
        ].copy()
        normal_display["quality_class"] = normal_display["quality_class"].apply(
            humanize_label
        )
        normal_display["triage_decision"] = normal_display["triage_decision"].apply(
            humanize_label
        )
        normal_display["confidence"] = (
            pd.to_numeric(normal_display["confidence"], errors="coerce") * 100.0
        )

        st.dataframe(
            normal_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "visit_id": st.column_config.NumberColumn(
                    "Visit ID", format="#%d", width="small"
                ),
                "image_name": st.column_config.TextColumn("Image File", width="medium"),
                "timestamp": st.column_config.TextColumn(
                    "Assessment Time", width="medium"
                ),
                "quality_class": st.column_config.TextColumn(
                    "Image Quality", width="small"
                ),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                    width="small",
                ),
                "triage_decision": st.column_config.TextColumn(
                    "AI Recommendation", width="small"
                ),
            },
        )

    st.markdown("---")

    # Select Assessment for Clinical Review
    st.markdown("### Select Assessment for Clinical Review")
    if pending_df.empty:
        st.success("All available assessments have been reviewed.")
    else:
        ordered_ids = priority_df["visit_id"].tolist() + normal_df["visit_id"].tolist()
        visit_lookup = {int(row["visit_id"]): row for _, row in pending_df.iterrows()}

        selected_visit_id = st.selectbox(
            "Select Visit Record",
            options=ordered_ids,
            format_func=lambda visit_id: (
                f"Visit #{visit_id}  ·  "
                f"{'Priority' if visit_lookup[int(visit_id)]['priority'] == 1 else 'Standard'}  ·  "
                f"{visit_lookup[int(visit_id)]['image_name']}"
            ),
            key="clinical_visit_selector",
        )

        selected_row = visit_lookup[int(selected_visit_id)]

        st.markdown("---")
        st.markdown(f"### Reviewing Visit #{int(selected_visit_id)}")

        image_path_value = selected_row.get("image_path")
        image_col, details_col = st.columns([1.05, 1.15], gap="large")

        with image_col:
            with st.container(border=True):
                st.markdown("**Original Retinal Fundus Scan**")
                if (
                    image_path_value
                    and isinstance(image_path_value, str)
                    and Path(image_path_value).is_file()
                ):
                    st.image(
                        image_path_value,
                        caption=f"Visit #{int(selected_visit_id)} · {selected_row.get('image_name', '')}",
                        use_container_width=True,
                    )
                else:
                    st.warning(
                        "Original image is unavailable for this assessment record."
                    )

        with details_col:
            with st.container(border=True):
                st.markdown("**Structured Clinical Assessment Summary**")

                conf_raw = selected_row.get("confidence")
                conf_formatted = (
                    f"{float(conf_raw):.1%}"
                    if conf_raw is not None and pd.notna(conf_raw)
                    else "Not Available"
                )

                ai_rec_raw = str(selected_row.get("triage_decision", "PENDING"))
                qual_raw = str(selected_row.get("quality_class", "PENDING"))

                st.markdown(
                    f"""
                    <div class="oe-clinical-grid">
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">Visit Identifier</div>
                            <div class="oe-clinical-item-value">#{int(selected_visit_id)}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">Assessment Timestamp</div>
                            <div class="oe-clinical-item-value">{pyhtml.escape(str(selected_row.get('timestamp', 'Not Available')))}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">Image File Name</div>
                            <div class="oe-clinical-item-value">{pyhtml.escape(str(selected_row.get('image_name', 'Not Available')))}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">Inference Model</div>
                            <div class="oe-clinical-item-value">{pyhtml.escape(humanize_label(selected_row.get('model_name')))}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">Predicted Classification</div>
                            <div class="oe-clinical-item-value">{pyhtml.escape(str(selected_row.get('predicted_class', 'Not Available')))}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">AI Confidence Score</div>
                            <div class="oe-clinical-item-value">{pyhtml.escape(conf_formatted)}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">Image Gradability</div>
                            <div style="margin-top:2px;">{status_pill_html(qual_raw)}</div>
                        </div>
                        <div class="oe-clinical-item">
                            <div class="oe-clinical-item-label">AI Triage Recommendation</div>
                            <div style="margin-top:2px;">{status_pill_html(ai_rec_raw)}</div>
                        </div>
                        <div class="oe-clinical-item" style="grid-column: span 2;">
                            <div class="oe-clinical-item-label">Primary Routing Rationale</div>
                            <div class="oe-clinical-item-value">{pyhtml.escape(humanize_label(selected_row.get('primary_reason')))}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if int(selected_row.get("priority", 0)) == 1:
                    st.warning(
                        f"Priority Assessment — Flagged at {selected_row.get('priority_timestamp', 'Not Available')}"
                    )

        # Clinician Decision Form
        st.markdown("### Clinician Sign-Off & Decision")
        with st.container(border=True):
            ai_decision = str(selected_row.get("triage_decision", "HUMAN_REVIEW"))
            default_idx = (
                DECISION_OPTIONS.index(ai_decision)
                if ai_decision in DECISION_OPTIONS
                else 1
            )

            r_col1, r_col2 = st.columns([1.0, 1.3], gap="large")
            with r_col1:
                grader_id = st.text_input(
                    "Reviewer / Grader ID",
                    value="Grader 01",
                    key=f"reviewer_id_{selected_visit_id}",
                )
                final_decision = st.selectbox(
                    "Final Clinical Decision",
                    options=DECISION_OPTIONS,
                    index=default_idx,
                    format_func=humanize_label,
                    key=f"reviewer_decision_{selected_visit_id}",
                )

            with r_col2:
                review_notes = st.text_area(
                    "Clinical & Quality Observations",
                    placeholder="Document image gradability, retinal findings, or override rationale...",
                    height=115,
                    key=f"reviewer_notes_{selected_visit_id}",
                )

            override_flag = final_decision != ai_decision
            if override_flag:
                st.warning(
                    f"Manual Override Active: AI recommended {humanize_label(ai_decision)}; "
                    f"clinician selected {humanize_label(final_decision)}."
                )
            else:
                st.success(
                    f"Clinician Confirms AI Recommendation: {humanize_label(final_decision)}."
                )

            if st.button(
                "Submit Clinical Review",
                type="primary",
                use_container_width=True,
                key=f"save_review_{selected_visit_id}",
            ):
                if not grader_id.strip():
                    st.error("Please enter a Reviewer / Grader ID before submitting.")
                else:
                    try:
                        review_timestamp = datetime.now().isoformat(timespec="seconds")
                        with sqlite3.connect(str(DB_PATH)) as conn:
                            cursor = conn.execute(
                                """
                                UPDATE assessment_visits
                                SET
                                    review_status = 'REVIEWED',
                                    reviewer_decision = ?,
                                    reviewer_id = ?,
                                    review_notes = ?,
                                    review_timestamp = ?,
                                    override_applied = ?
                                WHERE visit_id = ?
                                  AND review_status != 'REVIEWED'
                                """,
                                (
                                    final_decision,
                                    grader_id.strip(),
                                    review_notes.strip(),
                                    review_timestamp,
                                    int(override_flag),
                                    int(selected_visit_id),
                                ),
                            )
                            conn.commit()
                            if cursor.rowcount == 0:
                                st.warning("This assessment has already been reviewed.")
                            else:
                                st.success(
                                    f"Visit #{selected_visit_id} review recorded successfully."
                                )
                                st.rerun()
                    except Exception as exc:
                        record_app_error(
                            "Clinical Review Save",
                            f"Failed to save review for Visit #{selected_visit_id}",
                            exc,
                            show_ui=True,
                        )

    # Completed Review History
    st.markdown("---")
    st.markdown("### Completed Review History")
    if reviewed_df.empty:
        st.info("No clinical reviews have been completed yet.")
    else:
        history_columns = [
            "visit_id",
            "image_name",
            "triage_decision",
            "reviewer_decision",
            "reviewer_id",
            "review_timestamp",
            "override_applied",
        ]
        history_display = reviewed_df[history_columns].copy()
        history_display["triage_decision"] = history_display["triage_decision"].apply(
            humanize_label
        )
        history_display["reviewer_decision"] = history_display[
            "reviewer_decision"
        ].apply(humanize_label)
        history_display["override_applied"] = history_display["override_applied"].apply(
            lambda v: "Yes" if int(v or 0) == 1 else "No"
        )

        st.dataframe(
            history_display,
            use_container_width=True,
            hide_index=True,
            column_config={
                "visit_id": st.column_config.NumberColumn(
                    "Visit ID", format="#%d", width="small"
                ),
                "image_name": st.column_config.TextColumn("Image File", width="medium"),
                "triage_decision": st.column_config.TextColumn(
                    "AI Decision", width="small"
                ),
                "reviewer_decision": st.column_config.TextColumn(
                    "Clinician Decision", width="small"
                ),
                "reviewer_id": st.column_config.TextColumn("Reviewer", width="small"),
                "review_timestamp": st.column_config.TextColumn(
                    "Review Timestamp", width="medium"
                ),
                "override_applied": st.column_config.TextColumn(
                    "Override Applied", width="small"
                ),
            },
        )

        if st.button("Export Reviewed History CSV", use_container_width=True):
            try:
                export_records = reviewed_df.to_dict(orient="records")
                csv_path = save_review_log_csv(export_records)
                st.success(f"Reviewed history exported to {csv_path}.")
            except Exception as exc:
                record_app_error(
                    "Review Export",
                    "Failed to export reviewed history",
                    exc,
                    show_ui=True,
                )


def render_configuration_section(model_bundle: dict[str, Any]) -> None:
    st.markdown(
        '<div class="oe-section-eyebrow">Triage Policy &amp; Confidence Cutoffs</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="oe-section-title">Model &amp; Triage Configuration</div>',
        unsafe_allow_html=True,
    )

    thresholds = model_bundle.get("thresholds") or {}
    model_name = humanize_label(model_bundle.get("model_name"), "Default Triage Model")

    accept_threshold = thresholds.get("accept_threshold")
    review_threshold = thresholds.get("review_threshold")
    reject_threshold = thresholds.get("reject_threshold")
    reject_class = thresholds.get("reject_class")

    routing_rules = thresholds.get("routing_rules", {})
    validation_preview = thresholds.get("validation_preview", {})
    validation_csv = thresholds.get("source_validation_csv")

    def format_value(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.2f}"
        return str(value)

    # Active Model Card
    st.markdown("### Active Inference Model")
    with st.container(border=True):
        model_col1, model_col2 = st.columns([2, 1])
        with model_col1:
            st.caption("Selected Model")
            st.markdown(f"### {pyhtml.escape(model_name)}")
            st.caption(
                "Primary model responsible for generating diagnostic predictions and automated triage routing."
            )
        with model_col2:
            st.caption("Configuration Status")
            st.success("Policy Loaded & Active")

    # Decision Threshold Cards
    st.markdown("### Decision Thresholds")
    threshold_items = [
        (
            "Auto-Accept Threshold",
            "Minimum configured confidence for automated acceptance.",
            accept_threshold,
        ),
        (
            "Human-Review Threshold",
            "Configured lower confidence boundary for clinician review.",
            review_threshold,
        ),
        (
            "Reject Threshold",
            "Confidence threshold associated with ungradable reject handling.",
            reject_threshold,
        ),
    ]

    threshold_cols = st.columns(3)
    for col, (label, description, value) in zip(threshold_cols, threshold_items):
        with col:
            with st.container(border=True):
                st.metric(
                    label=label,
                    value=format_value(value) if value is not None else "Not Available",
                )
                st.caption(description)

    # Additional Parameters
    st.markdown("### Additional Parameters")
    with st.container(border=True):
        param_col1, param_col2 = st.columns(2)
        with param_col1:
            st.caption("Reject Class Index")
            st.markdown(
                f"### {format_value(reject_class) if reject_class is not None else 'Not Available'}"
            )
            st.caption("Target class index mapped to ungradable / reject handling.")
        with param_col2:
            st.caption("Validation Data Source")
            st.code(str(validation_csv or "Not configured"), language="text")
            st.caption("Source dataset used to calibrate policy cutoffs.")

    # Automated Routing Rules
    st.markdown("### Automated Routing Rules")
    if isinstance(routing_rules, dict) and routing_rules:
        routing_descriptions = {
            "ACCEPT": "Automated acceptance condition",
            "HUMAN_REVIEW": "Requires clinician assessment",
            "REJECT": "Reject / ungradable handling condition",
        }
        for decision, rule in routing_rules.items():
            description = routing_descriptions.get(
                str(decision).upper(), "Configured routing condition"
            )
            with st.container(border=True):
                rule_col1, rule_col2 = st.columns([1, 2.5])
                with rule_col1:
                    st.markdown(
                        f"**{humanize_label(decision)}**",
                    )
                    st.caption(description)
                with rule_col2:
                    st.code(str(rule), language="python")
    else:
        st.info(
            "No explicit routing expressions are defined in the model configuration."
        )

    # Validation Preview
    st.markdown("### Validation Preview")
    if isinstance(validation_preview, dict) and validation_preview:
        samples = validation_preview.get("samples")
        action_counts = validation_preview.get("action_counts", {})
        accuracy_by_action = validation_preview.get("accuracy_by_action", {})

        with st.container(border=True):
            st.metric(
                "Total Validation Samples",
                (
                    f"{samples:,}"
                    if isinstance(samples, int)
                    else (samples or "Not Available")
                ),
            )

            st.markdown("**Decision Distribution**")
            count_cols = st.columns(3)
            for col, decision in zip(count_cols, ["ACCEPT", "HUMAN_REVIEW", "REJECT"]):
                with col:
                    st.metric(
                        humanize_label(decision),
                        f"{action_counts.get(decision, 0):,}",
                    )

            st.markdown("**Accuracy by Decision**")
            accuracy_rows = []
            for decision in ["ACCEPT", "HUMAN_REVIEW", "REJECT"]:
                accuracy = accuracy_by_action.get(decision)
                accuracy_rows.append(
                    {
                        "Triage Decision": humanize_label(decision),
                        "Sample Count": action_counts.get(decision, 0),
                        "Observed Accuracy": (
                            f"{accuracy:.2%}"
                            if isinstance(accuracy, (int, float))
                            else "Not Available"
                        ),
                    }
                )

            st.dataframe(
                pd.DataFrame(accuracy_rows),
                use_container_width=True,
                hide_index=True,
            )

        threshold_sweep = validation_preview.get("threshold_sweep", [])
        st.markdown("### Threshold Comparison")
        if threshold_sweep:
            sweep_rows = []
            for item in threshold_sweep:
                sweep_rows.append(
                    {
                        "Accept Threshold": item.get("accept_thresh"),
                        "Review Threshold": item.get("review_thresh"),
                        "Reject Threshold": item.get("reject_thresh"),
                        "Accepted (%)": item.get("accept_pct"),
                        "Human Review (%)": item.get("review_pct"),
                        "Rejected (%)": item.get("reject_pct"),
                        "Accepted Accuracy": (
                            f"{item['accepted_accuracy']:.2%}"
                            if isinstance(item.get("accepted_accuracy"), (int, float))
                            else "Not Available"
                        ),
                    }
                )

            with st.container(border=True):
                st.caption(
                    "Comparison of triage distributions and acceptance accuracy across candidate thresholds."
                )
                st.dataframe(
                    pd.DataFrame(sweep_rows),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("No threshold comparison sweep data is available.")
    else:
        st.info("Validation preview metrics are not available.")

    # Internal Model Details
    technical_details = []
    checkpoint = model_bundle.get("checkpoint_path")
    if checkpoint:
        technical_details.append(("Model Checkpoint Path", str(checkpoint)))
    for warning in model_bundle.get("load_warnings", []):
        technical_details.append(("Model Loading Notice", str(warning)))

    if technical_details:
        with st.expander("Internal Model Loading & Validation Details", expanded=False):
            for label, detail in technical_details:
                st.markdown(f"**{label}**")
                st.code(detail, language="text")


def render_main(model_bundle: dict[str, Any]) -> None:
    st.html(build_theme_css())
    render_top_banner(model_bundle)

    prep = None
    pred = None
    triage = None
    heatmap_info = None

    raw_bytes = st.session_state["uploaded_image_bytes"]
    is_ready = bool(
        raw_bytes
        and st.session_state["format_valid"]
        and st.session_state["size_valid"]
    )

    if is_ready and raw_bytes is not None:
        try:
            prep = preprocess_image(raw_bytes)
            pred = run_prediction_pipeline(model_bundle, prep)
            triage = run_triage_engine(model_bundle, prep, pred)
            heatmap_info = compute_heatmap_and_defects(prep)

            st.session_state["preprocessed_data"] = prep
            st.session_state["prediction_result"] = pred
            st.session_state["triage_result"] = triage
            st.session_state["defect_analysis"] = heatmap_info

            image_hash = hashlib.sha256(raw_bytes).hexdigest()

            if image_hash != st.session_state.get("last_monitoring_image_hash"):
                if assessment_image_exists(image_hash):
                    if st.session_state.get("last_duplicate_notice_hash") != image_hash:
                        st.warning(
                            "Duplicate image detected. This scan has already been assessed and recorded in the clinical database."
                        )
                        st.session_state["last_duplicate_notice_hash"] = image_hash
                    st.session_state["last_monitoring_image_hash"] = image_hash
                else:
                    monitoring_record = {
                        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "image_name": st.session_state.get("uploaded_image_name")
                        or "Uploaded Image",
                        "predicted_class": pred["pred_label"],
                        "confidence": round(float(pred["max_confidence"]), 4),
                        "class_probabilities": pred["class_probabilities"],
                        "quality_class": prep["quality_class"],
                        "quality_flags": ", ".join(prep["quality_flags"]) or "None",
                        "mean_luma": prep["mean_luma"],
                        "contrast": prep["std_luma"],
                        "sharpness": prep["sharpness"],
                        "triage_decision": triage["triage_decision"],
                        "primary_reason": triage["primary_reason_code"],
                        "mean_anomaly_score": heatmap_info["mean_anomaly_score"],
                        "peak_anomaly_score": heatmap_info["peak_anomaly_score"],
                    }

                    try:
                        save_assessment_record(
                            monitoring_record,
                            image_hash,
                            str(
                                st.session_state.get(
                                    "selected_model", "default_triage_model"
                                )
                            ),
                            raw_bytes,
                        )
                        st.session_state["monitoring_history"].append(monitoring_record)
                        st.session_state["last_monitoring_image_hash"] = image_hash
                    except Exception as exc:
                        record_app_error(
                            "Assessment History",
                            "Failed to save assessment record",
                            exc,
                            show_ui=True,
                        )
        except Exception:
            prep = None
            pred = None
            triage = None
            heatmap_info = None

    # Primary Clinical KPI Row (Single Source of Truth)
    quality_kpi = humanize_label(prep["quality_class"]) if prep else "Pending Scan"
    confidence_kpi = f"{pred['max_confidence']:.1%}" if pred else "—"
    triage_kpi = humanize_label(triage["triage_decision"]) if triage else "Pending Scan"
    anomaly_kpi = f"{heatmap_info['mean_anomaly_score']:.3f}" if heatmap_info else "—"

    kpi_cards = [
        ("Image Quality", quality_kpi, "Automated gradability assessment"),
        ("Confidence Score", confidence_kpi, "Top model prediction probability"),
        ("Triage Decision", triage_kpi, "Recommended clinical routing"),
        ("Mean Anomaly Score", anomaly_kpi, "Spatial exposure and gradient index"),
    ]

    kpi_html = '<div class="oe-kpi-grid">'
    for label, value, hint in kpi_cards:
        kpi_html += f"""
        <div class="oe-kpi-card">
            <div class="oe-kpi-label">{pyhtml.escape(label)}</div>
            <div class="oe-kpi-value">{pyhtml.escape(value)}</div>
            <div class="oe-kpi-hint">{pyhtml.escape(hint)}</div>
        </div>
        """
    kpi_html += "</div>"
    st.html(kpi_html)

    # Side-by-Side Imaging & Triage Breakdown
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown(
            '<div class="oe-section-eyebrow">Imaging &amp; Spatial Map</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="oe-section-title">Image Preview &amp; Defect Heatmap</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            if (
                is_ready
                and raw_bytes is not None
                and prep is not None
                and heatmap_info is not None
            ):
                view_mode = st.radio(
                    "Display Mode",
                    options=["Original Image", "Defect Heatmap Overlay"],
                    horizontal=True,
                )
                if view_mode == "Defect Heatmap Overlay":
                    st.image(
                        heatmap_info["overlay_image"],
                        caption=f"Heatmap Overlay · Peak Anomaly Score: {heatmap_info['peak_anomaly_score']:.3f}",
                        use_container_width=True,
                    )
                else:
                    st.image(
                        raw_bytes,
                        caption=f"{st.session_state['uploaded_image_name']} · {prep['original_size'][0]} × {prep['original_size'][1]} px",
                        use_container_width=True,
                    )
                st.caption(
                    f"Brightness: {prep['mean_luma']:.1f}  ·  Contrast: {prep['std_luma']:.1f}  ·  "
                    f"Sharpness: {prep['sharpness']:.1f}  ·  Mean Anomaly: {heatmap_info['mean_anomaly_score']:.3f}"
                )
            elif st.session_state["uploaded_image_name"]:
                st.markdown(
                    """
                    <div class="oe-guidance-box" style="border-left-color:#b02a37;">
                      <div class="oe-guidance-title">Upload Blocked by Validation</div>
                      The uploaded file did not pass format or size validation. Review the sidebar status messages and upload a valid PNG, JPG, or JPEG fundus scan.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="oe-guidance-box">
                      <div class="oe-guidance-title">No Fundus Image Loaded</div>
                      Use <strong>Fundus Scan Upload</strong> in the sidebar to load a PNG, JPG, or JPEG retinal image. Once validated, the scan preview, spatial anomaly heatmap, and triage rationale will appear here.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with right_col:
        st.markdown(
            '<div class="oe-section-eyebrow">Automated Triage Output</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="oe-section-title">Diagnostic Classification &amp; Rationale</div>',
            unsafe_allow_html=True,
        )
        with st.container(border=True):
            if pred and triage and heatmap_info and prep:
                st.markdown(
                    f"""
                    <div class="oe-detail-row">
                      <span class="oe-detail-label">Predicted Classification</span>
                      <strong>{pyhtml.escape(str(pred['pred_label']))}</strong>
                    </div>
                    <div class="oe-detail-row">
                      <span class="oe-detail-label">Image Gradability Status</span>
                      {status_pill_html(prep['quality_class'])}
                    </div>
                    <div class="oe-detail-row">
                      <span class="oe-detail-label">Automated Routing Decision</span>
                      {status_pill_html(triage['triage_decision'])}
                    </div>
                    <div class="oe-detail-row">
                      <span class="oe-detail-label">Primary Triage Rationale</span>
                      <span class="oe-code-pill">{pyhtml.escape(humanize_label(triage['primary_reason_code']))}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                st.markdown("**Contributing Reason &amp; Quality Indicators**")
                reason_html = '<div class="oe-code-list">'
                for code in triage["reason_codes"]:
                    reason_html += f'<span class="oe-code-pill">{pyhtml.escape(humanize_label(code))}</span>'
                reason_html += "</div>"
                st.markdown(reason_html, unsafe_allow_html=True)

                if heatmap_info["region_defects"]:
                    st.markdown("**Regional Quadrant Indicators**")
                    for item in heatmap_info["region_defects"]:
                        st.markdown(
                            f"""
                            <div class="oe-detail-row">
                              <strong>{pyhtml.escape(str(item['region']))}</strong>
                              <span class="oe-code-pill">Anomaly {item['anomaly_score']:.3f}</span>
                              <span class="oe-code-pill">Luma {item['mean_luma']:.1f}</span>
                              <span style="color:#486581">{pyhtml.escape(', '.join(item['indicators']))}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.success("No localized quadrant defects detected.")

                # Class Probability Distribution Cards
                probabilities = pred["class_probabilities"]
                probability_classes = [
                    ("class_0", "Non-Referable", "#127a52"),
                    ("class_1", "Referable / Review", "#d98a16"),
                    ("class_2", "Reject / Ungradable", "#c93b49"),
                ]

                probability_cards = []
                for key, label, color in probability_classes:
                    probability = float(probabilities.get(key, 0.0))
                    percentage = max(0.0, min(probability * 100, 100.0))
                    probability_cards.append(f"""
                        <div style="
                            background: #f8fbfc;
                            border: 1px solid #dce6e9;
                            border-radius: 12px;
                            padding: 16px;
                            min-width: 0;
                        ">
                            <div style="
                                font-size: 0.92rem;
                                font-weight: 700;
                                color: #334e5c;
                                margin-bottom: 8px;
                            ">
                                {label}
                            </div>
                            <div style="
                                font-size: 1.65rem;
                                font-weight: 800;
                                color: #102a38;
                                margin-bottom: 12px;
                            ">
                                {percentage:.1f}%
                            </div>
                            <div style="
                                height: 8px;
                                background: #e2ecef;
                                border-radius: 10px;
                                overflow: hidden;
                            ">
                                <div style="
                                    width: {percentage:.2f}%;
                                    height: 100%;
                                    background: {color};
                                    border-radius: 10px;
                                "></div>
                            </div>
                        </div>
                    """)

                probability_html = f"""
                <div style="margin-top: 18px; margin-bottom: 6px;">
                    <div style="
                        font-size: 1.08rem;
                        font-weight: 700;
                        color: #102a38;
                        margin-bottom: 4px;
                    ">
                        Class Probability Distribution
                    </div>
                    <div style="
                        font-size: 0.88rem;
                        color: #5b727e;
                        margin-bottom: 14px;
                    ">
                        Model confidence distribution across diagnostic categories
                    </div>
                    <div style="
                        display: grid;
                        grid-template-columns: repeat(3, minmax(0, 1fr));
                        gap: 12px;
                    ">
                        {''.join(probability_cards)}
                    </div>
                </div>
                """
                st.html(probability_html)
            else:
                st.markdown(
                    """
                    <div class="oe-guidance-box">
                      <div class="oe-guidance-title">Awaiting Validated Scan</div>
                      Diagnostic class probabilities, quality flags, and automated routing rationale will display here once an image is uploaded.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    overview_tab, monitoring_tab, review_tab, configuration_tab = st.tabs(
        [
            "01 · Overview",
            "02 · Site Monitoring",
            "03 · Clinician Review",
            "04 · Configuration",
        ]
    )

    with overview_tab:
        st.html("""
        <div style="
            background: #ffffff;
            border: 1px solid #dce6e9;
            border-radius: 12px;
            padding: 22px 24px;
            margin-top: 10px;
            box-shadow: 0 4px 14px rgba(16, 42, 56, 0.04);
        ">
            <div style="
                font-size: 1.15rem;
                font-weight: 700;
                color: #102a38;
                margin-bottom: 8px;
            ">
                Clinical Workflow Guide
            </div>
            <div style="
                font-size: 0.96rem;
                line-height: 1.65;
                color: #334e5c;
            ">
                1. <strong>Upload &amp; Inspect:</strong> Upload a retinal scan in the left sidebar to inspect image gradability, spatial anomaly heatmaps, and class probabilities.<br>
                2. <strong>Site Monitoring:</strong> Review historical assessment logs and multi-site population drift metrics.<br>
                3. <strong>Clinician Review:</strong> Audit pending scans, inspect high-resolution fundus images, and record clinician sign-offs or overrides.<br>
                4. <strong>Configuration:</strong> Verify active confidence thresholds and automated routing rules.
            </div>
        </div>
        """)

    with monitoring_tab:
        render_monitoring_section()
    with review_tab:
        render_human_review_section(model_bundle, prep, pred, triage)
    with configuration_tab:
        render_configuration_section(model_bundle)


def main() -> None:
    st.set_page_config(
        page_title="Opt Edge · Fundus Triage & Quality Dashboard",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    try:
        model_bundle = render_sidebar()
        render_main(model_bundle)
    except Exception as exc:
        record_app_error(
            "Application Runtime", "Unhandled dashboard error", exc, show_ui=True
        )


if __name__ == "__main__":
    main()
