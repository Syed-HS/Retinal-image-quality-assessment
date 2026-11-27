import json
from pathlib import Path
import numpy as np
import pandas as pd

REASON_CODE_CATALOG = {
    "Q_BLUR": {
        "category": "image_quality",
        "severity": "high",
        "default_action": "REJECT",
        "description": "Image sharpness (Laplacian variance) is below acceptable threshold.",
    },
    "Q_LOW_LIGHT": {
        "category": "image_quality",
        "severity": "high",
        "default_action": "REJECT",
        "description": "Fundus luminance is too dark for reliable grading.",
    },
    "Q_OVEREXPOSED": {
        "category": "image_quality",
        "severity": "high",
        "default_action": "REJECT",
        "description": "Highlight glare or clipped bright pixels exceed threshold.",
    },
    "Q_POOR_FRAMING": {
        "category": "image_quality",
        "severity": "medium",
        "default_action": "HUMAN_REVIEW",
        "description": "Retinal foreground is off-center, clipped at borders, or poorly sized.",
    },
    "M_REJECT_CLASS": {
        "category": "model_prediction",
        "severity": "high",
        "default_action": "REJECT",
        "description": "Model predicted Reject / Class 2 at or above rejection confidence threshold.",
    },
    "M_HIGH_UNCERTAINTY": {
        "category": "model_uncertainty",
        "severity": "medium",
        "default_action": "HUMAN_REVIEW",
        "description": "Predictive entropy is high or top-2 class probability margin is narrow.",
    },
    "M_LOW_CONFIDENCE": {
        "category": "model_uncertainty",
        "severity": "medium",
        "default_action": "HUMAN_REVIEW",
        "description": "Max class confidence falls below acceptance threshold.",
    },
    "OK_ACCEPTED": {
        "category": "clean_pass",
        "severity": "none",
        "default_action": "ACCEPT",
        "description": "Image passes quality checks and model confidence meets acceptance threshold.",
    },
}


def map_row_reason_codes(
    row: pd.Series,
    accept_threshold: float = 0.75,
    review_threshold: float = 0.50,
    reject_threshold: float = 0.50,
    reject_class: int = 2,
) -> tuple[str, str, str]:
    codes: list[str] = []

    if bool(row.get("blur_flag", False)):
        codes.append("Q_BLUR")
    if bool(row.get("low_light_flag", False)):
        codes.append("Q_LOW_LIGHT")
    if bool(row.get("overexposure_flag", False)):
        codes.append("Q_OVEREXPOSED")
    if bool(row.get("framing_flag", False)):
        codes.append("Q_POOR_FRAMING")

    y_pred = int(row.get("y_pred_3c", -1))
    max_conf = float(row.get("max_confidence", 0.0))

    if y_pred == reject_class and max_conf >= reject_threshold:
        codes.append("M_REJECT_CLASS")
    if bool(row.get("uncertain_flag", False)):
        codes.append("M_HIGH_UNCERTAINTY")
    if max_conf < accept_threshold:
        codes.append("M_LOW_CONFIDENCE")

    if not codes:
        return "OK_ACCEPTED", "OK_ACCEPTED", "ACCEPT"

    primary_code = codes[0]
    joined_codes = "|".join(codes)

    hard_reject_codes = {"Q_BLUR", "Q_LOW_LIGHT", "Q_OVEREXPOSED", "M_REJECT_CLASS"}
    if any(c in hard_reject_codes for c in codes) or max_conf < review_threshold:
        suggested_action = "REJECT"
    else:
        suggested_action = "HUMAN_REVIEW"

    return primary_code, joined_codes, suggested_action


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    thresh_p = reports_dir / "triage_thresholds.json"
    t_cfg = json.loads(thresh_p.read_text(encoding="utf-8")) if thresh_p.exists() else {}
    accept_t = float(t_cfg.get("accept_threshold", 0.75))
    review_t = float(t_cfg.get("review_threshold", 0.50))
    reject_t = float(t_cfg.get("reject_threshold", 0.50))
    reject_class = int(t_cfg.get("reject_class", 2))

    src_candidates = [
        reports_dir / "decision_engine_test_framing.csv",
        reports_dir / "decision_engine_test_overexposure.csv",
        reports_dir / "decision_engine_test_low_light.csv",
        reports_dir / "decision_engine_test_blur.csv",
        reports_dir / "decision_engine_test_uncertainty.csv",
        reports_dir / "decision_engine_test_calibrated_probs.csv",
        reports_dir / "decision_engine_test_probs.csv",
    ]
    src_p = next((p for p in src_candidates if p.exists()), None)
    if src_p is None:
        print("Missing test CSV in reports/. Run earlier decision-engine steps first.")
        return

    df = pd.read_csv(src_p).copy()
    mapped = [
        map_row_reason_codes(r, accept_t, review_t, reject_t, reject_class)
        for _, r in df.iterrows()
    ]
    df["primary_reason_code"] = [m[0] for m in mapped]
    df["reason_codes"] = [m[1] for m in mapped]
    df["reason_suggested_action"] = [m[2] for m in mapped]

    out_csv = reports_dir / "decision_engine_test_reason_codes.csv"
    df.to_csv(out_csv, index=False)

    primary_counts = df["primary_reason_code"].value_counts().to_dict()
    action_counts = df["reason_suggested_action"].value_counts().to_dict()

    summary = {
        "source_csv": str(src_p),
        "output_csv": str(out_csv),
        "total_samples": int(len(df)),
        "primary_reason_counts": {k: int(v) for k, v in primary_counts.items()},
        "suggested_action_counts": {k: int(v) for k, v in action_counts.items()},
        "reason_code_catalog": REASON_CODE_CATALOG,
    }

    out_json = reports_dir / "reason_code_mapping.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Reason-Code Mapping Summary (TEST) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "reason_code_catalog"}, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "max_confidence", "primary_reason_code", "reason_codes", "reason_suggested_action"] if c in df.columns]
    print("\n=== Sample Mapped Rows ===")
    print(df[show_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
