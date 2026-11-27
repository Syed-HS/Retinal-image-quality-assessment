import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.decision_engine.define_triage_thresholds import classify_triage_row


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    thresh_p = reports_dir / "triage_thresholds.json"
    t_cfg = json.loads(thresh_p.read_text(encoding="utf-8")) if thresh_p.exists() else {}
    accept_t = float(t_cfg.get("accept_threshold", 0.75))
    review_t = float(t_cfg.get("review_threshold", 0.50))
    reject_t = float(t_cfg.get("reject_threshold", 0.50))
    reject_class = int(t_cfg.get("reject_class", 2))

    test_cal = reports_dir / "decision_engine_test_calibrated_probs.csv"
    test_raw = reports_dir / "decision_engine_test_probs.csv"
    src_p = test_cal if test_cal.exists() else test_raw

    if not src_p.exists():
        print("Missing test probability CSV in reports/. Run generate_probabilities.py or temperature_scaling.py first.")
        return

    df = pd.read_csv(src_p).copy()
    y_true = df["y_true_3c"].astype(int).to_numpy()
    y_pred = df["y_pred_3c"].astype(int).to_numpy()
    confs = df["max_confidence"].astype(float).to_numpy()

    if "is_unusable" in df.columns:
        unusable_true = df["is_unusable"].astype(int).to_numpy() == 1
        ground_truth_source = "is_unusable"
    elif "is_reject" in df.columns:
        unusable_true = df["is_reject"].astype(int).to_numpy() == 1
        ground_truth_source = "is_reject"
    else:
        unusable_true = y_true == reject_class
        ground_truth_source = f"y_true_3c == {reject_class}"

    triage_actions = np.array([
        classify_triage_row(int(yp), float(cf), accept_t, review_t, reject_t, reject_class)
        for yp, cf in zip(y_pred, confs)
    ])

    total_unusable = int(np.sum(unusable_true))
    caught_by_class_pred = int(np.sum(unusable_true & (y_pred == reject_class)))
    caught_by_reject_action = int(np.sum(unusable_true & (triage_actions == "REJECT")))
    caught_by_reject_or_review = int(np.sum(unusable_true & np.isin(triage_actions, ["REJECT", "HUMAN_REVIEW"])))

    recall_class_pred = round(caught_by_class_pred / max(1, total_unusable), 4) if total_unusable > 0 else None
    recall_reject_action = round(caught_by_reject_action / max(1, total_unusable), 4) if total_unusable > 0 else None
    recall_reject_or_review = round(caught_by_reject_or_review / max(1, total_unusable), 4) if total_unusable > 0 else None

    # Also compute precision on predicted unusable/reject for context
    pred_unusable_mask = y_pred == reject_class
    precision_class_pred = (
        round(float(np.sum(unusable_true & pred_unusable_mask) / max(1, np.sum(pred_unusable_mask))), 4)
        if int(np.sum(pred_unusable_mask)) > 0
        else 0.0
    )

    unusable_df = df[unusable_true].copy()
    unusable_df["triage_action"] = triage_actions[unusable_true]
    missed_df = unusable_df[unusable_df["triage_action"] == "ACCEPT"]

    missed_csv = reports_dir / "unusable_missed_as_accept.csv"
    missed_df.to_csv(missed_csv, index=False)

    summary = {
        "source_csv": str(src_p),
        "ground_truth_definition": ground_truth_source,
        "total_test_samples": int(len(df)),
        "total_unusable_samples": total_unusable,
        "caught_by_reject_class_pred": caught_by_class_pred,
        "unusable_recall_class_pred": recall_class_pred,
        "unusable_precision_class_pred": precision_class_pred,
        "caught_by_triage_reject": caught_by_reject_action,
        "unusable_recall_triage_reject": recall_reject_action,
        "caught_by_triage_reject_or_review": caught_by_reject_or_review,
        "unusable_recall_triage_reject_or_review": recall_reject_or_review,
        "missed_as_accept_count": int(len(missed_df)),
        "missed_cases_csv": str(missed_csv),
    }

    out_json = reports_dir / "unusable_image_recall_report.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Unusable-Image Recall Summary (TEST) ===")
    print(json.dumps(summary, indent=2))
    if len(missed_df) > 0:
        show_cols = [c for c in ["image", "patient_id", "y_true_3c", "y_pred_3c", "prob_c0", "prob_c1", "prob_c2", "max_confidence"] if c in missed_df.columns]
        print("\n=== Unusable Scans Routed to ACCEPT (Highest Risk) ===")
        print(missed_df[show_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
