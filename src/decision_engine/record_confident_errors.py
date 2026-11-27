import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Record high-confidence incorrect predictions for audit and threshold tuning.")
    parser.add_argument("--min-confidence", type=float, default=0.70, help="Confidence floor for confident misclassifications.")
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    src_candidates = [
        reports_dir / "decision_engine_test_triaged.csv",
        reports_dir / "decision_engine_test_reason_codes.csv",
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
    y_true = df["y_true_3c"].astype(int)
    y_pred = df["y_pred_3c"].astype(int)
    confs = df["max_confidence"].astype(float)

    all_errors = df[y_true != y_pred].copy()
    conf_errors = df[(y_true != y_pred) & (confs >= args.min_confidence)].copy()
    conf_errors = conf_errors.sort_values(by="max_confidence", ascending=False).reset_index(drop=True)

    out_csv = reports_dir / "confident_incorrect_predictions.csv"
    conf_errors.to_csv(out_csv, index=False)

    pair_counts = {}
    if len(conf_errors) > 0:
        pairs = conf_errors["y_true_3c"].astype(str) + "_to_" + conf_errors["y_pred_3c"].astype(str)
        pair_counts = {str(k): int(v) for k, v in pairs.value_counts().to_dict().items()}

    action_col = "final_triage_decision" if "final_triage_decision" in conf_errors.columns else (
        "reason_suggested_action" if "reason_suggested_action" in conf_errors.columns else None
    )
    leaked_accept = int((conf_errors[action_col] == "ACCEPT").sum()) if action_col and len(conf_errors) > 0 else 0

    summary = {
        "source_csv": str(src_p),
        "output_csv": str(out_csv),
        "min_confidence_cutoff": args.min_confidence,
        "total_test_samples": int(len(df)),
        "total_misclassifications": int(len(all_errors)),
        "confident_incorrect_count": int(len(conf_errors)),
        "confident_incorrect_share_of_errors": round(float(len(conf_errors) / max(1, len(all_errors))), 4) if len(all_errors) > 0 else 0.0,
        "max_error_confidence": round(float(conf_errors["max_confidence"].max()), 6) if len(conf_errors) > 0 else None,
        "leaked_into_accept_count": leaked_accept,
        "true_to_pred_pair_counts": pair_counts,
    }

    out_json = reports_dir / "confident_errors_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Confident Incorrect Predictions Summary (TEST) ===")
    print(json.dumps(summary, indent=2))

    if len(conf_errors) > 0:
        show_cols = [
            c
            for c in [
                "image",
                "patient_id",
                "y_true_3c",
                "y_pred_3c",
                "prob_c0",
                "prob_c1",
                "prob_c2",
                "max_confidence",
                "primary_reason_code",
                "final_triage_decision",
            ]
            if c in conf_errors.columns
        ]
        print("\n=== Highest-Confidence Incorrect Predictions ===")
        print(conf_errors[show_cols].head(15).to_string(index=False))
    else:
        print(f"\nNo misclassifications found with max_confidence >= {args.min_confidence}.")


if __name__ == "__main__":
    main()
