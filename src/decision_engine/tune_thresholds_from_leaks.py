import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.decision_engine.reason_code_mapping import map_row_reason_codes
from src.decision_engine.uncertainty_gate import evaluate_uncertainty_gate


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect leaked confident errors and adjust triage thresholds cleanly.")
    parser.add_argument("--min-confidence", type=float, default=0.70, help="Confidence floor for confident misclassifications.")
    parser.add_argument("--new-accept-threshold", type=float, default=None, help="Optional new accept threshold to apply and save.")
    parser.add_argument("--new-review-threshold", type=float, default=None, help="Optional new review threshold to apply and save.")
    parser.add_argument("--new-margin-threshold", type=float, default=None, help="Optional new top1-top2 margin threshold.")
    parser.add_argument("--recompute-downstream", action="store_true", help="Re-run reason codes, triage test, and confident errors after saving.")
    args = parser.parse_args()

    reports_dir = Path("reports")
    thresh_p = reports_dir / "triage_thresholds.json"
    t_cfg = json.loads(thresh_p.read_text(encoding="utf-8")) if thresh_p.exists() else {}

    accept_t = float(t_cfg.get("accept_threshold", 0.75))
    review_t = float(t_cfg.get("review_threshold", 0.50))
    reject_t = float(t_cfg.get("reject_threshold", 0.50))
    reject_class = int(t_cfg.get("reject_class", 2))

    triaged_p = reports_dir / "decision_engine_test_triaged.csv"
    if not triaged_p.exists():
        print("Missing reports/decision_engine_test_triaged.csv. Run Step 16 first.")
        return

    df = pd.read_csv(triaged_p).copy()
    y_true = df["y_true_3c"].astype(int)
    y_pred = df["y_pred_3c"].astype(int)
    confs = df["max_confidence"].astype(float)

    action_col = "final_triage_decision" if "final_triage_decision" in df.columns else "reason_suggested_action"
    leaked_df = df[(y_true != y_pred) & (confs >= args.min_confidence) & (df[action_col] == "ACCEPT")].copy()
    leaked_df = leaked_df.sort_values(by="max_confidence", ascending=False).reset_index(drop=True)

    print(f"=== Leaked Confident Errors (err & conf >= {args.min_confidence:.2f} & action == ACCEPT): {len(leaked_df)} ===")
    if len(leaked_df) > 0:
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
                "top1_top2_margin",
                "norm_entropy",
                "primary_reason_code",
            ]
            if c in leaked_df.columns
        ]
        print(leaked_df[show_cols].to_string(index=False))
        max_leak_conf = float(leaked_df["max_confidence"].max())
        recommended_acc = round(min(0.99, max(accept_t, max_leak_conf + 0.01)), 2)
        print(f"\nHighest leaked confidence : {max_leak_conf:.4f}")
        print(f"Suggested accept threshold: {recommended_acc:.2f} (just above highest leaked error)")
    else:
        print("Zero confident errors leaked into ACCEPT at current settings.")

    # Sweep candidate accept thresholds on current test set to show trade-off
    sweep = []
    for cand_acc in [0.75, 0.80, 0.85, 0.90, 0.95]:
        if cand_acc < review_t:
            continue
        acts = [
            map_row_reason_codes(r, cand_acc, review_t, reject_t, reject_class)[2]
            for _, r in df.iterrows()
        ]
        acc_mask = np.array(acts) == "ACCEPT"
        err_mask = (y_true != y_pred).to_numpy()
        leaks = int(np.sum(acc_mask & err_mask & (confs.to_numpy() >= args.min_confidence)))
        acc_cnt = int(np.sum(acc_mask))
        acc_ok_rate = round(float(np.mean((y_true.to_numpy() == y_pred.to_numpy())[acc_mask])), 4) if acc_cnt > 0 else None
        sweep.append({
            "accept_threshold": cand_acc,
            "accepted_count": acc_cnt,
            "accepted_pct": round(float(acc_cnt / max(1, len(df)) * 100.0), 1),
            "accepted_accuracy": acc_ok_rate,
            "leaked_confident_errors": leaks,
        })

    print("\n=== Accept Threshold Sweep (TEST) ===")
    print(pd.DataFrame(sweep).to_string(index=False))

    # Apply requested updates cleanly
    updated = False
    if args.new_accept_threshold is not None:
        accept_t = float(args.new_accept_threshold)
        t_cfg["accept_threshold"] = round(accept_t, 4)
        updated = True
    if args.new_review_threshold is not None:
        review_t = float(args.new_review_threshold)
        t_cfg["review_threshold"] = round(review_t, 4)
        updated = True

    if not (0.0 <= reject_t <= accept_t <= 1.0) or not (0.0 <= review_t <= accept_t <= 1.0):
        raise ValueError("Invalid threshold ordering: require 0 <= reject_threshold, review_threshold <= accept_threshold <= 1.")

    if updated:
        t_cfg["routing_rules"] = {
            "ACCEPT": f"max_confidence >= {accept_t:.2f} and predicted_class != {reject_class}",
            "HUMAN_REVIEW": f"{review_t:.2f} <= max_confidence < {accept_t:.2f} and predicted_class != {reject_class}",
            "REJECT": f"predicted_class == {reject_class} (with conf >= {reject_t:.2f}) OR max_confidence < {review_t:.2f}",
        }
        thresh_p.write_text(json.dumps(t_cfg, indent=2), encoding="utf-8")
        print("\nUpdated and saved:", thresh_p)

    if args.new_margin_threshold is not None:
        unc_p = reports_dir / "decision_engine_test_uncertainty.csv"
        if unc_p.exists():
            unc_summary_p = reports_dir / "uncertainty_gate_summary.json"
            ent_t = 0.65
            if unc_summary_p.exists():
                ent_t = float(json.loads(unc_summary_p.read_text(encoding="utf-8")).get("entropy_threshold", 0.65))
            ud = pd.read_csv(unc_p)
            ud_new = evaluate_uncertainty_gate(ud, entropy_thresh=ent_t, margin_thresh=float(args.new_margin_threshold))
            ud_new.to_csv(unc_p, index=False)
            print(f"Updated {unc_p} with margin_threshold={args.new_margin_threshold}")

    if args.recompute_downstream:
        import subprocess, sys
        for mod in [
            "src.decision_engine.reason_code_mapping",
            "src.decision_engine.test_triage_decisions",
            "src.decision_engine.record_confident_errors",
        ]:
            subprocess.run([sys.executable, "-m", mod], check=True)


if __name__ == "__main__":
    main()
