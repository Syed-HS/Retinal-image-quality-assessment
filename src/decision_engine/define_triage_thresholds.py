import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def classify_triage_row(
    y_pred: int,
    max_conf: float,
    accept_thresh: float,
    review_thresh: float,
    reject_thresh: float,
    reject_class: int = 2,
) -> str:
    if y_pred == reject_class and max_conf >= reject_thresh:
        return "REJECT"
    if max_conf >= accept_thresh:
        return "ACCEPT"
    if max_conf >= review_thresh:
        return "HUMAN_REVIEW"
    return "REJECT"


def main() -> None:
    parser = argparse.ArgumentParser(description="Define acceptance, rejection, and human-review thresholds.")
    parser.add_argument("--accept-threshold", type=float, default=0.75)
    parser.add_argument("--review-threshold", type=float, default=0.50)
    parser.add_argument("--reject-threshold", type=float, default=0.50)
    parser.add_argument("--reject-class", type=int, default=2)
    args = parser.parse_args()

    if not (0.0 <= args.reject_threshold <= args.accept_threshold <= 1.0):
        raise ValueError("Require 0.0 <= reject_threshold <= accept_threshold <= 1.0.")
    if not (0.0 <= args.review_threshold <= args.accept_threshold <= 1.0):
        raise ValueError("Require 0.0 <= review_threshold <= accept_threshold <= 1.0.")

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    val_cal = reports_dir / "decision_engine_val_calibrated_probs.csv"
    val_raw = reports_dir / "decision_engine_val_probs.csv"
    src_p = val_cal if val_cal.exists() else val_raw

    thresholds_cfg = {
        "accept_threshold": round(float(args.accept_threshold), 4),
        "review_threshold": round(float(args.review_threshold), 4),
        "reject_threshold": round(float(args.reject_threshold), 4),
        "reject_class": int(args.reject_class),
        "source_validation_csv": str(src_p) if src_p.exists() else None,
        "routing_rules": {
            "ACCEPT": f"max_confidence >= {args.accept_threshold:.2f} and predicted_class != {args.reject_class}",
            "HUMAN_REVIEW": f"{args.review_threshold:.2f} <= max_confidence < {args.accept_threshold:.2f} and predicted_class != {args.reject_class}",
            "REJECT": f"predicted_class == {args.reject_class} (with conf >= {args.reject_threshold:.2f}) OR max_confidence < {args.review_threshold:.2f}",
        },
    }

    if src_p.exists():
        df = pd.read_csv(src_p).copy()
        y_true = df["y_true_3c"].astype(int).to_numpy()
        y_pred = df["y_pred_3c"].astype(int).to_numpy()
        confs = df["max_confidence"].astype(float).to_numpy()

        decisions = [
            classify_triage_row(
                int(yp), float(cf), args.accept_threshold, args.review_threshold, args.reject_threshold, args.reject_class
            )
            for yp, cf in zip(y_pred, confs)
        ]
        df["triage_action"] = decisions
        df["is_correct"] = (y_true == y_pred).astype(int)

        counts = df["triage_action"].value_counts().to_dict()
        acc_by_action = {
            act: round(float(df.loc[df["triage_action"] == act, "is_correct"].mean()), 4)
            for act in sorted(df["triage_action"].unique())
        }

        sweep_rows = []
        for acc_t in [0.65, 0.75, 0.85]:
            if acc_t < args.review_threshold:
                continue
            acts = [
                classify_triage_row(int(yp), float(cf), acc_t, args.review_threshold, args.reject_threshold, args.reject_class)
                for yp, cf in zip(y_pred, confs)
            ]
            s_df = pd.DataFrame({"act": acts, "ok": (y_true == y_pred).astype(int)})
            acc_rate = float(np.mean([a == "ACCEPT" for a in acts]))
            rev_rate = float(np.mean([a == "HUMAN_REVIEW" for a in acts]))
            rej_rate = float(np.mean([a == "REJECT" for a in acts]))
            accepted_ok = s_df[s_df["act"] == "ACCEPT"]["ok"]
            sweep_rows.append({
                "accept_thresh": acc_t,
                "review_thresh": args.review_threshold,
                "reject_thresh": args.reject_threshold,
                "accept_pct": round(acc_rate * 100, 1),
                "review_pct": round(rev_rate * 100, 1),
                "reject_pct": round(rej_rate * 100, 1),
                "accepted_accuracy": round(float(accepted_ok.mean()), 4) if len(accepted_ok) > 0 else None,
            })

        thresholds_cfg["validation_preview"] = {
            "samples": int(len(df)),
            "action_counts": {k: int(v) for k, v in counts.items()},
            "accuracy_by_action": acc_by_action,
            "threshold_sweep": sweep_rows,
        }
        print("=== Validation Triage Preview ===")
        print(json.dumps(thresholds_cfg["validation_preview"], indent=2))

    out_json = reports_dir / "triage_thresholds.json"
    out_json.write_text(json.dumps(thresholds_cfg, indent=2), encoding="utf-8")
    print("\nSaved triage thresholds:", out_json)


if __name__ == "__main__":
    main()
