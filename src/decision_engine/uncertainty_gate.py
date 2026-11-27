import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compute_entropy_and_margin(probs_3c: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(probs_3c, eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    # Normalized entropy in [0, 1] for 3 classes (ln(3) is maximum entropy)
    max_ent = np.log(3.0)
    norm_entropy = -np.sum(p * np.log(p), axis=1) / max_ent

    sorted_p = np.sort(p, axis=1)
    top1 = sorted_p[:, -1]
    top2 = sorted_p[:, -2]
    margin = top1 - top2
    return norm_entropy, margin


def evaluate_uncertainty_gate(
    df: pd.DataFrame,
    entropy_thresh: float = 0.65,
    margin_thresh: float = 0.20,
) -> pd.DataFrame:
    probs = df[["prob_c0", "prob_c1", "prob_c2"]].astype(float).to_numpy()
    norm_ent, margin = compute_entropy_and_margin(probs)

    out = df.copy()
    out["norm_entropy"] = [round(float(e), 6) for e in norm_ent]
    out["top1_top2_margin"] = [round(float(m), 6) for m in margin]
    out["uncertain_flag"] = (norm_ent >= entropy_thresh) | (margin < margin_thresh)

    def reason(row) -> str:
        reasons = []
        if float(row["norm_entropy"]) >= entropy_thresh:
            reasons.append("HIGH_ENTROPY")
        if float(row["top1_top2_margin"]) < margin_thresh:
            reasons.append("LOW_MARGIN")
        return "|".join(reasons) if reasons else "CONFIDENT"

    out["uncertainty_reason"] = [reason(r) for _, r in out.iterrows()]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Implement entropy & top-2 probability margin uncertainty gate.")
    parser.add_argument("--entropy-threshold", type=float, default=0.65, help="Normalized entropy cutoff in [0, 1].")
    parser.add_argument("--margin-threshold", type=float, default=0.20, help="Minimum top1 - top2 probability margin.")
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    test_cal = reports_dir / "decision_engine_test_calibrated_probs.csv"
    test_raw = reports_dir / "decision_engine_test_probs.csv"
    src_p = test_cal if test_cal.exists() else test_raw

    if not src_p.exists():
        print("Missing test probability CSV in reports/. Run Step 2 or Step 4 first.")
        return

    df = pd.read_csv(src_p)
    gated = evaluate_uncertainty_gate(df, entropy_thresh=args.entropy_threshold, margin_thresh=args.margin_threshold)

    out_csv = reports_dir / "decision_engine_test_uncertainty.csv"
    gated.to_csv(out_csv, index=False)

    unc_mask = gated["uncertain_flag"].to_numpy()
    err_mask = (gated["y_true_3c"].astype(int) != gated["y_pred_3c"].astype(int)).to_numpy()
    total_errors = int(np.sum(err_mask))
    caught_errors = int(np.sum(unc_mask & err_mask))

    summary = {
        "source_csv": str(src_p),
        "entropy_threshold": args.entropy_threshold,
        "margin_threshold": args.margin_threshold,
        "total_samples": int(len(gated)),
        "uncertain_count": int(np.sum(unc_mask)),
        "uncertain_pct": round(float(np.mean(unc_mask) * 100.0), 2),
        "mean_norm_entropy": round(float(gated["norm_entropy"].mean()), 4),
        "mean_top1_top2_margin": round(float(gated["top1_top2_margin"].mean()), 4),
        "total_misclassifications": total_errors,
        "misclassifications_flagged_uncertain": caught_errors,
        "error_capture_rate": round(float(caught_errors / max(1, total_errors)), 4) if total_errors > 0 else 1.0,
        "output_csv": str(out_csv),
    }

    out_json = reports_dir / "uncertainty_gate_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Uncertainty Gate Summary (TEST) ===")
    print(json.dumps(summary, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "prob_c0", "prob_c1", "prob_c2", "norm_entropy", "top1_top2_margin", "uncertain_flag", "uncertainty_reason"] if c in gated.columns]
    flagged_df = gated[gated["uncertain_flag"]]
    if len(flagged_df) > 0:
        print("\n=== Sample Flagged Uncertain Cases ===")
        print(flagged_df[show_cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
