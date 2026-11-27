import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.decision_engine.check_confidence_calibration import compute_brier_score, compute_ece_and_bins


def compute_nll(y_true: np.ndarray, probs_3c: np.ndarray, eps: float = 1e-12) -> float:
    clipped = np.clip(probs_3c, eps, 1.0)
    idx = np.arange(len(y_true))
    return round(float(-np.mean(np.log(clipped[idx, y_true]))), 4)


def compute_mce(bin_rows: list[dict]) -> float:
    gaps = [float(r["abs_gap"]) for r in bin_rows if r["count"] > 0 and r["empirical_accuracy"] is not None]
    return round(float(max(gaps)), 4) if gaps else 0.0


def analyze_csv(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    y_true = df["y_true_3c"].astype(int).to_numpy()
    y_pred = df["y_pred_3c"].astype(int).to_numpy()
    confs = df["max_confidence"].astype(float).to_numpy()
    probs = df[["prob_c0", "prob_c1", "prob_c2"]].astype(float).to_numpy()

    ece, bins = compute_ece_and_bins(y_true, y_pred, confs, n_bins=10)
    mce = compute_mce(bins)
    brier = compute_brier_score(y_true, probs)
    nll = compute_nll(y_true, probs)
    acc = round(float(np.mean(y_true == y_pred)), 4)
    mean_conf = round(float(np.mean(confs)), 4)

    return {
        "samples": int(len(df)),
        "accuracy": acc,
        "mean_confidence": mean_conf,
        "ece": ece,
        "mce": mce,
        "brier_score": brier,
        "nll": nll,
        "bins": bins,
    }


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    results = {"splits": {}}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_idx = 0

    for split_name in ["val", "test"]:
        raw_p = reports_dir / f"decision_engine_{split_name}_probs.csv"
        cal_p = reports_dir / f"decision_engine_{split_name}_calibrated_probs.csv"
        if not cal_p.exists():
            continue

        cal_stats = analyze_csv(cal_p)
        raw_stats = analyze_csv(raw_p) if raw_p.exists() else None

        entry = {
            "calibrated": {k: v for k, v in cal_stats.items() if k != "bins"},
        }
        if raw_stats is not None:
            entry["uncalibrated"] = {k: v for k, v in raw_stats.items() if k != "bins"}
            entry["delta_ece"] = round(cal_stats["ece"] - raw_stats["ece"], 4)
            entry["delta_brier"] = round(cal_stats["brier_score"] - raw_stats["brier_score"], 4)
            entry["delta_nll"] = round(cal_stats["nll"] - raw_stats["nll"], 4)

        results["splits"][split_name] = entry

        print(f"\n=== {split_name.upper()} Calibration Error Report ===")
        print(json.dumps(entry, indent=2))

        ax = axes[plot_idx]
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal Diagonal")
        if raw_stats is not None:
            r_valid = [b for b in raw_stats["bins"] if b["count"] > 0 and b["empirical_accuracy"] is not None]
            ax.plot(
                [b["avg_confidence"] for b in r_valid],
                [b["empirical_accuracy"] for b in r_valid],
                marker="x",
                linestyle=":",
                label=f"Raw (ECE={raw_stats['ece']:.3f}, NLL={raw_stats['nll']:.3f})",
            )
        c_valid = [b for b in cal_stats["bins"] if b["count"] > 0 and b["empirical_accuracy"] is not None]
        ax.plot(
            [b["avg_confidence"] for b in c_valid],
            [b["empirical_accuracy"] for b in c_valid],
            marker="o",
            label=f"Calibrated (ECE={cal_stats['ece']:.3f}, NLL={cal_stats['nll']:.3f})",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(f"{split_name.upper()} Calibration Comparison")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5)
        plot_idx += 1

    for extra in axes[plot_idx:]:
        extra.set_visible(False)

    plt.tight_layout()
    out_png = reports_dir / "post_calibration_reliability.png"
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    out_json = reports_dir / "calibration_error_metrics.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved calibration error metrics:", out_json)
    print("Saved post-calibration plot   :", out_png)


if __name__ == "__main__":
    main()
