import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_ece_and_bins(y_true: np.ndarray, y_pred: np.ndarray, confs: np.ndarray, n_bins: int = 10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    correct = (y_pred == y_true).astype(float)
    total = max(1, len(y_true))
    ece = 0.0
    bin_rows = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confs[mask]))
            avg_acc = float(np.mean(correct[mask]))
            gap = abs(avg_conf - avg_acc)
            ece += (cnt / total) * gap
        else:
            avg_conf = float((lo + hi) / 2.0)
            avg_acc = np.nan
            gap = 0.0
        bin_rows.append({
            "bin_idx": i,
            "bin_range": f"[{lo:.1f}, {hi:.1f}]" if i == n_bins - 1 else f"[{lo:.1f}, {hi:.1f})",
            "count": cnt,
            "avg_confidence": round(avg_conf, 4),
            "empirical_accuracy": round(avg_acc, 4) if not np.isnan(avg_acc) else None,
            "abs_gap": round(float(gap), 4),
        })

    return round(float(ece), 4), bin_rows


def compute_brier_score(y_true: np.ndarray, probs_3c: np.ndarray) -> float:
    one_hot = np.eye(3, dtype=float)[y_true]
    return round(float(np.mean(np.sum((probs_3c - one_hot) ** 2, axis=1))), 4)


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = {"splits": {}}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_idx = 0

    for split_name in ["val", "test"]:
        csv_p = reports_dir / f"decision_engine_{split_name}_probs.csv"
        if not csv_p.exists():
            continue
        df = pd.read_csv(csv_p)
        y_true = df["y_true_3c"].astype(int).to_numpy()
        y_pred = df["y_pred_3c"].astype(int).to_numpy()
        confs = df["max_confidence"].astype(float).to_numpy()
        probs_3c = df[["prob_c0", "prob_c1", "prob_c2"]].astype(float).to_numpy()

        ece, bin_rows = compute_ece_and_bins(y_true, y_pred, confs, n_bins=10)
        brier = compute_brier_score(y_true, probs_3c)
        mean_conf = round(float(np.mean(confs)), 4)
        emp_acc = round(float(np.mean(y_pred == y_true)), 4)
        overconfidence_gap = round(float(mean_conf - emp_acc), 4)

        split_res = {
            "samples": int(len(df)),
            "empirical_accuracy": emp_acc,
            "mean_max_confidence": mean_conf,
            "overconfidence_gap": overconfidence_gap,
            "ece_10bins": ece,
            "brier_score": brier,
            "bins": bin_rows,
        }
        summary["splits"][split_name] = split_res

        print(f"\n=== {split_name.upper()} Calibration Summary ===")
        print(json.dumps({k: v for k, v in split_res.items() if k != "bins"}, indent=2))
        bdf = pd.DataFrame(bin_rows)
        print(bdf[bdf["count"] > 0].to_string(index=False))

        ax = axes[ax_idx]
        valid_bins = [r for r in bin_rows if r["count"] > 0 and r["empirical_accuracy"] is not None]
        b_confs = [r["avg_confidence"] for r in valid_bins]
        b_accs = [r["empirical_accuracy"] for r in valid_bins]
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        ax.plot(b_confs, b_accs, marker="o", label=f"{split_name.upper()} (ECE={ece:.3f})")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(f"Reliability Diagram ({split_name.upper()})")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right")
        ax_idx += 1

    for extra in axes[ax_idx:]:
        extra.set_visible(False)

    plt.tight_layout()
    diag_p = reports_dir / "calibration_reliability_diagram.png"
    plt.savefig(diag_p, dpi=150)
    plt.close(fig)

    out_json = reports_dir / "calibration_check_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved calibration summary:", out_json)
    print("Saved reliability diagram:", diag_p)


if __name__ == "__main__":
    main()
