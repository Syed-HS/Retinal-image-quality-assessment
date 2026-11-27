import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd


def load_loss_series(reports_dir: Path, model_name: str, site_tag: str | None) -> pd.DataFrame | None:
    candidates = []
    if site_tag:
        candidates.append(reports_dir / f"{model_name}_{site_tag}_loss_history.csv")
    candidates.append(reports_dir / f"{model_name}_loss_history.csv")
    for p in candidates:
        if p.exists():
            return pd.read_csv(p)
    return None


def main() -> None:
    reports_dir = Path("reports")
    comp_csv = reports_dir / "all_three_models_comparison.csv"
    comp_json = reports_dir / "all_three_models_comparison.json"

    if not comp_csv.exists():
        print("Missing reports/all_three_models_comparison.csv. Run compare_all_three_candidates.py first.")
        return

    df = pd.read_csv(comp_csv)
    best_model = None
    best_site = None
    if comp_json.exists():
        meta = json.loads(comp_json.read_text(encoding="utf-8"))
        best_model = meta.get("best_candidate_model")
        best_site = meta.get("best_candidate_simulation_set")

    labels = []
    for _, r in df.iterrows():
        m = str(r["model"])
        s = str(r["simulation_set"]) if "simulation_set" in r and pd.notna(r["simulation_set"]) else ""
        tag = f" [BEST: {m}]" if best_model and m == best_model else ""
        labels.append(f"{m}\n({s}){tag}")

    x = np.arange(len(df))

    fig = plt.figure(figsize=(18, 9.5))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.22)

    winner_txt = f"{best_model} ({best_site})" if best_model and best_site else (best_model or "Ranked Top Candidate")
    fig.suptitle(
        f"All-Three-Model Comparison for Decision Engine — Best Candidate: {winner_txt}",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    # Panel 1 (Top-Left): Classification & Reject Recall Metrics
    ax_cls = fig.add_subplot(gs[0, 0])
    cls_cols = [
        ("test_accuracy", "Accuracy"),
        ("macro_precision", "Macro Prec"),
        ("macro_recall", "Macro Rec"),
        ("macro_f1", "Macro F1"),
        ("reject_class_recall", "Reject Rec"),
    ]
    avail_cls = [(c, lbl) for c, lbl in cls_cols if c in df.columns and df[c].notna().any()]
    if avail_cls:
        n_b = len(avail_cls)
        w = min(0.8 / max(1, n_b), 0.16)
        offs = (np.arange(n_b) - (n_b - 1) / 2.0) * w
        for i, (col, lbl) in enumerate(avail_cls):
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
            bars = ax_cls.bar(x + offs[i], vals, width=w, label=lbl)
            for b, v in zip(bars, vals):
                ax_cls.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax_cls.set_ylim(0.0, 1.15)
        ax_cls.set_xticks(x)
        ax_cls.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax_cls.set_ylabel("Score")
        ax_cls.set_title("1. Classification Metrics & Reject-Class Recall", fontsize=11, fontweight="bold")
        ax_cls.grid(axis="y", linestyle="--", alpha=0.35)
        ax_cls.legend(loc="upper right", ncol=2, fontsize=8)

    # Panel 2 (Top-Right): Efficiency, Size, Loss & Failure Count (normalized or grouped bars)
    ax_eff = fig.add_subplot(gs[0, 1])
    eff_cols = [
        ("inference_ms_per_image", "Latency (ms/img)"),
        ("model_size_mb", "Size (MB)"),
        ("best_val_loss", "Best Val Loss"),
        ("failure_cases_count", "Failures"),
    ]
    avail_eff = [(c, lbl) for c, lbl in eff_cols if c in df.columns and df[c].notna().any()]
    if avail_eff:
        n_e = len(avail_eff)
        w_e = min(0.78 / max(1, n_e), 0.19)
        offs_e = (np.arange(n_e) - (n_e - 1) / 2.0) * w_e
        for i, (col, lbl) in enumerate(avail_eff):
            raw_vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy()
            max_v = float(np.max(raw_vals)) if len(raw_vals) > 0 and float(np.max(raw_vals)) > 0 else 1.0
            norm_vals = raw_vals / max_v
            bars = ax_eff.bar(x + offs_e[i], norm_vals, width=w_e, label=f"{lbl} (max={max_v:.2f})")
            for b, rv, nv in zip(bars, raw_vals, norm_vals):
                txt = f"{int(round(rv))}" if col == "failure_cases_count" else f"{rv:.2f}"
                ax_eff.text(b.get_x() + b.get_width() / 2.0, nv + 0.015, txt, ha="center", va="bottom", fontsize=7.5)
        ax_eff.set_ylim(0.0, 1.22)
        ax_eff.set_xticks(x)
        ax_eff.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax_eff.set_ylabel("Relative Scale (0 - 1 of Max)")
        ax_eff.set_title("2. Latency, Model Size, Val Loss & Error Count", fontsize=11, fontweight="bold")
        ax_eff.grid(axis="y", linestyle="--", alpha=0.35)
        ax_eff.legend(loc="upper right", ncol=2, fontsize=7.5)

    # Panel 3 (Bottom Span Across Both Columns): Training & Validation Loss Curves for All Three Models
    ax_loss = fig.add_subplot(gs[1, :])
    plotted_any = False
    for _, r in df.iterrows():
        m_name = str(r["model"])
        s_tag = str(r["simulation_set"]) if "simulation_set" in r and pd.notna(r["simulation_set"]) else None
        ldf = load_loss_series(reports_dir, m_name, s_tag)
        if ldf is not None and len(ldf) > 0:
            plotted_any = True
            ep = ldf["epoch"] if "epoch" in ldf.columns else np.arange(1, len(ldf) + 1)
            prefix = f"{m_name} ({s_tag or 'base'})"
            if "train_loss" in ldf.columns:
                ax_loss.plot(ep, ldf["train_loss"], marker="o", linestyle="-", label=f"{prefix} - Train Loss")
            if "val_loss" in ldf.columns:
                ax_loss.plot(ep, ldf["val_loss"], marker="s", linestyle="--", label=f"{prefix} - Val Loss")

    if plotted_any:
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("CrossEntropy Loss")
        ax_loss.set_title("3. Training & Validation Loss Curves Across All Three Models", fontsize=11, fontweight="bold")
        ax_loss.grid(True, linestyle="--", alpha=0.35)
        ax_loss.legend(loc="upper right", ncol=3, fontsize=8)
    else:
        ax_loss.text(0.5, 0.5, "No loss history CSVs found yet.", ha="center", va="center", fontsize=11)
        ax_loss.axis("off")

    out_img = reports_dir / "all_three_models_combined_comparison.png"
    plt.savefig(out_img, dpi=160)
    plt.close(fig)
    print("Saved combined single-page comparison chart:", out_img)


if __name__ == "__main__":
    main()
