import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd


def draw_box(ax, xy, w, h, title, body, facecolor="#eef4fb", edgecolor="#2b5c8f"):
    x, y = xy
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h * 0.72, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#102a43")
    ax.text(x + w / 2.0, y + h * 0.34, body, ha="center", va="center", fontsize=8.0, color="#243b53")


def draw_arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#334e68"),
    )


def pick_winner(df: pd.DataFrame, col: str, higher_is_better: bool = True) -> str:
    if col not in df.columns or df[col].isna().all():
        return "N/A"
    sub = df.dropna(subset=[col]).copy()
    sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub = sub.dropna(subset=[col])
    if len(sub) == 0:
        return "N/A"
    best_row = sub.sort_values(by=col, ascending=not higher_is_better).iloc[0]
    return f"{best_row['model']} ({best_row['simulation_set']}) [{best_row[col]}]"


def main() -> None:
    reports_dir = Path("reports")
    comp_csv = reports_dir / "all_three_models_comparison.csv"
    comp_json = reports_dir / "all_three_models_comparison.json"

    if not comp_csv.exists():
        print("Missing reports/all_three_models_comparison.csv. Run compare_all_three_candidates.py first.")
        return

    df = pd.read_csv(comp_csv)
    meta = json.loads(comp_json.read_text(encoding="utf-8")) if comp_json.exists() else {}

    best_overall = meta.get("best_candidate_model", "N/A")
    best_site = meta.get("best_candidate_simulation_set", "N/A")

    winners = {
        "Best Macro F1": pick_winner(df, "macro_f1", higher_is_better=True),
        "Best Macro Precision": pick_winner(df, "macro_precision", higher_is_better=True),
        "Best Macro Recall": pick_winner(df, "macro_recall", higher_is_better=True),
        "Best Reject-Class Recall": pick_winner(df, "reject_class_recall", higher_is_better=True),
        "Best Test Accuracy": pick_winner(df, "test_accuracy", higher_is_better=True),
        "Fastest Inference (ms/img)": pick_winner(df, "inference_ms_per_image", higher_is_better=False),
        "Smallest Checkpoint (MB)": pick_winner(df, "model_size_mb", higher_is_better=False),
        "Lowest Val Loss": pick_winner(df, "best_val_loss", higher_is_better=False),
        "Fewest Failure Cases": pick_winner(df, "failure_cases_count", higher_is_better=False),
    }

    print("=== Metric-by-Metric Winner Breakdown ===")
    for k, v in winners.items():
        print(f"{k:28s}: {v}")
    print(f"\nBest Candidate Model        : {best_overall} ({best_site})")

    # Build Block Diagram + Winners Summary Visual
    fig = plt.figure(figsize=(16, 9.5))
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.92])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.97,
        "Retinal Fundus 3-Class Pipeline: Block Architecture, Metric Winners & Decision Engine Flow",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#102a43",
    )

    # Top row: Data & Leak-Free Splits
    draw_box(
        ax,
        (0.04, 0.78),
        0.26,
        0.13,
        "1. Input & Label Mapping",
        "1,200 Retinal Images -> 224x224\n5 Grades (0-4) -> 3 Classes (0, 1, 2/Reject)",
        facecolor="#e6f4ea",
        edgecolor="#1e7e34",
    )
    draw_box(
        ax,
        (0.37, 0.78),
        0.26,
        0.13,
        "2. Patient-Grouped Splits",
        "Grouped by patient_id (840 / 180 / 180)\nZero patient leakage across Train/Val/Test",
        facecolor="#e6f4ea",
        edgecolor="#1e7e34",
    )
    draw_box(
        ax,
        (0.70, 0.78),
        0.26,
        0.13,
        "3. Domain Simulation Sets",
        "Site A: Reference | Site B: Illum/Contrast\nSite C: Blur/Noise Degradation",
        facecolor="#e8f0fe",
        edgecolor="#1967d2",
    )
    draw_arrow(ax, (0.30, 0.845), (0.37, 0.845))
    draw_arrow(ax, (0.63, 0.845), (0.70, 0.845))

    # Middle row: Three Independent Model Tracks
    draw_box(
        ax,
        (0.04, 0.53),
        0.26,
        0.15,
        "Track A: MobileNetV2 + Site A",
        "Standalone script & checkpoint\nBaseline lightweight architecture",
    )
    draw_box(
        ax,
        (0.37, 0.53),
        0.26,
        0.15,
        "Track B: ResNet50 + Site B",
        "Standalone script & checkpoint\nResidual blocks under Illum/Contrast shift",
    )
    draw_box(
        ax,
        (0.70, 0.53),
        0.26,
        0.15,
        "Track C: EfficientNet-B0 + Site C",
        "Standalone script & checkpoint\nCompound scaling under Blur/Noise",
    )
    draw_arrow(ax, (0.83, 0.78), (0.17, 0.68))
    draw_arrow(ax, (0.83, 0.78), (0.50, 0.68))
    draw_arrow(ax, (0.83, 0.78), (0.83, 0.68))

    # Lower-mid row: Evaluation & Decision Engine
    draw_box(
        ax,
        (0.04, 0.28),
        0.43,
        0.15,
        "4. Unified 3-Model Evaluation",
        "Precision, Recall, Macro F1, Reject-Class Recall\nLatency (ms/img), Model Size (MB), CM & Failure Cases",
        facecolor="#fef7e0",
        edgecolor="#b06000",
    )
    draw_box(
        ax,
        (0.53, 0.28),
        0.43,
        0.15,
        "5. Decision Engine Selection",
        f"Best Candidate: {best_overall} ({best_site})\nRoutes predictions, reject cases & fallback review",
        facecolor="#fce8e6",
        edgecolor="#c5221f",
    )
    draw_arrow(ax, (0.17, 0.53), (0.20, 0.43))
    draw_arrow(ax, (0.50, 0.53), (0.26, 0.43))
    draw_arrow(ax, (0.83, 0.53), (0.32, 0.43))
    draw_arrow(ax, (0.47, 0.355), (0.53, 0.355))

    # Bottom box: Metric-by-Metric Winners Summary
    summary_lines = [f"{k}: {v}" for k, v in list(winners.items())[:6]]
    summary_lines_r = [f"{k}: {v}" for k, v in list(winners.items())[6:]]
    draw_box(
        ax,
        (0.04, 0.03),
        0.92,
        0.19,
        "Metric-by-Metric Winners (Loaded from reports/all_three_models_comparison.csv)",
        "LEFT:  " + "  |  ".join(summary_lines[:3]) + "\n"
        + "          " + "  |  ".join(summary_lines[3:]) + "\n"
        + "RIGHT: " + "  |  ".join(summary_lines_r),
        facecolor="#f8fafc",
        edgecolor="#486581",
    )

    out_png = reports_dir / "pipeline_block_diagram_and_winners.png"
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    print("Saved block diagram & winners summary:", out_png)


if __name__ == "__main__":
    main()
