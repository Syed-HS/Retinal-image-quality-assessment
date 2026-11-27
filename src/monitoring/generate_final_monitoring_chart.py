import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def format_site_label(site_id: str, drift_status: str) -> str:
    clean = str(site_id).strip().lower()
    mapping = {
        "site_a": "Clinic Site A",
        "site_b": "Clinic Site B",
        "site_c": "Clinic Site C",
    }
    base_name = mapping.get(clean, clean.replace("_", " ").title())
    return f"{base_name}\n({clean} | {drift_status})"


def main() -> None:
    reports_dir = Path("reports")
    site_csv = reports_dir / "site_a_b_c_comparison.csv"
    drift_json = reports_dir / "drift_monitoring_report.json"

    if not site_csv.exists():
        raise FileNotFoundError("Missing reports/site_a_b_c_comparison.csv. Run src.monitoring.site_monitoring_pipeline first.")

    site_df = pd.read_csv(site_csv).copy()
    drift_data = json.loads(drift_json.read_text(encoding="utf-8")) if drift_json.exists() else {}
    drift_by_site = {
        str(d.get("site_id", "")): str(d.get("drift_status", "N/A"))
        for d in drift_data.get("site_drift_comparisons", [])
    }

    labels = [
        format_site_label(str(s), drift_by_site.get(str(s), "N/A"))
        for s in site_df["site_id"]
    ]
    x = np.arange(len(labels))
    w = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

    # Panel 1: Triage Rates (Auto Handling, Human Review, Reject)
    axes[0, 0].bar(x - w, site_df["automatic_handling_rate"].astype(float) * 100.0, width=w, label="Auto Handling (%)")
    axes[0, 0].bar(x, site_df["human_review_rate"].astype(float) * 100.0, width=w, label="Human Review (%)")
    axes[0, 0].bar(x + w, site_df["reject_rate"].astype(float) * 100.0, width=w, label="Reject Rate (%)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels)
    axes[0, 0].set_ylabel("Share of Site Images (%)")
    axes[0, 0].set_title("Triage Rates by Screening Site")
    axes[0, 0].set_ylim(0, 108)
    axes[0, 0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0, 0].legend(loc="upper right")

    # Panel 2: False Acceptance & False Rejection Rates
    fa_pct = site_df["false_acceptance_rate"].astype(float) * 100.0
    fr_pct = site_df["false_rejection_rate"].astype(float) * 100.0
    b_fa = axes[0, 1].bar(x - w / 2, fa_pct, width=w, label="False Acceptance (%)")
    b_fr = axes[0, 1].bar(x + w / 2, fr_pct, width=w, label="False Rejection (%)")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels)
    axes[0, 1].set_ylabel("Error Rate (%)")
    axes[0, 1].set_title("False Acceptance vs. False Rejection by Site")
    axes[0, 1].set_ylim(0, max(108.0, float(max(fa_pct.max(), fr_pct.max())) * 1.18))
    axes[0, 1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0, 1].legend(loc="upper right")
    for bars in (b_fa, b_fr):
        for bar in bars:
            val = bar.get_height()
            axes[0, 1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # Panel 3: Mean Confidence Score per Site
    conf_vals = site_df["mean_confidence"].astype(float)
    b_conf = axes[1, 0].bar(x, conf_vals, width=0.45)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels)
    axes[1, 0].set_ylabel("Mean Max Confidence")
    axes[1, 0].set_title("Mean Model Confidence by Screening Site")
    axes[1, 0].set_ylim(0, 1.08)
    axes[1, 0].grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar in b_conf:
        val = bar.get_height()
        axes[1, 0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    # Panel 4: Manual Grader Baseline vs. Estimated Minutes Saved
    base_min = site_df["baseline_grader_minutes"].astype(float)
    saved_min = site_df["estimated_grader_minutes_saved"].astype(float)
    axes[1, 1].bar(x - w / 2, base_min, width=w * 1.2, label="Manual Baseline (min)")
    axes[1, 1].bar(x + w / 2, saved_min, width=w * 1.2, label="Estimated Saved (min)")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylabel("Minutes")
    axes[1, 1].set_title("Grader Baseline vs. Estimated Minutes Saved by Site")
    axes[1, 1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1, 1].legend(loc="upper right")

    total_saved = float(saved_min.sum())
    fig.suptitle(
        f"Final Screening Site Monitoring Summary (Clinic Sites A, B, C) | Total Saved: {total_saved:.2f} min",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.008,
        "Note: Site A, Site B, and Site C represent three screening/deployment sites (not separate models) evaluated under the same triage engine.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])

    out_png = reports_dir / "final_monitoring_summary_chart.png"
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved final chart to: {out_png}")


if __name__ == "__main__":
    main()
