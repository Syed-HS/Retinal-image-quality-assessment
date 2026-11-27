import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def compute_overexposure_stats(img_path: Path, clip_threshold: float = 0.92, resize_to: tuple[int, int] = (224, 224)) -> dict:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize(resize_to, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    clipped_frac = float(np.mean(luma >= clip_threshold))
    return {
        "luma_p90": float(np.percentile(luma, 90.0)),
        "luma_max": float(np.max(luma)),
        "clipped_bright_pct": clipped_frac * 100.0,
    }


def evaluate_overexposure(
    df: pd.DataFrame,
    p90_threshold: float = 0.85,
    max_clipped_pct: float = 5.0,
    clip_threshold: float = 0.92,
) -> pd.DataFrame:
    path_col = "resolved_img_path" if "resolved_img_path" in df.columns else "img_224_path"
    p90s, maxs, clip_pcts = [], [], []

    for _, r in df.iterrows():
        p = Path(str(r[path_col]))
        if p.exists():
            st = compute_overexposure_stats(p, clip_threshold=clip_threshold)
            p90s.append(st["luma_p90"])
            maxs.append(st["luma_max"])
            clip_pcts.append(st["clipped_bright_pct"])
        else:
            p90s.append(np.nan)
            maxs.append(np.nan)
            clip_pcts.append(np.nan)

    out = df.copy()
    out["luma_p90"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in p90s]
    out["luma_max"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in maxs]
    out["clipped_bright_pct"] = [round(float(v), 4) if not np.isnan(v) else np.nan for v in clip_pcts]
    out["overexposure_flag"] = out["luma_p90"].notna() & (
        (out["luma_p90"] >= p90_threshold) | (out["clipped_bright_pct"] >= max_clipped_pct)
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Implement overexposure checks on visible fundus images.")
    parser.add_argument("--p90-threshold", type=float, default=0.85, help="90th-percentile luminance cutoff in [0, 1].")
    parser.add_argument("--max-clipped-pct", type=float, default=5.0, help="Max allowed percentage of near-clipped bright pixels.")
    parser.add_argument("--clip-threshold", type=float, default=0.92, help="Luminance value treated as near-clipping in [0, 1].")
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    src_candidates = [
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

    df = pd.read_csv(src_p)
    scored = evaluate_overexposure(
        df,
        p90_threshold=args.p90_threshold,
        max_clipped_pct=args.max_clipped_pct,
        clip_threshold=args.clip_threshold,
    )
    out_csv = reports_dir / "decision_engine_test_overexposure.csv"
    scored.to_csv(out_csv, index=False)

    valid_p90 = scored["luma_p90"].dropna()
    summary = {
        "source_csv": str(src_p),
        "p90_threshold": args.p90_threshold,
        "max_clipped_pct": args.max_clipped_pct,
        "clip_threshold": args.clip_threshold,
        "total_samples": int(len(scored)),
        "overexposed_count": int(scored["overexposure_flag"].sum()),
        "overexposed_pct": round(float(scored["overexposure_flag"].mean() * 100.0), 2),
        "luma_p90_min": round(float(valid_p90.min()), 6) if len(valid_p90) > 0 else None,
        "luma_p90_median": round(float(valid_p90.median()), 6) if len(valid_p90) > 0 else None,
        "luma_p90_max": round(float(valid_p90.max()), 6) if len(valid_p90) > 0 else None,
        "output_csv": str(out_csv),
    }

    out_json = reports_dir / "overexposure_check_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Overexposure Check Summary (TEST) ===")
    print(json.dumps(summary, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "luma_p90", "luma_max", "clipped_bright_pct", "overexposure_flag"] if c in scored.columns]
    print("\n=== Brightest Images by 90th-Percentile Luminance ===")
    print(scored.sort_values(by="luma_p90", ascending=False)[show_cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
