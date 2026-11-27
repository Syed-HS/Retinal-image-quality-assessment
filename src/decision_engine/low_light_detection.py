import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def compute_luminance_stats(img_path: Path, resize_to: tuple[int, int] = (224, 224)) -> dict:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize(resize_to, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    # ITU-R BT.601 luma on visible RGB channels
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return {
        "luma_mean": float(np.mean(luma)),
        "luma_median": float(np.median(luma)),
        "luma_p10": float(np.percentile(luma, 10.0)),
    }


def evaluate_low_light(
    df: pd.DataFrame,
    luma_threshold: float = 0.20,
    p10_threshold: float = 0.05,
) -> pd.DataFrame:
    path_col = "resolved_img_path" if "resolved_img_path" in df.columns else "img_224_path"
    means, meds, p10s = [], [], []

    for _, r in df.iterrows():
        p = Path(str(r[path_col]))
        if p.exists():
            st = compute_luminance_stats(p)
            means.append(st["luma_mean"])
            meds.append(st["luma_median"])
            p10s.append(st["luma_p10"])
        else:
            means.append(np.nan)
            meds.append(np.nan)
            p10s.append(np.nan)

    out = df.copy()
    out["luma_mean"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in means]
    out["luma_median"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in meds]
    out["luma_p10"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in p10s]
    out["low_light_threshold"] = round(float(luma_threshold), 6)
    out["low_light_flag"] = out["luma_mean"].notna() & (
        (out["luma_mean"] < luma_threshold) | (out["luma_p10"] < p10_threshold)
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Implement low-light detection on visible fundus images.")
    parser.add_argument("--luma-threshold", type=float, default=0.20, help="Minimum mean luminance in [0, 1].")
    parser.add_argument("--p10-threshold", type=float, default=0.05, help="Minimum 10th-percentile luminance in [0, 1].")
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    src_candidates = [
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
    scored = evaluate_low_light(df, luma_threshold=args.luma_threshold, p10_threshold=args.p10_threshold)
    out_csv = reports_dir / "decision_engine_test_low_light.csv"
    scored.to_csv(out_csv, index=False)

    valid = scored["luma_mean"].dropna()
    summary = {
        "source_csv": str(src_p),
        "luma_threshold": args.luma_threshold,
        "p10_threshold": args.p10_threshold,
        "total_samples": int(len(scored)),
        "low_light_count": int(scored["low_light_flag"].sum()),
        "low_light_pct": round(float(scored["low_light_flag"].mean() * 100.0), 2),
        "luma_mean_min": round(float(valid.min()), 6) if len(valid) > 0 else None,
        "luma_mean_median": round(float(valid.median()), 6) if len(valid) > 0 else None,
        "luma_mean_max": round(float(valid.max()), 6) if len(valid) > 0 else None,
        "output_csv": str(out_csv),
    }

    out_json = reports_dir / "low_light_detection_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Low-Light Detection Summary (TEST) ===")
    print(json.dumps(summary, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "luma_mean", "luma_median", "luma_p10", "low_light_flag"] if c in scored.columns]
    print("\n=== Darkest Images by Mean Luminance ===")
    print(scored.sort_values(by="luma_mean", ascending=True)[show_cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
