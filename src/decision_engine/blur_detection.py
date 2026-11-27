import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def compute_laplacian_variance(img_path: Path, resize_to: tuple[int, int] = (224, 224)) -> float:
    with Image.open(img_path) as im:
        gray = im.convert("L").resize(resize_to, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float64) / 255.0
    # Discrete 3x3 Laplacian filter on interior pixels
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


def evaluate_blur(
    df: pd.DataFrame,
    blur_threshold: float | None = None,
    percentile_cutoff: float = 15.0,
) -> tuple[pd.DataFrame, float]:
    path_col = "resolved_img_path" if "resolved_img_path" in df.columns else "img_224_path"
    variances = []
    for _, r in df.iterrows():
        p = Path(str(r[path_col]))
        if p.exists():
            variances.append(compute_laplacian_variance(p))
        else:
            variances.append(np.nan)

    out = df.copy()
    out["laplacian_var"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in variances]

    valid_vals = out["laplacian_var"].dropna().to_numpy()
    if blur_threshold is None:
        thresh = float(np.percentile(valid_vals, percentile_cutoff)) if len(valid_vals) > 0 else 0.0
    else:
        thresh = float(blur_threshold)

    out["blur_threshold"] = round(thresh, 6)
    out["blur_flag"] = out["laplacian_var"].notna() & (out["laplacian_var"] < thresh)
    return out, round(thresh, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Implement Laplacian-variance blur detection on visible fundus images.")
    parser.add_argument("--blur-threshold", type=float, default=None, help="Explicit Laplacian variance cutoff; if omitted, uses percentile.")
    parser.add_argument("--percentile", type=float, default=15.0, help="Lower percentile cutoff when --blur-threshold is not set.")
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    src_candidates = [
        reports_dir / "decision_engine_test_uncertainty.csv",
        reports_dir / "decision_engine_test_calibrated_probs.csv",
        reports_dir / "decision_engine_test_probs.csv",
    ]
    src_p = next((p for p in src_candidates if p.exists()), None)
    if src_p is None:
        print("Missing test probability/uncertainty CSV in reports/. Run earlier steps first.")
        return

    df = pd.read_csv(src_p)
    scored, thresh = evaluate_blur(df, blur_threshold=args.blur_threshold, percentile_cutoff=args.percentile)
    out_csv = reports_dir / "decision_engine_test_blur.csv"
    scored.to_csv(out_csv, index=False)

    valid = scored["laplacian_var"].dropna()
    summary = {
        "source_csv": str(src_p),
        "blur_threshold_laplacian_var": thresh,
        "threshold_mode": "explicit" if args.blur_threshold is not None else f"percentile_{args.percentile}",
        "total_samples": int(len(scored)),
        "blurry_count": int(scored["blur_flag"].sum()),
        "blurry_pct": round(float(scored["blur_flag"].mean() * 100.0), 2),
        "laplacian_var_min": round(float(valid.min()), 6) if len(valid) > 0 else None,
        "laplacian_var_median": round(float(valid.median()), 6) if len(valid) > 0 else None,
        "laplacian_var_max": round(float(valid.max()), 6) if len(valid) > 0 else None,
        "output_csv": str(out_csv),
    }

    out_json = reports_dir / "blur_detection_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Blur Detection Summary (TEST) ===")
    print(json.dumps(summary, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "laplacian_var", "blur_threshold", "blur_flag"] if c in scored.columns]
    print("\n=== Lowest-Sharpness (Most Blurry) Samples ===")
    print(scored.sort_values(by="laplacian_var", ascending=True)[show_cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
