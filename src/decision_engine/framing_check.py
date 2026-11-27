import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image


def compute_framing_stats(img_path: Path, fg_thresh: float = 0.06, resize_to: tuple[int, int] = (224, 224)) -> dict:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB").resize(resize_to, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    fg_mask = luma > fg_thresh
    h, w = luma.shape
    total_px = float(h * w)
    fg_count = int(np.sum(fg_mask))

    if fg_count == 0:
        return {
            "fg_area_ratio": 0.0,
            "centroid_offset": 1.0,
            "border_clip_ratio": 1.0,
        }

    ys, xs = np.where(fg_mask)
    cy = float(np.mean(ys)) / float(h - 1)
    cx = float(np.mean(xs)) / float(w - 1)
    # Normalized Euclidean distance from center (0.5, 0.5); max corner distance ~ 0.7071
    dist = np.hypot(cx - 0.5, cy - 0.5) / 0.70710678

    border_mask = np.zeros_like(fg_mask, dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border_fg = int(np.sum(fg_mask & border_mask))
    border_total = int(np.sum(border_mask))
    border_clip_ratio = float(border_fg / max(1, border_total))

    return {
        "fg_area_ratio": float(fg_count / total_px),
        "centroid_offset": float(min(1.0, dist)),
        "border_clip_ratio": float(border_clip_ratio),
    }


def evaluate_framing(
    df: pd.DataFrame,
    min_fg_ratio: float = 0.25,
    max_fg_ratio: float = 0.98,
    max_centroid_offset: float = 0.18,
    max_border_clip: float = 0.20,
    fg_thresh: float = 0.06,
) -> pd.DataFrame:
    path_col = "resolved_img_path" if "resolved_img_path" in df.columns else "img_224_path"
    fg_ratios, offsets, clips, reasons = [], [], [], []

    for _, r in df.iterrows():
        p = Path(str(r[path_col]))
        if p.exists():
            st = compute_framing_stats(p, fg_thresh=fg_thresh)
            fg_r = st["fg_area_ratio"]
            off_d = st["centroid_offset"]
            clp_r = st["border_clip_ratio"]
            fg_ratios.append(fg_r)
            offsets.append(off_d)
            clips.append(clp_r)

            r_list = []
            if fg_r < min_fg_ratio or fg_r > max_fg_ratio:
                r_list.append("FIELD_SIZE")
            if off_d > max_centroid_offset:
                r_list.append("OFF_CENTER")
            if clp_r > max_border_clip:
                r_list.append("BORDER_CLIP")
            reasons.append("|".join(r_list) if r_list else "OK")
        else:
            fg_ratios.append(np.nan)
            offsets.append(np.nan)
            clips.append(np.nan)
            reasons.append("MISSING_FILE")

    out = df.copy()
    out["fg_area_ratio"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in fg_ratios]
    out["centroid_offset"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in offsets]
    out["border_clip_ratio"] = [round(float(v), 6) if not np.isnan(v) else np.nan for v in clips]
    out["framing_reason"] = reasons
    out["framing_flag"] = out["framing_reason"].apply(lambda x: x not in ("OK", "MISSING_FILE"))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Implement framing checks on visible fundus images.")
    parser.add_argument("--min-fg-ratio", type=float, default=0.25)
    parser.add_argument("--max-fg-ratio", type=float, default=0.98)
    parser.add_argument("--max-centroid-offset", type=float, default=0.18)
    parser.add_argument("--max-border-clip", type=float, default=0.20)
    parser.add_argument("--fg-thresh", type=float, default=0.06)
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    src_candidates = [
        reports_dir / "decision_engine_test_overexposure.csv",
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
    scored = evaluate_framing(
        df,
        min_fg_ratio=args.min_fg_ratio,
        max_fg_ratio=args.max_fg_ratio,
        max_centroid_offset=args.max_centroid_offset,
        max_border_clip=args.max_border_clip,
        fg_thresh=args.fg_thresh,
    )
    out_csv = reports_dir / "decision_engine_test_framing.csv"
    scored.to_csv(out_csv, index=False)

    valid_fg = scored["fg_area_ratio"].dropna()
    valid_off = scored["centroid_offset"].dropna()
    summary = {
        "source_csv": str(src_p),
        "min_fg_ratio": args.min_fg_ratio,
        "max_fg_ratio": args.max_fg_ratio,
        "max_centroid_offset": args.max_centroid_offset,
        "max_border_clip": args.max_border_clip,
        "total_samples": int(len(scored)),
        "poor_framing_count": int(scored["framing_flag"].sum()),
        "poor_framing_pct": round(float(scored["framing_flag"].mean() * 100.0), 2),
        "fg_area_ratio_median": round(float(valid_fg.median()), 6) if len(valid_fg) > 0 else None,
        "centroid_offset_median": round(float(valid_off.median()), 6) if len(valid_off) > 0 else None,
        "output_csv": str(out_csv),
    }

    out_json = reports_dir / "framing_check_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Framing Check Summary (TEST) ===")
    print(json.dumps(summary, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "fg_area_ratio", "centroid_offset", "border_clip_ratio", "framing_reason", "framing_flag"] if c in scored.columns]
    flagged = scored[scored["framing_flag"]]
    if len(flagged) > 0:
        print("\n=== Flagged Framing Cases ===")
        print(flagged[show_cols].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
