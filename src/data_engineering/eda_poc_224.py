"""
ScanSentinel — 1,200-Image POC EDA, 224x224 Prep & Exploration Report
=====================================================================
Runs full exploratory data analysis on the 1,200-image POC subset,
prepares 224x224 images, detects missing labels/files and duplicates,
generates a class distribution chart, and writes reports/eda_report.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ahash(img: Image.Image, hash_size: int = 8) -> str:
    small = img.convert("L").resize((hash_size, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.float32)
    bits = (arr >= arr.mean()).flatten()
    return "".join("1" if b else "0" for b in bits)


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA and 224x224 prep for 1200-image POC.")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/splits/sampled_1200.csv"))
    parser.add_argument("--resized-dir", type=Path, default=Path("data/processed/poc_224"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()

    args.resized_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.manifest)
    path_col = "poc_path" if "poc_path" in df.columns else "image"
    label_col = "level" if "level" in df.columns else ("_stratum" if "_stratum" in df.columns else df.columns[-1])
    stratum_col = "_stratum" if "_stratum" in df.columns else label_col

    missing_labels = int(df[label_col].isna().sum() + (df[label_col].astype(str).str.strip() == "").sum())

    records = []
    missing_files = 0
    corrupt_files = 0

    for idx, row in df.iterrows():
        raw_p = Path(str(row[path_col]))
        if not raw_p.exists() and Path("data/processed/poc_images", raw_p.name).exists():
            raw_p = Path("data/processed/poc_images", raw_p.name)

        if not raw_p.exists():
            missing_files += 1
            records.append({
                "row_idx": idx,
                "image": row.get("image", raw_p.name),
                "label": row[label_col],
                "stratum": row[stratum_col],
                "exists": False,
                "format": None,
                "width": None,
                "height": None,
                "mode": None,
                "md5": None,
                "ahash": None,
                "resized_224_path": None,
            })
            continue

        try:
            with Image.open(raw_p) as im:
                fmt = im.format or raw_p.suffix.lstrip(".").upper()
                w, h = im.size
                mode = im.mode
                ah = compute_ahash(im)
                resized_out = args.resized_dir / f"{raw_p.stem}_224.png"
                im_224 = im.convert("RGB").resize((args.size, args.size), Image.Resampling.BILINEAR)
                im_224.save(resized_out, format="PNG")
        except Exception:
            corrupt_files += 1
            records.append({
                "row_idx": idx,
                "image": row.get("image", raw_p.name),
                "label": row[label_col],
                "stratum": row[stratum_col],
                "exists": True,
                "format": "CORRUPT",
                "width": None,
                "height": None,
                "mode": None,
                "md5": None,
                "ahash": None,
                "resized_224_path": None,
            })
            continue

        md5_val = compute_md5(raw_p)
        records.append({
            "row_idx": idx,
            "image": row.get("image", raw_p.name),
            "label": row[label_col],
            "stratum": row[stratum_col],
            "exists": True,
            "format": fmt,
            "width": w,
            "height": h,
            "mode": mode,
            "md5": md5_val,
            "ahash": ah,
            "resized_224_path": str(resized_out),
        })

    meta_df = pd.DataFrame(records)
    valid_meta = meta_df[meta_df["exists"] & (meta_df["format"] != "CORRUPT")].copy()

    class_counts = meta_df["label"].astype(str).value_counts().sort_index().to_dict()
    stratum_counts = meta_df["stratum"].astype(str).value_counts().sort_index().to_dict()
    format_counts = valid_meta["format"].astype(str).value_counts().to_dict()
    dim_counts = (
        valid_meta.assign(dim=valid_meta["width"].astype(str) + "x" + valid_meta["height"].astype(str))["dim"]
        .value_counts()
        .to_dict()
    )

    exact_dup_rows = int(valid_meta.duplicated(subset=["md5"], keep="first").sum())
    perceptual_dup_rows = int(valid_meta.duplicated(subset=["ahash"], keep="first").sum())

    # Save distribution chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(list(class_counts.keys()), list(class_counts.values()), color="#4C72B0")
    axes[0].set_title(f"Images per Class ({label_col})")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Image Count")
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].bar(list(stratum_counts.keys()), list(stratum_counts.values()), color="#55A868")
    axes[1].set_title("Images per Stratum")
    axes[1].set_xlabel("Stratum")
    axes[1].set_ylabel("Image Count")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    chart_path = args.reports_dir / "class_distribution.png"
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)

    # Save metadata CSV & JSON summary
    meta_csv_path = args.reports_dir / "poc_metadata_audit.csv"
    meta_df.to_csv(meta_csv_path, index=False)

    summary = {
        "manifest_rows": int(len(df)),
        "valid_images": int(len(valid_meta)),
        "target_size": f"{args.size}x{args.size}",
        "missing_labels": missing_labels,
        "missing_files": missing_files,
        "corrupt_files": corrupt_files,
        "exact_duplicate_images_md5": exact_dup_rows,
        "perceptual_duplicate_images_ahash": perceptual_dup_rows,
        "class_counts": class_counts,
        "stratum_counts": stratum_counts,
        "format_counts": format_counts,
        "dimension_counts": dim_counts,
        "chart_path": str(chart_path),
        "metadata_csv": str(meta_csv_path),
    }

    summary_json_path = args.reports_dir / "eda_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Markdown EDA report
    report_lines = [
        "# ScanSentinel POC Data Exploration Report",
        "",
        "## 1. Overview & Integrity Checks",
        f"- **Total manifest rows:** {summary['manifest_rows']}",
        f"- **Valid readable images:** {summary['valid_images']}",
        f"- **Standardized POC resolution:** {summary['target_size']} (saved in {args.resized_dir})",
        f"- **Missing labels:** {missing_labels}",
        f"- **Missing image files:** {missing_files}",
        f"- **Corrupt image files:** {corrupt_files}",
        f"- **Exact duplicate images (MD5):** {exact_dup_rows}",
        f"- **Near/perceptual duplicate images (aHash):** {perceptual_dup_rows}",
        "",
        "## 2. Class Distribution (" + label_col + ")",
        "| Class | Image Count |",
        "| --- | --- |",
    ]
    for k, v in class_counts.items():
        report_lines.append(f"| {k} | {v} |")

    report_lines += [
        "",
        "## 3. Stratum Distribution (" + stratum_col + ")",
        "| Stratum | Image Count |",
        "| --- | --- |",
    ]
    for k, v in stratum_counts.items():
        report_lines.append(f"| {k} | {v} |")

    report_lines += [
        "",
        "## 4. Image Formats & Original Dimensions",
        "- **Formats:** " + ", ".join(f"{k}: {v}" for k, v in format_counts.items()),
        "- **Original dimensions (W×H):** " + ", ".join(f"{k}: {v}" for k, v in dim_counts.items()),
        "",
        "## 5. Artifacts Generated",
        f"- Distribution chart: {chart_path}",
        f"- Metadata audit table: {meta_csv_path}",
        f"- JSON summary: {summary_json_path}",
    ]

    report_path = args.reports_dir / "eda_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
