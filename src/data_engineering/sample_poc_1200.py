"""
ScanSentinel — 1,200-Image Stratified POC Sampler
================================================
Purpose:
  Samples ~1,200 images across combined quality (usable/accepted/rejected)
  and disease severity strata for reproducible Proof of Concept (POC) runs.

Checklist:
  [ ] Confirm poc_images and splits are clean before re-sampling
  [ ] Point --source-dir to the extracted dataset folder
  [ ] Verify copied_count == 1200 and inspect sampled_1200.csv
"""

import argparse
import json
import random
import shutil
from pathlib import Path
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def index_images(source_dir: Path) -> dict[str, Path]:
    file_map: dict[str, Path] = {}
    for p in source_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            file_map.setdefault(p.name.lower(), p)
            file_map.setdefault(p.stem.lower(), p)
    return file_map


def find_csv(source_dir: Path, labels_csv: Path | None) -> Path | None:
    if labels_csv:
        return labels_csv if labels_csv.exists() else None
    return next(source_dir.rglob("*.csv"), None)


def stratified_sample_1200(df: pd.DataFrame, target: int, seed: int) -> pd.DataFrame:
    id_col = next((c for c in ["image", "id_code", "filename", "file"] if c in df.columns), df.columns[0])
    q_col = next((c for c in ["quality", "qc", "accept_reject"] if c in df.columns), None)
    s_col = next((c for c in ["DR_grade", "diagnosis", "severity", "level", "label"] if c in df.columns), None)

    if q_col and s_col:
        df["_stratum"] = df[q_col].astype(str).str.strip() + "_sev" + df[s_col].astype(str).str.strip()
    elif s_col:
        df["_stratum"] = "sev" + df[s_col].astype(str).str.strip()
    elif q_col:
        df["_stratum"] = "q_" + df[q_col].astype(str).str.strip()
    else:
        df["_stratum"] = "all"

    strata = sorted(df["_stratum"].unique())
    per_stratum = max(1, target // len(strata))

    parts = []
    for st in strata:
        grp = df[df["_stratum"] == st]
        parts.append(grp.sample(n=min(len(grp), per_stratum), random_state=seed))

    sampled = pd.concat(parts, ignore_index=True)

    if len(sampled) < target:
        rem = df[~df.index.isin(sampled.index)]
        if len(rem) > 0:
            sampled = pd.concat(
                [sampled, rem.sample(n=min(target - len(sampled), len(rem)), random_state=seed)],
                ignore_index=True,
            )

    if len(sampled) > target:
        sampled = sampled.sample(n=target, random_state=seed)

    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample ~1200 images across quality and severity strata.")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--dst-dir", type=Path, default=Path("data/processed/poc_images"))
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--target", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    args.dst_dir.mkdir(parents=True, exist_ok=True)
    args.split_dir.mkdir(parents=True, exist_ok=True)

    file_map = index_images(args.source_dir)
    csv_path = find_csv(args.source_dir, args.labels_csv)

    if csv_path:
        df = pd.read_csv(csv_path)
        id_col = next((c for c in ["image", "id_code", "filename", "file"] if c in df.columns), df.columns[0])
        df["_path"] = df[id_col].astype(str).apply(
            lambda x: file_map.get(Path(x).name.lower()) or file_map.get(Path(x).stem.lower())
        )
        valid_df = df[df["_path"].notna()].copy()
        sampled = stratified_sample_1200(valid_df, args.target, args.seed)

        out_paths = []
        for _, r in sampled.iterrows():
            src_p = Path(r["_path"])
            out_p = args.dst_dir / f"{r['_stratum']}_{src_p.name}"
            shutil.copy2(src_p, out_p)
            out_paths.append(str(out_p))

        sampled["poc_path"] = out_paths
        sampled.drop(columns=["_path"], inplace=True)
        manifest_path = args.split_dir / "sampled_1200.csv"
        sampled.to_csv(manifest_path, index=False)

        summary = {
            "csv_used": str(csv_path),
            "copied_count": int(len(sampled)),
            "strata_counts": sampled["_stratum"].value_counts().to_dict(),
            "manifest": str(manifest_path),
        }
    else:
        unique_imgs = sorted({str(p): p for p in file_map.values()}.values())
        chosen = random.sample(unique_imgs, min(args.target, len(unique_imgs)))
        for p in chosen:
            shutil.copy2(p, args.dst_dir / f"{p.parent.name}_{p.name}")

        summary = {
            "csv_used": None,
            "copied_count": int(len(chosen)),
            "note": "No CSV found; sampled across available image files.",
        }

    summary_path = args.split_dir / "sample_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
