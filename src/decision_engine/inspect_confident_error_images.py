import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import pandas as pd


def resolve_existing_image(row: pd.Series) -> Path | None:
    for col in ["resolved_img_path", "img_224_path", "image"]:
        if col in row and pd.notna(row[col]):
            raw = str(row[col]).strip()
            p = Path(raw)
            if p.exists():
                return p.resolve()
            for base in [
                Path("."),
                Path("data/processed"),
                Path("data/processed/poc_224"),
                Path("data/processed/sites/site_a"),
                Path("data/processed/sites/site_b"),
                Path("data/processed/sites/site_c"),
            ]:
                cand = base / raw
                if cand.exists():
                    return cand.resolve()
                cand_name = base / Path(raw).name
                if cand_name.exists():
                    return cand_name.resolve()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Locate, copy, and optionally open top confident error images.")
    parser.add_argument("--top-n", type=int, default=6, help="Number of highest-confidence error images to stage/open.")
    parser.add_argument("--open-top", action="store_true", help="Open staged top-N images in default Windows image viewer.")
    args = parser.parse_args()

    reports_dir = Path("reports")
    conf_csv = reports_dir / "confident_incorrect_predictions.csv"
    triage_csv = reports_dir / "decision_engine_test_triaged.csv"

    if conf_csv.exists():
        df = pd.read_csv(conf_csv).copy()
    elif triage_csv.exists():
        t_df = pd.read_csv(triage_csv).copy()
        df = t_df[t_df["y_true_3c"].astype(int) != t_df["y_pred_3c"].astype(int)].sort_values(
            by="max_confidence", ascending=False
        )
    else:
        print("No confident error or triaged CSV found in reports/. Run Steps 16-17 first.")
        return

    if len(df) == 0:
        print("No incorrect predictions found to inspect.")
        return

    audit_dir = reports_dir / "error_image_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    resolved_records = []
    for idx, (_, row) in enumerate(df.head(args.top_n).iterrows(), start=1):
        img_p = resolve_existing_image(row)
        conf = float(row.get("max_confidence", 0.0))
        y_true = int(row.get("y_true_3c", -1))
        y_pred = int(row.get("y_pred_3c", -1))
        action = str(row.get("final_triage_decision", row.get("reason_suggested_action", "N/A")))
        code = str(row.get("primary_reason_code", "N/A"))

        staged_path = None
        if img_p is not None and img_p.exists():
            ext = img_p.suffix if img_p.suffix else ".png"
            clean_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in img_p.stem)[:40]
            staged_name = f"rank{idx:02d}_conf{conf:.4f}_t{y_true}_p{y_pred}_{clean_stem}{ext}"
            staged_path = (audit_dir / staged_name).resolve()
            shutil.copy2(img_p, staged_path)

        resolved_records.append({
            "rank": idx,
            "image_col": str(row.get("image", "")),
            "resolved_path": str(img_p) if img_p else "NOT_FOUND",
            "staged_path": str(staged_path) if staged_path else "NOT_STAGED",
            "y_true_3c": y_true,
            "y_pred_3c": y_pred,
            "max_confidence": round(conf, 6),
            "primary_reason_code": code,
            "triage_decision": action,
        })

    manifest_p = audit_dir / "error_image_audit_manifest.json"
    manifest_p.write_text(json.dumps(resolved_records, indent=2), encoding="utf-8")

    print(f"=== Top {len(resolved_records)} Confident Incorrect Images ===")
    print(pd.DataFrame(resolved_records)[["rank", "y_true_3c", "y_pred_3c", "max_confidence", "primary_reason_code", "triage_decision", "staged_path"]].to_string(index=False))
    print(f"\nManifest saved to: {manifest_p}")

    if args.open_top:
        opened = 0
        for rec in resolved_records:
            sp = rec["staged_path"]
            if sp != "NOT_STAGED" and Path(sp).exists():
                if os.name == "nt":
                    subprocess.Popen(["cmd", "/c", "start", "", sp], shell=False)
                opened += 1
        print(f"Opened {opened} staged image(s) in default viewer.")


if __name__ == "__main__":
    main()
