import argparse
import json
import re
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def extract_patient_id(row: pd.Series) -> str:
    raw = str(row.get("image", ""))
    stem = Path(raw).stem
    # Strip trailing stratum prefix if present (e.g., 0_sev2_10_left -> 10_left)
    m_eye = re.search(r"(\d+)_(left|right)", stem, flags=re.IGNORECASE)
    if m_eye:
        return m_eye.group(1)
    m_lead = re.match(r"^(\d+)[_-]", stem)
    if m_lead:
        return m_lead.group(1)
    return stem


def simulate_site_a(img_rgb: np.ndarray) -> np.ndarray:
    """Site A: Clean reference scanner baseline."""
    return img_rgb.copy()


def simulate_site_b(img_rgb: np.ndarray) -> np.ndarray:
    """Site B: Illumination, gamma, and contrast shift (camera/exposure variation)."""
    f = img_rgb.astype(np.float32) / 255.0
    # Slight warm tint (boost R slightly, trim B slightly) + gamma & contrast shift
    f[..., 0] = np.clip(f[..., 0] * 1.06, 0.0, 1.0)
    f[..., 1] = np.clip(f[..., 1] * 1.01, 0.0, 1.0)
    f[..., 2] = np.clip(f[..., 2] * 0.92, 0.0, 1.0)
    gamma = 1.15
    contrast = 0.90
    f = ((f - 0.5) * contrast + 0.5) ** gamma
    return np.clip(f * 255.0, 0, 255).astype(np.uint8)


def simulate_site_c(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Site C: Field/clinic scan with mild defocus blur, sensor noise, and edge falloff."""
    blurred = cv2.GaussianBlur(img_rgb, (5, 5), sigmaX=1.2)
    h, w, _ = blurred.shape
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    max_r = np.sqrt(cx**2 + cy**2)
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / max_r
    vignette = np.clip(1.0 - 0.35 * (dist**2), 0.60, 1.0)[..., None]

    noise = rng.normal(loc=0.0, scale=6.0, size=blurred.shape)
    out = blurred.astype(np.float32) * vignette + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def grouped_split_by_patient(df: pd.DataFrame, seed: int = 42):
    """Assign entire patient_id groups to train/val/test to prevent eye/patient leakage."""
    rng = np.random.default_rng(seed)
    patient_stats = (
        df.groupby("patient_id", as_index=False)
        .agg(target=("target", lambda s: int(s.mode().iloc[0])), n_imgs=("img_224_path", "count"))
    )

    train_pats, val_pats, test_pats = set(), set(), set()
    for cls, grp in patient_stats.groupby("target", sort=True):
        pats = grp["patient_id"].to_numpy()
        perm = rng.permutation(pats)
        n = len(perm)
        n_tr = max(1, int(round(n * 0.70))) if n >= 3 else max(1, n - 2) if n == 2 else 1
        n_va = max(1, int(round(n * 0.15))) if (n - n_tr) >= 2 else 0
        train_pats.update(perm[:n_tr].tolist())
        val_pats.update(perm[n_tr : n_tr + n_va].tolist())
        test_pats.update(perm[n_tr + n_va :].tolist())

    # If any patient fell into multiple sets, enforce strict priority: train -> val -> test
    val_pats -= train_pats
    test_pats -= (train_pats | val_pats)

    def assign_split(pid: str) -> str:
        if pid in train_pats:
            return "train"
        if pid in val_pats:
            return "val"
        return "test"

    out = df.copy()
    out["split"] = out["patient_id"].apply(assign_split)
    return out


def main():
    parser = argparse.ArgumentParser(description="Leak-free patient split + Site A/B/C simulation + visualization.")
    parser.add_argument("--audit-csv", type=Path, default=Path("reports/poc_metadata_audit.csv"))
    parser.add_argument("--fallback-csv", type=Path, default=Path("data/processed/splits/sampled_1200.csv"))
    parser.add_argument("--poc224-dir", type=Path, default=Path("data/processed/poc_224"))
    parser.add_argument("--sites-dir", type=Path, default=Path("data/processed/sites"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    site_a_dir = args.sites_dir / "site_a"
    site_b_dir = args.sites_dir / "site_b"
    site_c_dir = args.sites_dir / "site_c"
    for d in [site_a_dir, site_b_dir, site_c_dir, args.splits_dir, args.reports_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if args.audit_csv.exists():
        df = pd.read_csv(args.audit_csv)
        df = df[df["exists"] & (df["format"] != "CORRUPT")].drop_duplicates(subset=["md5"], keep="first").copy()
        df["target"] = df["label"].astype(int)
        df["img_224_path"] = df["resized_224_path"].astype(str)
    else:
        df = pd.read_csv(args.fallback_csv)
        df["target"] = df["level"].astype(int)
        df["img_224_path"] = df["poc_path"].astype(str)

    df["patient_id"] = df.apply(extract_patient_id, axis=1)

    site_a_paths, site_b_paths, site_c_paths = [], [], []
    vis_samples = []

    for idx, row in df.iterrows():
        src_p = Path(str(row["img_224_path"]))
        if not src_p.exists():
            cand = args.poc224_dir / f"{Path(str(row.get('image', src_p.stem))).stem}_224.png"
            if cand.exists():
                src_p = cand

        bgr = cv2.imread(str(src_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (224, 224):
            rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)

        a_img = simulate_site_a(rgb)
        b_img = simulate_site_b(rgb)
        c_img = simulate_site_c(rgb, rng)

        fname = f"{src_p.stem}.png"
        p_a = site_a_dir / fname
        p_b = site_b_dir / fname
        p_c = site_c_dir / fname

        cv2.imwrite(str(p_a), cv2.cvtColor(a_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(p_b), cv2.cvtColor(b_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(p_c), cv2.cvtColor(c_img, cv2.COLOR_RGB2BGR))

        site_a_paths.append(str(p_a))
        site_b_paths.append(str(p_b))
        site_c_paths.append(str(p_c))

        if len(vis_samples) < 5:
            vis_samples.append((int(row["target"]), rgb, a_img, b_img, c_img))

    df = df.iloc[: len(site_a_paths)].copy()
    df["img_224_path"] = site_a_paths
    df["site_a_path"] = site_a_paths
    df["site_b_path"] = site_b_paths
    df["site_c_path"] = site_c_paths

    split_df = grouped_split_by_patient(df, seed=args.seed)

    train_df = split_df[split_df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)

    train_df.to_csv(args.splits_dir / "train.csv", index=False)
    val_df.to_csv(args.splits_dir / "val.csv", index=False)
    test_df.to_csv(args.splits_dir / "test.csv", index=False)

    p_tr = set(train_df["patient_id"])
    p_va = set(val_df["patient_id"])
    p_te = set(test_df["patient_id"])

    # Visualize simulated images grid (Original | Site A | Site B | Site C)
    n_rows = max(1, len(vis_samples))
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["Original (224x224)", "Site A (Ref)", "Site B (Illum/Contrast)", "Site C (Blur/Noise)"]
    for r_i, (cls_lbl, orig_i, a_i, b_i, c_i) in enumerate(vis_samples):
        imgs_row = [orig_i, a_i, b_i, c_i]
        for c_i_idx, im_arr in enumerate(imgs_row):
            axes[r_i, c_i_idx].imshow(im_arr)
            axes[r_i, c_i_idx].axis("off")
            if r_i == 0:
                axes[r_i, c_i_idx].set_title(col_titles[c_i_idx], fontsize=10, fontweight="bold")
        axes[r_i, 0].set_ylabel(f"Class {cls_lbl}", fontsize=10)

    plt.tight_layout()
    grid_path = args.reports_dir / "site_simulations_grid.png"
    plt.savefig(grid_path, dpi=150)
    plt.close(fig)

    summary = {
        "total_images": len(split_df),
        "unique_patients": int(split_df["patient_id"].nunique()),
        "split_counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "patient_leakage": {
            "train_val": len(p_tr & p_va),
            "train_test": len(p_tr & p_te),
            "val_test": len(p_va & p_te),
        },
        "site_counts": {
            "site_a": len(list(site_a_dir.glob("*.png"))),
            "site_b": len(list(site_b_dir.glob("*.png"))),
            "site_c": len(list(site_c_dir.glob("*.png"))),
        },
        "visualization_path": str(grid_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
