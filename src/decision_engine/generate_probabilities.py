import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.decision_engine.load_selected_model import load_selected_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_image_path(row: pd.Series, site_tag: str) -> Path:
    site_col = f"{site_tag}_path" if site_tag else ""
    if site_col and site_col in row and pd.notna(row[site_col]):
        p = Path(str(row[site_col]))
        if p.exists():
            return p
    if site_tag:
        base_ref = row.get("img_224_path", row.get("image", ""))
        stem = Path(str(base_ref)).stem
        site_dir = Path("data/processed/sites") / site_tag / f"{stem}.png"
        if site_dir.exists():
            return site_dir
    return Path(str(row["img_224_path"]))


class EvalProbDataset(Dataset):
    def __init__(self, csv_path: Path, site_tag: str, transform, reject_class: int = 2):
        self.df = pd.read_csv(csv_path).copy()
        self.site_tag = site_tag
        self.transform = transform
        if "label_3class" in self.df.columns:
            self.df["y_true_3c"] = self.df["label_3class"].astype(int)
        else:
            self.df["y_true_3c"] = self.df["target"].astype(int)
        if "is_reject" in self.df.columns and self.df["is_reject"].astype(int).max() == 1:
            self.df["y_true_3c"] = np.where(self.df["is_reject"].astype(int) == 1, reject_class, self.df["y_true_3c"])
        self.df["resolved_img_path"] = self.df.apply(lambda r: str(resolve_image_path(r, site_tag)), axis=1)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        with Image.open(Path(str(row["resolved_img_path"]))) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row["y_true_3c"]), idx


def predict_split(model, csv_path: Path, site_tag: str, device: torch.device, batch_size: int = 32) -> pd.DataFrame:
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    ds = EvalProbDataset(csv_path, site_tag=site_tag, transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    all_probs = []
    all_preds = []
    all_confs = []
    all_indices = []

    model.eval()
    with torch.no_grad():
        for xb, _, idxs in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            confs = np.max(probs, axis=1)

            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_confs.extend(confs.tolist())
            all_indices.extend(idxs.numpy().tolist())

    probs_arr = np.vstack(all_probs)
    out = ds.df.iloc[all_indices].copy().reset_index(drop=True)
    out["y_pred_3c"] = all_preds
    out["max_confidence"] = [round(float(c), 6) for c in all_confs]
    for c in range(3):
        out[f"prob_c{c}"] = [round(float(p), 6) for p in probs_arr[:, c]]
    return out


def main() -> None:
    model, model_name, site_tag, ckpt_path, device = load_selected_model()
    splits_dir = Path("data/processed/splits")
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = {"model": model_name, "simulation_set": site_tag or "default", "checkpoint": str(ckpt_path), "splits": {}}

    for split_name in ["val", "test"]:
        csv_p = splits_dir / f"{split_name}.csv"
        if not csv_p.exists():
            continue
        pred_df = predict_split(model, csv_p, site_tag=site_tag, device=device, batch_size=32)
        out_p = reports_dir / f"decision_engine_{split_name}_probs.csv"
        pred_df.to_csv(out_p, index=False)

        prob_sum = pred_df[["prob_c0", "prob_c1", "prob_c2"]].sum(axis=1)
        pred_counts = pred_df["y_pred_3c"].value_counts().sort_index().to_dict()
        true_counts = pred_df["y_true_3c"].value_counts().sort_index().to_dict()

        split_stats = {
            "samples": int(len(pred_df)),
            "output_csv": str(out_p),
            "prob_sum_min": round(float(prob_sum.min()), 6),
            "prob_sum_max": round(float(prob_sum.max()), 6),
            "mean_max_confidence": round(float(pred_df["max_confidence"].mean()), 4),
            "nan_count": int(pred_df[["prob_c0", "prob_c1", "prob_c2", "max_confidence"]].isna().sum().sum()),
            "true_3c_counts": {str(k): int(v) for k, v in true_counts.items()},
            "pred_3c_counts": {str(k): int(v) for k, v in pred_counts.items()},
        }
        summary["splits"][split_name] = split_stats
        print(f"\n=== {split_name.upper()} Probability Summary ===")
        print(json.dumps(split_stats, indent=2))
        show_cols = [c for c in ["image", "patient_id", "y_true_3c", "y_pred_3c", "prob_c0", "prob_c1", "prob_c2", "max_confidence"] if c in pred_df.columns]
        print(pred_df[show_cols].head(5).to_string(index=False))

    (reports_dir / "decision_engine_probs_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
