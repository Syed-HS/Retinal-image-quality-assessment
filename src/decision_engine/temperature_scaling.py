import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.decision_engine.check_confidence_calibration import compute_brier_score, compute_ece_and_bins
from src.decision_engine.generate_probabilities import resolve_image_path
from src.decision_engine.load_selected_model import load_selected_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class LogitEvalDataset(Dataset):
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


def collect_logits(model, csv_path: Path, site_tag: str, device: torch.device, batch_size: int = 32):
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    ds = LogitEvalDataset(csv_path, site_tag=site_tag, transform=eval_tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    logits_list, labels_list, idxs_list = [], [], []
    model.eval()
    with torch.no_grad():
        for xb, yb, idxs in loader:
            xb = xb.to(device)
            out = model(xb)
            logits_list.append(out.cpu())
            labels_list.append(yb)
            idxs_list.extend(idxs.numpy().tolist())

    logits_tensor = torch.cat(logits_list, dim=0)
    labels_tensor = torch.cat(labels_list, dim=0).long()
    ordered_df = ds.df.iloc[idxs_list].copy().reset_index(drop=True)
    return logits_tensor, labels_tensor, ordered_df


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor, device: torch.device) -> float:
    log_temp = torch.zeros(1, device=device, requires_grad=True)
    nll_criterion = nn.CrossEntropyLoss()
    logits_dev = val_logits.to(device)
    labels_dev = val_labels.to(device)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)

    def eval_closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = nll_criterion(logits_dev / temp, labels_dev)
        loss.backward()
        return loss

    optimizer.step(eval_closure)
    fitted_t = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).detach().cpu().item())
    return round(fitted_t, 4)


def evaluate_probs_from_logits(logits: torch.Tensor, labels: torch.Tensor, temp: float):
    scaled_probs = torch.softmax(logits / max(1e-4, temp), dim=1).numpy()
    preds = np.argmax(scaled_probs, axis=1)
    confs = np.max(scaled_probs, axis=1)
    y_true = labels.numpy()
    ece, _ = compute_ece_and_bins(y_true, preds, confs, n_bins=10)
    brier = compute_brier_score(y_true, scaled_probs)
    mean_conf = round(float(np.mean(confs)), 4)
    return scaled_probs, preds, confs, ece, brier, mean_conf


def main() -> None:
    model, model_name, site_tag, ckpt_path, device = load_selected_model()
    splits_dir = Path("data/processed/splits")
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    val_logits, val_labels, val_df = collect_logits(model, splits_dir / "val.csv", site_tag, device)
    fitted_t = fit_temperature(val_logits, val_labels, device)

    _, _, _, val_ece_raw, val_brier_raw, val_conf_raw = evaluate_probs_from_logits(val_logits, val_labels, 1.0)
    _, _, _, val_ece_ts, val_brier_ts, val_conf_ts = evaluate_probs_from_logits(val_logits, val_labels, fitted_t)

    # Apply temperature scaling only if it improves validation calibration (lower ECE or lower Brier with non-worse ECE)
    apply_ts = (val_ece_ts < val_ece_raw) or (abs(val_ece_ts - val_ece_raw) <= 0.002 and val_brier_ts < val_brier_raw)
    active_t = fitted_t if apply_ts else 1.0

    report = {
        "model": model_name,
        "simulation_set": site_tag or "default",
        "checkpoint": str(ckpt_path),
        "fitted_temperature": fitted_t,
        "temperature_scaling_applied": bool(apply_ts),
        "active_temperature": active_t,
        "val_comparison": {
            "raw_t1": {"ece_10bins": val_ece_raw, "brier_score": val_brier_raw, "mean_max_confidence": val_conf_raw},
            "fitted_t": {"temperature": fitted_t, "ece_10bins": val_ece_ts, "brier_score": val_brier_ts, "mean_max_confidence": val_conf_ts},
        },
        "splits": {},
    }

    for split_name, lg, lb, sdf in [("val", val_logits, val_labels, val_df)]:
        probs_arr, preds_arr, confs_arr, ece_act, brier_act, conf_act = evaluate_probs_from_logits(lg, lb, active_t)
        out_df = sdf.copy()
        out_df["y_pred_3c"] = preds_arr
        out_df["max_confidence"] = [round(float(c), 6) for c in confs_arr]
        out_df["temperature_used"] = active_t
        for c in range(3):
            out_df[f"prob_c{c}"] = [round(float(p), 6) for p in probs_arr[:, c]]
        out_csv = reports_dir / f"decision_engine_{split_name}_calibrated_probs.csv"
        out_df.to_csv(out_csv, index=False)
        report["splits"][split_name] = {
            "ece_10bins": ece_act,
            "brier_score": brier_act,
            "mean_max_confidence": conf_act,
            "output_csv": str(out_csv),
        }

    test_csv = splits_dir / "test.csv"
    if test_csv.exists():
        test_logits, test_labels, test_df = collect_logits(model, test_csv, site_tag, device)
        _, _, _, te_ece_raw, te_brier_raw, te_conf_raw = evaluate_probs_from_logits(test_logits, test_labels, 1.0)
        probs_te, preds_te, confs_te, te_ece_act, te_brier_act, te_conf_act = evaluate_probs_from_logits(test_logits, test_labels, active_t)

        out_te_df = test_df.copy()
        out_te_df["y_pred_3c"] = preds_te
        out_te_df["max_confidence"] = [round(float(c), 6) for c in confs_te]
        out_te_df["temperature_used"] = active_t
        for c in range(3):
            out_te_df[f"prob_c{c}"] = [round(float(p), 6) for p in probs_te[:, c]]
        out_te_csv = reports_dir / "decision_engine_test_calibrated_probs.csv"
        out_te_df.to_csv(out_te_csv, index=False)

        report["splits"]["test"] = {
            "raw_t1": {"ece_10bins": te_ece_raw, "brier_score": te_brier_raw, "mean_max_confidence": te_conf_raw},
            "active_t": {
                "temperature": active_t,
                "ece_10bins": te_ece_act,
                "brier_score": te_brier_act,
                "mean_max_confidence": te_conf_act,
            },
            "output_csv": str(out_te_csv),
        }

    out_json = reports_dir / "temperature_scaling_summary.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
