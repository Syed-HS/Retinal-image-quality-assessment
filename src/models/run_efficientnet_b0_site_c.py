import argparse
import json
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_site_c_path(row: pd.Series, site_dir: Path = Path("data/processed/sites/site_c")) -> Path:
    if "site_c_path" in row and pd.notna(row["site_c_path"]):
        p = Path(str(row["site_c_path"]))
        if p.exists():
            return p
    base_ref = row.get("img_224_path", row.get("image", ""))
    stem = Path(str(base_ref)).stem
    return site_dir / f"{stem}.png"


class SiteCFundusDataset(Dataset):
    def __init__(self, csv_path: Path, transform=None, reject_class: int = 2):
        self.df = pd.read_csv(csv_path).copy()
        self.transform = transform
        self.reject_class = reject_class
        if "label_3class" in self.df.columns:
            self.df["y_3c"] = self.df["label_3class"].astype(int)
        else:
            self.df["y_3c"] = self.df["target"].astype(int)
        if "is_reject" in self.df.columns and self.df["is_reject"].astype(int).max() == 1:
            self.df["y_3c"] = np.where(self.df["is_reject"].astype(int) == 1, reject_class, self.df["y_3c"])
        self.df["site_c_resolved"] = self.df.apply(resolve_site_c_path, axis=1).astype(str)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = Path(str(row["site_c_resolved"]))
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row["y_3c"])


def build_efficientnet_b0_3class(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone EfficientNet-B0 pipeline on Simulation Set C (site_c).")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--reject-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running EfficientNet-B0 (Simulation Set C) on device:", device)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    splits_dir = Path("data/processed/splits")
    pin = torch.cuda.is_available()
    train_ds = SiteCFundusDataset(splits_dir / "train.csv", transform=train_tf, reject_class=args.reject_class)
    val_ds = SiteCFundusDataset(splits_dir / "val.csv", transform=eval_tf, reject_class=args.reject_class)
    test_ds = SiteCFundusDataset(splits_dir / "test.csv", transform=eval_tf, reject_class=args.reject_class)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin)

    model = build_efficientnet_b0_3class(num_classes=3, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    ckpt_dir = Path("checkpoints")
    reports_dir = Path("reports")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / "efficientnet_b0_site_c_3class_best.pt"
    best_val_loss = float("inf")
    loss_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_sum, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            bs = xb.size(0)
            tr_sum += float(loss.item()) * bs
            tr_n += bs
        train_loss = tr_sum / max(1, tr_n)

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                bs = xb.size(0)
                va_sum += float(loss.item()) * bs
                va_n += bs
        val_loss = va_sum / max(1, va_n)

        saved = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model": "efficientnet_b0",
                    "simulation_set": "site_c",
                    "num_classes": 3,
                    "val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            saved = True

        loss_rows.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "best_saved": saved,
        })
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | saved_best: {saved}")

    loss_csv = reports_dir / "efficientnet_b0_site_c_loss_history.csv"
    pd.DataFrame(loss_rows).to_csv(loss_csv, index=False)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        warm_x, _ = next(iter(test_loader))
        _ = model(warm_x.to(device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    y_true, y_pred, y_probs = [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            y_true.extend(yb.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_probs.extend(probs.cpu().numpy().tolist())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    n_test = max(1, len(y_true))
    ms_per_img = (elapsed * 1000.0) / n_test

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    labels = [0, 1, 2]
    _, r_cls, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    reject_recall = float(r_cls[args.reject_class]) if 0 <= args.reject_class < len(r_cls) else 0.0

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_png = reports_dir / "efficientnet_b0_site_c_confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1", f"Class {args.reject_class} (Reject)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title("EfficientNet-B0 (Simulation Set C) Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_png, dpi=150)
    plt.close(fig)

    pred_df = test_ds.df.copy()
    pred_df["y_true"] = y_true
    pred_df["y_pred"] = y_pred
    for c in labels:
        pred_df[f"prob_c{c}"] = [round(float(p[c]), 6) for p in y_probs]
    preds_csv = reports_dir / "efficientnet_b0_site_c_test_predictions.csv"
    pred_df.to_csv(preds_csv, index=False)

    fail_df = pred_df[pred_df["y_true"] != pred_df["y_pred"]].copy()
    if len(fail_df) > 0:
        fail_df["pred_conf"] = fail_df.apply(lambda r: float(r[f"prob_c{int(r['y_pred'])}"]), axis=1)
        fail_df = fail_df.sort_values(by="pred_conf", ascending=False)
    fail_csv = reports_dir / "efficientnet_b0_site_c_failure_cases.csv"
    fail_df.to_csv(fail_csv, index=False)

    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024)
    results = {
        "model": "efficientnet_b0",
        "simulation_set": "site_c",
        "best_val_loss": round(float(best_val_loss), 4),
        "final_train_loss": round(float(loss_rows[-1]["train_loss"]), 4),
        "test_accuracy": round(acc, 4),
        "macro_precision": round(prec_macro, 4),
        "macro_recall": round(rec_macro, 4),
        "macro_f1": round(f1_macro, 4),
        "reject_class_id": args.reject_class,
        "reject_class_recall": round(reject_recall, 4),
        "inference_ms_per_image": round(ms_per_img, 3),
        "model_size_mb": round(model_size_mb, 2),
        "failure_cases_count": int(len(fail_df)),
        "confusion_matrix": cm.tolist(),
        "checkpoint_path": str(ckpt_path),
        "loss_history_csv": str(loss_csv),
        "confusion_matrix_png": str(cm_png),
        "failure_cases_csv": str(fail_csv),
    }

    res_json = reports_dir / "efficientnet_b0_site_c_experiment_results.json"
    res_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    res_csv = reports_dir / "efficientnet_b0_site_c_experiment_summary.csv"
    pd.DataFrame([{k: v for k, v in results.items() if k != "confusion_matrix"}]).to_csv(res_csv, index=False)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
