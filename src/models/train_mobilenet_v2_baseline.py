import argparse
import csv
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data_engineering.dataset_loader import RetinalFundusDataset, build_transforms
from src.models.configure_loss_optimizer import get_loss_and_optimizer
from src.models.mobilenet_v2_builder import build_mobilenet_v2


def make_3class_csv(src_csv: Path, dst_csv: Path) -> Path:
    df = pd.read_csv(src_csv)
    if "label_3class" in df.columns:
        df = df.copy()
        df["target"] = df["label_3class"].astype(int)
    df.to_csv(dst_csv, index=False)
    return dst_csv


def run_epoch(model, loader, criterion, optimizer, device, train: bool = True) -> float:
    model.train() if train else model.eval()
    total_loss = 0.0
    total_samples = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                loss.backward()
                optimizer.step()
            bs = xb.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs

    return total_loss / max(1, total_samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3-class MobileNetV2 baseline.")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path("data/processed/splits")
    tmp_train = make_3class_csv(splits_dir / "train.csv", splits_dir / "_tmp_train_3c.csv")
    tmp_val = make_3class_csv(splits_dir / "val.csv", splits_dir / "_tmp_val_3c.csv")

    try:
        train_tf, eval_tf = build_transforms(img_size=224)
        pin = torch.cuda.is_available()
        train_loader = DataLoader(RetinalFundusDataset(tmp_train, transform=train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin)
        val_loader = DataLoader(RetinalFundusDataset(tmp_val, transform=eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin)

        model = build_mobilenet_v2(num_classes=3, pretrained=not args.no_pretrained, freeze_backbone=False).to(device)
        criterion, optimizer = get_loss_and_optimizer(model, lr=args.lr, weight_decay=1e-4)

        ckpt_path = Path("checkpoints/mobilenet_v2_3class_best.pt")
        history_path = Path("reports/mobilenet_v2_loss_history.csv")

        best_val_loss = float("inf")
        history_rows = []

        print(f"Training MobileNetV2 on {device} for {args.epochs} epochs...")
        for epoch in range(1, args.epochs + 1):
            train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            val_loss = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

            saved = False
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    "epoch": epoch,
                    "model_name": "mobilenet_v2",
                    "num_classes": 3,
                    "val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                }, ckpt_path)
                saved = True

            history_rows.append({
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "best_checkpoint_saved": saved,
            })
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f} | saved_best: {saved}")

        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "best_checkpoint_saved"])
            writer.writeheader()
            writer.writerows(history_rows)

        print("Saved checkpoint:", ckpt_path, "| Best val_loss:", round(best_val_loss, 4))
        print("Saved loss history:", history_path)
    finally:
        for p in [tmp_train, tmp_val]:
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    main()
