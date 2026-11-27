from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data_engineering.dataset_loader import RetinalFundusDataset, build_transforms
from src.models.mobilenet_v2_builder import build_mobilenet_v2


def get_loss_and_optimizer(model: nn.Module, lr: float = 1e-4, weight_decay: float = 1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    return criterion, optimizer


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_csv = Path("data/processed/splits/train.csv")
    df_train = pd.read_csv(train_csv)

    # Temporarily map target column to label_3class if present so loader yields 3-class labels
    if "label_3class" in df_train.columns:
        df_tmp = df_train.copy()
        df_tmp["target"] = df_tmp["label_3class"].astype(int)
        tmp_path = Path("data/processed/splits/_train_3class_tmp.csv")
        df_tmp.to_csv(tmp_path, index=False)
    else:
        tmp_path = train_csv

    _, eval_tf = build_transforms(img_size=224)
    ds = RetinalFundusDataset(tmp_path, transform=eval_tf)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=0)

    model = build_mobilenet_v2(num_classes=3, pretrained=True, freeze_backbone=False).to(device)
    criterion, optimizer = get_loss_and_optimizer(model, lr=1e-4, weight_decay=1e-4)

    xb, yb = next(iter(loader))
    xb, yb = xb.to(device), yb.to(device)

    model.train()
    optimizer.zero_grad()
    logits = model(xb)
    loss = criterion(logits, yb)
    loss.backward()
    optimizer.step()

    if tmp_path.name == "_train_3class_tmp.csv" and tmp_path.exists():
        tmp_path.unlink()

    print("Device:", device)
    print("Criterion:", criterion)
    print("Optimizer:", type(optimizer).__name__, "| lr:", optimizer.defaults["lr"], "| weight_decay:", optimizer.defaults["weight_decay"])
    print("Batch labels min/max:", int(yb.min()), int(yb.max()), "| Loss value:", round(float(loss.item()), 4))


if __name__ == "__main__":
    main()
