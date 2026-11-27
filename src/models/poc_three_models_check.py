from pathlib import Path
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PocFundusDataset(Dataset):
    def __init__(self, csv_path: Path, transform):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = Path(str(row["img_224_path"]))
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        tensor = self.transform(img)
        target = int(row["target"])
        return tensor, target


def get_transforms(image_size: int = 224):
    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def build_model(name: str, num_classes: int = 5, pretrained: bool = True) -> nn.Module:
    if name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_v2":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_v2_s(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_f, num_classes)
        return model
    raise ValueError(f"Unsupported model: {name}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_tf, eval_tf = get_transforms(224)
    train_ds = PocFundusDataset(Path("data/processed/splits/train.csv"), train_tf)
    val_ds = PocFundusDataset(Path("data/processed/splits/val.csv"), eval_tf)
    test_ds = PocFundusDataset(Path("data/processed/splits/test.csv"), eval_tf)
    print(f"Dataset sizes -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    xb, yb = next(iter(loader))
    xb, yb = xb.to(device), yb.to(device)

    criterion = nn.CrossEntropyLoss()
    for m_name in ["resnet50", "efficientnet_v2", "mobilenet_v2"]:
        model = build_model(m_name, num_classes=5, pretrained=False).to(device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        print(f"[{m_name}] logits shape: {tuple(logits.shape)} | loss: {loss.item():.4f} | backward OK")


if __name__ == "__main__":
    main()
