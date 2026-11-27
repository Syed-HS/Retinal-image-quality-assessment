from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RetinalFundusDataset(Dataset):
    def __init__(self, csv_path: Path, transform=None, site_col: str | None = None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.site_col = site_col

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if self.site_col and self.site_col in self.df.columns and pd.notna(row[self.site_col]):
            img_path = Path(str(row[self.site_col]))
        else:
            img_path = Path(str(row["img_224_path"]))

        with Image.open(img_path) as im:
            image = im.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = int(row["target"])
        return image, label


def build_transforms(img_size: int = 224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_transform, eval_transform


def create_dataloaders(
    splits_dir: Path = Path("data/processed/splits"),
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = 224,
    site_col: str | None = None,
):
    train_tf, eval_tf = build_transforms(img_size=img_size)
    pin = torch.cuda.is_available()

    train_ds = RetinalFundusDataset(splits_dir / "train.csv", transform=train_tf, site_col=site_col)
    val_ds = RetinalFundusDataset(splits_dir / "val.csv", transform=eval_tf, site_col=site_col)
    test_ds = RetinalFundusDataset(splits_dir / "test.csv", transform=eval_tf, site_col=site_col)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader


def main():
    train_loader, val_loader, test_loader = create_dataloaders(batch_size=32, num_workers=0, img_size=224)
    xb, yb = next(iter(train_loader))
    print("Train batches:", len(train_loader), "| Val batches:", len(val_loader), "| Test batches:", len(test_loader))
    print("Sample batch tensor shape:", tuple(xb.shape), "| dtype:", xb.dtype)
    print("Sample labels shape:", tuple(yb.shape), "| min/max:", int(yb.min()), int(yb.max()))


if __name__ == "__main__":
    main()
