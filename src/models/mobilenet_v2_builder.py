from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models


def build_mobilenet_v2(num_classes: int = 3, pretrained: bool = True, freeze_backbone: bool = False) -> nn.Module:
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mobilenet_v2(num_classes=3, pretrained=True, freeze_backbone=False).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Device:", device)
    print("Replaced head:", model.classifier[-1])
    print(f"Total params: {total_params:,} | Trainable params: {trainable_params:,}")

    dummy_x = torch.randn(8, 3, 224, 224, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(dummy_x)
    print("Dummy logits shape:", tuple(logits.shape), "| dtype:", logits.dtype)


if __name__ == "__main__":
    main()
