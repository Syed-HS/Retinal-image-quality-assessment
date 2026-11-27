import json
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import models


def build_model_by_name(model_name: str, num_classes: int = 3) -> nn.Module:
    name = model_name.lower().strip()
    if name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if name == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name in ("efficientnet_b0", "efficientnetb0"):
        m = models.efficientnet_b0(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported model architecture: {model_name}")


def resolve_selected_model(
    comp_json: Path = Path("reports/all_three_models_comparison.json"),
    ckpt_dir: Path = Path("checkpoints"),
) -> tuple[str, str, Path]:
    if comp_json.exists():
        data = json.loads(comp_json.read_text(encoding="utf-8"))
        model_name = data.get("best_candidate_model")
        site_tag = data.get("best_candidate_simulation_set", "")
        if model_name:
            candidates = [
                ckpt_dir / f"{model_name}_{site_tag}_3class_best.pt" if site_tag else None,
                ckpt_dir / f"{model_name}_3class_best.pt",
            ]
            for c in candidates:
                if c is not None and c.exists():
                    return model_name, site_tag, c

    for fallback_name, fallback_ckpt in [
        ("mobilenet_v2", ckpt_dir / "mobilenet_v2_3class_best.pt"),
        ("resnet50", ckpt_dir / "resnet50_site_b_3class_best.pt"),
        ("efficientnet_b0", ckpt_dir / "efficientnet_b0_site_c_3class_best.pt"),
    ]:
        if fallback_ckpt.exists():
            return fallback_name, "", fallback_ckpt

    raise FileNotFoundError("No trained model checkpoint found in checkpoints/.")


def load_selected_model(device: torch.device | None = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name, site_tag, ckpt_path = resolve_selected_model()
    model = build_model_by_name(model_name, num_classes=3).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model, model_name, site_tag, ckpt_path, device


def main() -> None:
    model, model_name, site_tag, ckpt_path, device = load_selected_model()
    dummy = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        out = model(dummy)
    print(f"Selected model : {model_name} (site={site_tag or 'default'})")
    print(f"Checkpoint     : {ckpt_path}")
    print(f"Device         : {device}")
    print(f"Output shape   : {tuple(out.shape)}")


if __name__ == "__main__":
    main()
