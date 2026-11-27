import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, precision_score, recall_score, f1_score, accuracy_score
import torch
from torch.utils.data import DataLoader

from src.data_engineering.dataset_loader import RetinalFundusDataset, build_transforms
from src.models.mobilenet_v2_builder import build_mobilenet_v2


def make_3class_csv(src_csv: Path, dst_csv: Path) -> Path:
    df = pd.read_csv(src_csv)
    if "label_3class" in df.columns:
        df = df.copy()
        df["target"] = df["label_3class"].astype(int)
    df.to_csv(dst_csv, index=False)
    return dst_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate predictions and compute precision, recall, and macro F1.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/mobilenet_v2_3class_best.pt"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_dir = Path("data/processed/splits")
    src_csv = splits_dir / f"{args.split}.csv"
    tmp_csv = splits_dir / f"_tmp_{args.split}_3c.csv"
    make_3class_csv(src_csv, tmp_csv)

    try:
        _, eval_tf = build_transforms(img_size=224)
        ds = RetinalFundusDataset(tmp_csv, transform=eval_tf)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

        model = build_mobilenet_v2(num_classes=3, pretrained=False, freeze_backbone=False).to(device)
        ckpt = torch.load(args.checkpoint, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()

        y_true, y_pred, y_probs = [], [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(device)
                logits = model(xb)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                y_true.extend(yb.numpy().tolist())
                y_pred.extend(preds.cpu().numpy().tolist())
                y_probs.extend(probs.cpu().numpy().tolist())

        df_orig = pd.read_csv(src_csv).copy()
        df_orig["y_true_3c"] = y_true
        df_orig["y_pred_3c"] = y_pred
        for c in range(3):
            df_orig[f"prob_class_{c}"] = [round(float(p[c]), 6) for p in y_probs]

        preds_path = Path(f"reports/mobilenet_v2_{args.split}_predictions.csv")
        df_orig.to_csv(preds_path, index=False)

        acc = float(accuracy_score(y_true, y_pred))
        macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
        per_class = {
            str(c): {
                "precision": round(float(p_cls[i]), 4),
                "recall": round(float(r_cls[i]), 4),
                "f1": round(float(f1_cls[i]), 4),
                "support": int(sup_cls[i]),
            }
            for i, c in enumerate([0, 1, 2])
        }

        metrics_summary = {
            "split": args.split,
            "samples": len(y_true),
            "accuracy": round(acc, 4),
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "per_class": per_class,
            "predictions_csv": str(preds_path),
        }

        metrics_path = Path(f"reports/mobilenet_v2_{args.split}_metrics.json")
        metrics_path.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")

        print(json.dumps(metrics_summary, indent=2))
    finally:
        if tmp_csv.exists():
            tmp_csv.unlink()


if __name__ == "__main__":
    main()
