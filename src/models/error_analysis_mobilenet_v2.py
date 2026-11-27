import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def main() -> None:
    parser = argparse.ArgumentParser(description="Confusion matrix, incorrect predictions, and saved experiment results.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--top-errors", type=int, default=20)
    args = parser.parse_args()

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    preds_path = reports_dir / f"mobilenet_v2_{args.split}_predictions.csv"
    metrics_path = reports_dir / f"mobilenet_v2_{args.split}_metrics.json"
    history_path = reports_dir / "mobilenet_v2_loss_history.csv"

    df = pd.read_csv(preds_path)
    y_true = df["y_true_3c"].astype(int).to_numpy()
    y_pred = df["y_pred_3c"].astype(int).to_numpy()

    labels = [0, 1, 2]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Class 0", "Class 1", "Class 2"])
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(f"MobileNetV2 ({args.split.upper()}) Confusion Matrix")
    plt.tight_layout()
    cm_img_path = reports_dir / f"mobilenet_v2_{args.split}_confusion_matrix.png"
    plt.savefig(cm_img_path, dpi=150)
    plt.close(fig)

    # Inspect incorrect predictions
    err_df = df[df["y_true_3c"] != df["y_pred_3c"]].copy()
    prob_cols = [f"prob_class_{c}" for c in labels if f"prob_class_{c}" in err_df.columns]
    if prob_cols:
        err_df["pred_confidence"] = err_df.apply(
            lambda r: float(r.get(f"prob_class_{int(r['y_pred_3c'])}", np.nan)), axis=1
        )
        err_df = err_df.sort_values(by="pred_confidence", ascending=False)

    err_csv_path = reports_dir / f"mobilenet_v2_{args.split}_incorrect_predictions.csv"
    err_df.to_csv(err_csv_path, index=False)

    print(f"\n=== Confusion Matrix ({args.split}) ===")
    print(cm)
    print(f"\nTotal samples: {len(df)} | Incorrect predictions: {len(err_df)} | Error rate: {len(err_df) / max(1, len(df)):.4f}")

    display_cols = [c for c in ["image", "patient_id", "y_true_3c", "y_pred_3c", "pred_confidence", "img_224_path"] if c in err_df.columns]
    if len(err_df) > 0 and display_cols:
        print(f"\n=== Top {min(args.top_errors, len(err_df))} Highest-Confidence Misclassifications ===")
        print(err_df[display_cols].head(args.top_errors).to_string(index=False))

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    history_records = pd.read_csv(history_path).to_dict(orient="records") if history_path.exists() else []

    experiment_record = {
        "model": "mobilenet_v2",
        "num_classes": 3,
        "input_resolution": "224x224",
        "split": args.split,
        "metrics": metrics_data,
        "confusion_matrix": cm.tolist(),
        "total_errors": int(len(err_df)),
        "error_rate": round(float(len(err_df) / max(1, len(df))), 4),
        "loss_history": history_records,
        "artifacts": {
            "confusion_matrix_png": str(cm_img_path),
            "incorrect_predictions_csv": str(err_csv_path),
            "predictions_csv": str(preds_path),
            "metrics_json": str(metrics_path),
        },
    }

    exp_json_path = reports_dir / "mobilenet_v2_experiment_results.json"
    exp_json_path.write_text(json.dumps(experiment_record, indent=2), encoding="utf-8")

    flat_row = {
        "model": "mobilenet_v2",
        "split": args.split,
        "samples": len(df),
        "accuracy": metrics_data.get("accuracy"),
        "macro_precision": metrics_data.get("macro_precision"),
        "macro_recall": metrics_data.get("macro_recall"),
        "macro_f1": metrics_data.get("macro_f1"),
        "total_errors": int(len(err_df)),
        "error_rate": round(float(len(err_df) / max(1, len(df))), 4),
        "confusion_matrix_png": str(cm_img_path),
        "incorrect_predictions_csv": str(err_csv_path),
    }
    exp_csv_path = reports_dir / "mobilenet_v2_experiment_summary.csv"
    pd.DataFrame([flat_row]).to_csv(exp_csv_path, index=False)

    print("\nSaved confusion matrix :", cm_img_path)
    print("Saved errors CSV       :", err_csv_path)
    print("Saved experiment JSON  :", exp_json_path)
    print("Saved experiment CSV   :", exp_csv_path)


if __name__ == "__main__":
    main()
