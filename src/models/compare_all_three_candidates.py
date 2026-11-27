import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def load_mobilenet_entry(reports_dir: Path, ckpt_dir: Path, reject_class: int = 2) -> dict | None:
    exp_json = reports_dir / "mobilenet_v2_experiment_results.json"
    metrics_json = reports_dir / "mobilenet_v2_test_metrics.json"
    preds_csv = reports_dir / "mobilenet_v2_test_predictions.csv"
    history_csv = reports_dir / "mobilenet_v2_loss_history.csv"
    ckpt_path = ckpt_dir / "mobilenet_v2_3class_best.pt"

    if not preds_csv.exists() and not metrics_json.exists() and not exp_json.exists():
        return None

    exp_data = json.loads(exp_json.read_text(encoding="utf-8")) if exp_json.exists() else {}
    m_data = json.loads(metrics_json.read_text(encoding="utf-8")) if metrics_json.exists() else exp_data.get("metrics", {})

    acc = m_data.get("accuracy")
    prec = m_data.get("macro_precision")
    rec = m_data.get("macro_recall")
    f1 = m_data.get("macro_f1")
    rej_rec = None

    per_cls = m_data.get("per_class", {})
    if str(reject_class) in per_cls:
        rej_rec = per_cls[str(reject_class)].get("recall")

    fail_count = exp_data.get("total_errors")
    fail_csv = reports_dir / "mobilenet_v2_test_incorrect_predictions.csv"

    if preds_csv.exists():
        pdf = pd.read_csv(preds_csv)
        y_true = pdf["y_true_3c"].astype(int).to_numpy()
        y_pred = pdf["y_pred_3c"].astype(int).to_numpy()
        if acc is None:
            acc = round(float(accuracy_score(y_true, y_pred)), 4)
        if prec is None:
            prec = round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4)
        if rec is None:
            rec = round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4)
        if f1 is None:
            f1 = round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4)
        if rej_rec is None:
            _, r_arr, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
            rej_rec = round(float(r_arr[reject_class]), 4)
        if fail_count is None:
            fail_count = int((y_true != y_pred).sum())

    val_loss = None
    train_loss = None
    if history_csv.exists():
        hdf = pd.read_csv(history_csv)
        if len(hdf) > 0:
            val_loss = round(float(hdf["val_loss"].min()), 4)
            train_loss = round(float(hdf["train_loss"].iloc[-1]), 4)

    size_mb = round(float(ckpt_path.stat().st_size / (1024 * 1024)), 2) if ckpt_path.exists() else None

    return {
        "model": "mobilenet_v2",
        "simulation_set": "site_a",
        "best_val_loss": val_loss,
        "final_train_loss": train_loss,
        "test_accuracy": acc,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
        "reject_class_recall": rej_rec,
        "inference_ms_per_image": exp_data.get("inference_ms_per_image"),
        "model_size_mb": size_mb,
        "failure_cases_count": fail_count,
        "failure_cases_csv": str(fail_csv) if fail_csv.exists() else None,
    }


def load_site_model_entry(reports_dir: Path, model_name: str, site_tag: str) -> dict | None:
    res_json = reports_dir / f"{model_name}_{site_tag}_experiment_results.json"
    if not res_json.exists():
        return None
    data = json.loads(res_json.read_text(encoding="utf-8"))
    return {
        "model": data.get("model", model_name),
        "simulation_set": data.get("simulation_set", site_tag),
        "best_val_loss": data.get("best_val_loss"),
        "final_train_loss": data.get("final_train_loss"),
        "test_accuracy": data.get("test_accuracy"),
        "macro_precision": data.get("macro_precision"),
        "macro_recall": data.get("macro_recall"),
        "macro_f1": data.get("macro_f1"),
        "reject_class_recall": data.get("reject_class_recall"),
        "inference_ms_per_image": data.get("inference_ms_per_image"),
        "model_size_mb": data.get("model_size_mb"),
        "failure_cases_count": data.get("failure_cases_count"),
        "failure_cases_csv": data.get("failure_cases_csv"),
    }


def main() -> None:
    reports_dir = Path("reports")
    ckpt_dir = Path("checkpoints")
    reports_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    mob = load_mobilenet_entry(reports_dir, ckpt_dir, reject_class=2)
    if mob:
        entries.append(mob)

    for m_name, s_tag in [("resnet50", "site_b"), ("efficientnet_b0", "site_c")]:
        item = load_site_model_entry(reports_dir, m_name, s_tag)
        if item:
            entries.append(item)

    if not entries:
        print("No model experiment artifacts found in reports/. Run the three standalone model scripts first.")
        return

    df = pd.DataFrame(entries)

    def sort_key(row: pd.Series):
        f1_val = float(row["macro_f1"]) if pd.notna(row["macro_f1"]) else -1.0
        rej_val = float(row["reject_class_recall"]) if pd.notna(row["reject_class_recall"]) else -1.0
        lat_val = float(row["inference_ms_per_image"]) if pd.notna(row["inference_ms_per_image"]) else 1e9
        return (f1_val, rej_val, -lat_val)

    df["rank_score_f1"] = df["macro_f1"].fillna(-1.0)
    df = df.sort_values(by=["macro_f1", "reject_class_recall", "inference_ms_per_image"], ascending=[False, False, True], na_position="last").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    best_row = df.iloc[0]
    best_model = str(best_row["model"])
    best_site = str(best_row["simulation_set"])

    out_csv = reports_dir / "all_three_models_comparison.csv"
    out_json = reports_dir / "all_three_models_comparison.json"

    cols_order = [
        "rank",
        "model",
        "simulation_set",
        "test_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "reject_class_recall",
        "best_val_loss",
        "final_train_loss",
        "inference_ms_per_image",
        "model_size_mb",
        "failure_cases_count",
        "failure_cases_csv",
    ]
    final_cols = [c for c in cols_order if c in df.columns]
    df[final_cols].to_csv(out_csv, index=False)

    summary_payload = {
        "best_candidate_model": best_model,
        "best_candidate_simulation_set": best_site,
        "selection_criteria": "Highest macro_f1, tie-broken by highest reject_class_recall, then lowest inference_ms_per_image",
        "models_compared": len(df),
        "comparison": df[final_cols].to_dict(orient="records"),
    }
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("=== All Three Models Comparison (MobileNetV2, ResNet50, EfficientNet-B0) ===")
    print(df[final_cols].to_string(index=False))
    print(f"\nBest Candidate Model: {best_model} ({best_site})")
    print("Saved CSV :", out_csv)
    print("Saved JSON:", out_json)

    for _, r in df.iterrows():
        fc_path = r.get("failure_cases_csv")
        if fc_path and Path(str(fc_path)).exists():
            fdf = pd.read_csv(Path(str(fc_path)))
            print(f"\n--- Top 5 Failure Cases: {r['model']} ({r['simulation_set']}) | total={len(fdf)} ---")
            if len(fdf) > 0:
                show_cols = [c for c in ["image", "patient_id", "y_true", "y_true_3c", "y_pred", "y_pred_3c", "pred_conf"] if c in fdf.columns]
                print(fdf[show_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
