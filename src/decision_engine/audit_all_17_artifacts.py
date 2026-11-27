import json
from pathlib import Path
import pandas as pd


EXPECTED_ARTIFACTS = [
    ("Step 2: Val Probs CSV", Path("reports/decision_engine_val_probs.csv")),
    ("Step 2: Test Probs CSV", Path("reports/decision_engine_test_probs.csv")),
    ("Step 2: Probs Summary JSON", Path("reports/decision_engine_probs_summary.json")),
    ("Step 3: Calibration Summary JSON", Path("reports/calibration_check_summary.json")),
    ("Step 3: Reliability Diagram PNG", Path("reports/calibration_reliability_diagram.png")),
    ("Step 4: Temp Scaling JSON", Path("reports/temperature_scaling_summary.json")),
    ("Step 4: Test Calibrated CSV", Path("reports/decision_engine_test_calibrated_probs.csv")),
    ("Step 5: Calibration Error JSON", Path("reports/calibration_error_metrics.json")),
    ("Step 5: Post-Cal Plot PNG", Path("reports/post_calibration_reliability.png")),
    ("Steps 6-8: Thresholds JSON", Path("reports/triage_thresholds.json")),
    ("Step 9: Unusable Recall JSON", Path("reports/unusable_image_recall_report.json")),
    ("Step 10: Uncertainty CSV", Path("reports/decision_engine_test_uncertainty.csv")),
    ("Step 10: Uncertainty JSON", Path("reports/uncertainty_gate_summary.json")),
    ("Step 11: Blur CSV", Path("reports/decision_engine_test_blur.csv")),
    ("Step 11: Blur JSON", Path("reports/blur_detection_summary.json")),
    ("Step 12: Low-Light CSV", Path("reports/decision_engine_test_low_light.csv")),
    ("Step 12: Low-Light JSON", Path("reports/low_light_detection_summary.json")),
    ("Step 13: Overexposure CSV", Path("reports/decision_engine_test_overexposure.csv")),
    ("Step 13: Overexposure JSON", Path("reports/overexposure_check_summary.json")),
    ("Step 14: Framing CSV", Path("reports/decision_engine_test_framing.csv")),
    ("Step 14: Framing JSON", Path("reports/framing_check_summary.json")),
    ("Step 15: Reason Codes CSV", Path("reports/decision_engine_test_reason_codes.csv")),
    ("Step 15: Reason Codes JSON", Path("reports/reason_code_mapping.json")),
    ("Step 16: Triaged Test CSV", Path("reports/decision_engine_test_triaged.csv")),
    ("Step 16: Triage Test JSON", Path("reports/triage_test_report.json")),
    ("Step 17: Confident Errors CSV", Path("reports/confident_incorrect_predictions.csv")),
    ("Step 17: Confident Errors JSON", Path("reports/confident_errors_summary.json")),
]


def main() -> None:
    rows = []
    present_count = 0

    for label, p in EXPECTED_ARTIFACTS:
        exists = p.exists()
        size_kb = round(p.stat().st_size / 1024.0, 2) if exists else 0.0
        extra = ""
        if exists and p.suffix.lower() == ".csv":
            try:
                extra = f"rows={len(pd.read_csv(p))}"
            except Exception as exc:
                extra = f"csv_err={exc}"
        elif exists and p.suffix.lower() == ".json":
            try:
                json.loads(p.read_text(encoding="utf-8"))
                extra = "valid_json"
            except Exception as exc:
                extra = f"json_err={exc}"

        if exists and size_kb > 0:
            present_count += 1
        rows.append({
            "artifact": label,
            "path": str(p),
            "status": "OK" if (exists and size_kb > 0) else "MISSING/EMPTY",
            "size_kb": size_kb,
            "detail": extra,
        })

    audit_df = pd.DataFrame(rows)
    print(f"=== Decision Engine Artifact Audit ({present_count}/{len(EXPECTED_ARTIFACTS)} Ready) ===")
    print(audit_df.to_string(index=False))

    triage_json = Path("reports/triage_test_report.json")
    conf_json = Path("reports/confident_errors_summary.json")
    if triage_json.exists():
        print("\n=== Final Triage Snapshot ===")
        t_data = json.loads(triage_json.read_text(encoding="utf-8"))
        print(json.dumps({k: v for k, v in t_data.items() if k != "scenario_assertions"}, indent=2))
    if conf_json.exists():
        print("\n=== Confident Errors Snapshot ===")
        print(conf_json.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
