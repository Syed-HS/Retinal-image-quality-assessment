import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.decision_engine.reason_code_mapping import map_row_reason_codes


def run_scenario_assertions(accept_t: float, review_t: float, reject_t: float, reject_class: int) -> list[dict]:
    cases = [
        {
            "name": "clean_high_conf_class_0",
            "row": pd.Series({"y_pred_3c": 0, "max_confidence": 0.92, "blur_flag": False, "low_light_flag": False, "overexposure_flag": False, "framing_flag": False, "uncertain_flag": False}),
            "expected_action": "ACCEPT",
            "expected_primary": "OK_ACCEPTED",
        },
        {
            "name": "blur_quality_gate_reject",
            "row": pd.Series({"y_pred_3c": 1, "max_confidence": 0.88, "blur_flag": True, "low_light_flag": False, "overexposure_flag": False, "framing_flag": False, "uncertain_flag": False}),
            "expected_action": "REJECT",
            "expected_primary": "Q_BLUR",
        },
        {
            "name": "high_uncertainty_human_review",
            "row": pd.Series({"y_pred_3c": 1, "max_confidence": 0.78, "blur_flag": False, "low_light_flag": False, "overexposure_flag": False, "framing_flag": False, "uncertain_flag": True}),
            "expected_action": "HUMAN_REVIEW",
            "expected_primary": "M_HIGH_UNCERTAINTY",
        },
        {
            "name": "reject_class_prediction",
            "row": pd.Series({"y_pred_3c": reject_class, "max_confidence": 0.81, "blur_flag": False, "low_light_flag": False, "overexposure_flag": False, "framing_flag": False, "uncertain_flag": False}),
            "expected_action": "REJECT",
            "expected_primary": "M_REJECT_CLASS",
        },
    ]

    results = []
    for c in cases:
        prim, joined, act = map_row_reason_codes(c["row"], accept_t, review_t, reject_t, reject_class)
        passed = (act == c["expected_action"]) and (prim == c["expected_primary"])
        results.append({
            "scenario": c["name"],
            "passed": bool(passed),
            "got_action": act,
            "expected_action": c["expected_action"],
            "got_primary_code": prim,
            "expected_primary_code": c["expected_primary"],
            "reason_codes": joined,
        })
    return results


def main() -> None:
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    thresh_p = reports_dir / "triage_thresholds.json"
    t_cfg = json.loads(thresh_p.read_text(encoding="utf-8")) if thresh_p.exists() else {}
    accept_t = float(t_cfg.get("accept_threshold", 0.75))
    review_t = float(t_cfg.get("review_threshold", 0.50))
    reject_t = float(t_cfg.get("reject_threshold", 0.50))
    reject_class = int(t_cfg.get("reject_class", 2))

    scenario_checks = run_scenario_assertions(accept_t, review_t, reject_t, reject_class)
    assert all(s["passed"] for s in scenario_checks), f"Scenario check failed: {scenario_checks}"

    src_candidates = [
        reports_dir / "decision_engine_test_reason_codes.csv",
        reports_dir / "decision_engine_test_framing.csv",
        reports_dir / "decision_engine_test_overexposure.csv",
        reports_dir / "decision_engine_test_low_light.csv",
        reports_dir / "decision_engine_test_blur.csv",
        reports_dir / "decision_engine_test_uncertainty.csv",
        reports_dir / "decision_engine_test_calibrated_probs.csv",
        reports_dir / "decision_engine_test_probs.csv",
    ]
    src_p = next((p for p in src_candidates if p.exists()), None)
    if src_p is None:
        print("Missing test CSV in reports/. Run earlier decision-engine steps first.")
        return

    df = pd.read_csv(src_p).copy()
    mapped = [
        map_row_reason_codes(r, accept_t, review_t, reject_t, reject_class)
        for _, r in df.iterrows()
    ]
    df["primary_reason_code"] = [m[0] for m in mapped]
    df["reason_codes"] = [m[1] for m in mapped]
    df["final_triage_decision"] = [m[2] for m in mapped]

    y_true = df["y_true_3c"].astype(int).to_numpy()
    y_pred = df["y_pred_3c"].astype(int).to_numpy()
    is_correct = y_true == y_pred
    is_error = ~is_correct
    is_unusable = y_true == reject_class

    out_csv = reports_dir / "decision_engine_test_triaged.csv"
    df.to_csv(out_csv, index=False)

    action_counts = df["final_triage_decision"].value_counts().to_dict()
    total = max(1, len(df))

    acc_mask = df["final_triage_decision"].to_numpy() == "ACCEPT"
    rev_rej_mask = np.isin(df["final_triage_decision"].to_numpy(), ["HUMAN_REVIEW", "REJECT"])

    accepted_correct_rate = round(float(np.mean(is_correct[acc_mask])), 4) if int(np.sum(acc_mask)) > 0 else None
    accepted_error_rate = round(float(np.mean(is_error[acc_mask])), 4) if int(np.sum(acc_mask)) > 0 else None
    errors_diverted_rate = round(float(np.sum(is_error & rev_rej_mask) / max(1, int(np.sum(is_error)))), 4) if int(np.sum(is_error)) > 0 else 1.0
    unusable_diverted_rate = round(float(np.sum(is_unusable & rev_rej_mask) / max(1, int(np.sum(is_unusable)))), 4) if int(np.sum(is_unusable)) > 0 else 1.0

    report = {
        "source_csv": str(src_p),
        "output_csv": str(out_csv),
        "total_test_samples": int(len(df)),
        "decision_counts": {k: int(v) for k, v in action_counts.items()},
        "decision_shares_pct": {k: round(float(v / total * 100.0), 2) for k, v in action_counts.items()},
        "accepted_count": int(np.sum(acc_mask)),
        "accepted_correct_rate": accepted_correct_rate,
        "accepted_error_rate": accepted_error_rate,
        "test_model_errors_total": int(np.sum(is_error)),
        "errors_diverted_to_review_or_reject": int(np.sum(is_error & rev_rej_mask)),
        "error_diversion_rate": errors_diverted_rate,
        "unusable_diversion_rate": unusable_diverted_rate,
        "scenario_assertions": scenario_checks,
    }

    out_json = reports_dir / "triage_test_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Triage Decision Test Report (TEST) ===")
    print(json.dumps(report, indent=2))
    show_cols = [c for c in ["image", "y_true_3c", "y_pred_3c", "max_confidence", "primary_reason_code", "final_triage_decision"] if c in df.columns]
    print("\n=== Sample Triaged Test Rows ===")
    print(df[show_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
