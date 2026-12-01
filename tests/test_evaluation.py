import pandas as pd
from fdg_study.evaluation import evaluate_group


def test_orientation_and_threshold():
    calibration = pd.DataFrame({
        "global_id": ["h1", "h2", "a1", "a2"],
        "label": [0, 0, 1, 1],
        "fdg_discrepancy": [2.0, 1.5, -2.0, -1.5],
    })
    test = pd.DataFrame({
        "global_id": ["h3", "h4", "a3", "a4"],
        "label": [0, 0, 1, 1],
        "fdg_discrepancy": [1.0, 1.2, -1.0, -1.2],
    })
    metrics, ledger = evaluate_group(calibration, test, 0.99)
    assert metrics["orientation"] == -1.0
    assert metrics["test_calibrated_auroc"] == 1.0
    assert set(ledger["prediction"]) <= {0, 1}


def test_empirical_threshold_is_fit_only_from_calibration_and_controls_tail():
    human_scores = list(range(1000))
    ai_scores = list(range(2000, 3000))
    calibration = pd.DataFrame({
        "global_id": [f"ch{i}" for i in range(1000)] + [f"ca{i}" for i in range(1000)],
        "label": [0] * 1000 + [1] * 1000,
        "fdg_discrepancy": human_scores + ai_scores,
    })
    test = pd.DataFrame({
        "global_id": ["th0", "ta0"],
        "label": [0, 1],
        "fdg_discrepancy": [500, 2500],
    })
    metrics, _ = evaluate_group(
        calibration,
        test,
        0.99,
        target_fprs=[0.01],
        threshold_strategy="empirical_fpr",
    )
    assert metrics["threshold_source_split"] == "calibration"
    assert metrics["calibration_human_rows"] == 1000
    assert metrics["calibration_human_fpr_at_1pct"] <= 0.01
    assert metrics["threshold"] > 989


def test_calibration_test_source_leakage_is_rejected():
    calibration = pd.DataFrame({
        "global_id": ["same", "ai-cal"],
        "label": [0, 1],
        "fdg_discrepancy": [0.0, 1.0],
    })
    test = pd.DataFrame({
        "global_id": ["same", "ai-test"],
        "label": [0, 1],
        "fdg_discrepancy": [0.1, 0.9],
    })
    import pytest
    with pytest.raises(ValueError, match="leakage"):
        evaluate_group(calibration, test, 0.99)
