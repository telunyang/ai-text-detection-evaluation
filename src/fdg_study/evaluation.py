from __future__ import annotations

from typing import Any
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

GROUP_COLUMNS = [
    "language", "generator_id", "generator_tuning", "condition",
    "scorer_id", "scorer_tuning", "scoring_mode",
]

METADATA_COLUMNS = [
    "generator_name", "generator_provider", "generator_family",
    "generator_architecture", "generator_size_label",
    "generator_total_parameters_b", "generator_active_parameters_b",
    "generator_scale_order", "generator_matched_pair_id",
    "scorer_name", "scorer_family", "scorer_architecture",
    "scorer_size", "scorer_size_label",
    "scorer_total_parameters_b", "scorer_active_parameters_b",
    "scorer_scale_order", "scorer_matched_pair_id", "scorer_relation",
]


def safe_auc(labels, scores) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _metric_suffix(target_fpr: float) -> str:
    pct = 100.0 * float(target_fpr)
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}pct"
    return f"{str(pct).replace('.', 'p')}pct"


def _assert_disjoint(calibration: pd.DataFrame, test: pd.DataFrame) -> None:
    calibration_ids = set(calibration["global_id"].dropna().astype(str))
    test_ids = set(test["global_id"].dropna().astype(str))
    overlap = calibration_ids & test_ids
    if overlap:
        preview = sorted(overlap)[:10]
        raise ValueError(
            f"Calibration/test source leakage: {len(overlap)} global_id values overlap; examples={preview}"
        )


def _empirical_fpr_threshold(human_scores: np.ndarray, target_fpr: float) -> tuple[float, float, int]:
    """Return a tie-safe threshold whose calibration FPR is <= target_fpr.

    Predictions use score >= threshold. The threshold is placed immediately above
    the largest excluded order statistic, so ties at the boundary cannot inflate
    the realized calibration FPR beyond the requested operating point.
    """
    values = np.sort(np.asarray(human_scores, dtype=float))
    n = len(values)
    if n == 0:
        raise ValueError("Calibration group has no human rows")
    target = float(target_fpr)
    if not 0.0 <= target < 1.0:
        raise ValueError(f"target_fpr must be in [0, 1), got {target}")
    allowed_false_positives = int(math.floor(target * n + 1e-12))
    if allowed_false_positives <= 0:
        threshold = float(np.nextafter(values[-1], np.inf))
    elif allowed_false_positives >= n:
        threshold = float("-inf")
    else:
        excluded_boundary = values[n - allowed_false_positives - 1]
        threshold = float(np.nextafter(excluded_boundary, np.inf))
    realized = float((values >= threshold).mean())
    return threshold, realized, allowed_false_positives


def _quantile_threshold(human_scores: np.ndarray, target_fpr: float) -> tuple[float, float, int]:
    values = np.asarray(human_scores, dtype=float)
    threshold = float(np.quantile(values, 1.0 - float(target_fpr), method="higher"))
    realized = float((values >= threshold).mean())
    return threshold, realized, int(round(float(target_fpr) * len(values)))


def _supervised_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    strategy: str,
) -> tuple[float, dict[str, float]]:
    candidates = np.unique(scores)
    if len(candidates) == 0:
        raise ValueError("Calibration group has no scores")
    candidates = np.concatenate(([-np.inf], candidates, [np.inf]))
    best_threshold = float(candidates[0])
    best_value = float("-inf")
    best_metrics: dict[str, float] = {}
    for threshold in candidates:
        predictions = (scores >= threshold).astype(int)
        if strategy == "youden_j":
            human = labels == 0
            ai = labels == 1
            fpr = float(predictions[human].mean()) if human.any() else float("nan")
            tpr = float(predictions[ai].mean()) if ai.any() else float("nan")
            value = tpr - fpr
        elif strategy == "max_f1":
            value = float(f1_score(labels, predictions, zero_division=0))
        elif strategy == "balanced_accuracy":
            value = float(balanced_accuracy_score(labels, predictions))
        else:
            raise ValueError(f"Unsupported threshold strategy: {strategy}")
        if value > best_value or (value == best_value and threshold > best_threshold):
            best_value = value
            best_threshold = float(threshold)
            best_metrics = {"calibration_objective": value}
    return best_threshold, best_metrics


def fit_calibration_thresholds(
    calibration: pd.DataFrame,
    threshold_quantile: float,
    target_fprs: list[float] | None = None,
    *,
    threshold_strategy: str = "empirical_fpr",
    orientation_from_calibration: bool = True,
) -> dict[str, Any]:
    required = {"label", "fdg_discrepancy", "global_id"}
    missing = required - set(calibration.columns)
    if missing:
        raise ValueError(f"Calibration data missing columns: {sorted(missing)}")
    labels = calibration["label"].to_numpy(int)
    raw_scores = calibration["fdg_discrepancy"].to_numpy(float)
    cal_auc_raw = safe_auc(labels, raw_scores)
    orientation = 1.0
    if orientation_from_calibration and not np.isnan(cal_auc_raw) and cal_auc_raw < 0.5:
        orientation = -1.0
    scores = orientation * raw_scores
    human_mask = labels == 0
    ai_mask = labels == 1
    human_scores = scores[human_mask]
    if len(human_scores) == 0:
        raise ValueError("Calibration group has no human rows")
    if not ai_mask.any():
        raise ValueError("Calibration group has no AI rows; orientation and supervised diagnostics require both classes")

    targets = [float(x) for x in (target_fprs or [1.0 - float(threshold_quantile)])]
    if not targets:
        raise ValueError("At least one target FPR is required")
    strategy = str(threshold_strategy or "empirical_fpr")
    threshold_rows: list[dict[str, Any]] = []

    if strategy in {"empirical_fpr", "human_quantile"}:
        for target in targets:
            if strategy == "empirical_fpr":
                threshold, realized_human_fpr, allowed_fp = _empirical_fpr_threshold(human_scores, target)
            else:
                threshold, realized_human_fpr, allowed_fp = _quantile_threshold(human_scores, target)
            predictions = (scores >= threshold).astype(int)
            threshold_rows.append({
                "target_fpr": target,
                "threshold": threshold,
                "threshold_quantile": 1.0 - target,
                "allowed_calibration_false_positives": allowed_fp,
                "realized_calibration_human_fpr": realized_human_fpr,
                "calibration_ai_tpr": float(predictions[ai_mask].mean()),
            })
    elif strategy in {"youden_j", "max_f1", "balanced_accuracy"}:
        threshold, diagnostics = _supervised_threshold(labels, scores, strategy)
        predictions = (scores >= threshold).astype(int)
        threshold_rows.append({
            "target_fpr": float("nan"),
            "threshold": threshold,
            "threshold_quantile": float("nan"),
            "allowed_calibration_false_positives": None,
            "realized_calibration_human_fpr": float(predictions[human_mask].mean()),
            "calibration_ai_tpr": float(predictions[ai_mask].mean()),
            **diagnostics,
        })
    else:
        raise ValueError(
            "threshold_strategy must be one of empirical_fpr, human_quantile, youden_j, max_f1, balanced_accuracy"
        )

    return {
        "threshold_strategy": strategy,
        "threshold_source_split": "calibration",
        "calibration_raw_auroc": cal_auc_raw,
        "orientation": orientation,
        "calibration_human_rows": int(human_mask.sum()),
        "calibration_ai_rows": int(ai_mask.sum()),
        "thresholds": threshold_rows,
    }


def evaluate_group(
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    threshold_quantile: float,
    target_fprs: list[float] | None = None,
    *,
    threshold_strategy: str = "empirical_fpr",
    orientation_from_calibration: bool = True,
    require_disjoint_source_ids: bool = True,
    metric_flags: dict[str, bool] | None = None,
    build_error_ledger: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    flags = {
        "calibration_diagnostics": True,
        "raw_auroc": True,
        "calibrated_auroc": True,
        "auprc": True,
        "operating_points": True,
        "bootstrap_ci": True,
        **(metric_flags or {}),
    }
    if require_disjoint_source_ids:
        _assert_disjoint(calibration, test)
    fitted = fit_calibration_thresholds(
        calibration,
        threshold_quantile,
        target_fprs,
        threshold_strategy=threshold_strategy,
        orientation_from_calibration=orientation_from_calibration,
    )
    orientation = float(fitted["orientation"])
    test_scores = orientation * test["fdg_discrepancy"].to_numpy(float)
    labels = test["label"].to_numpy(int)
    human_mask = labels == 0
    ai_mask = labels == 1
    primary = fitted["thresholds"][0]
    primary_threshold = float(primary["threshold"])
    primary_predictions = (test_scores >= primary_threshold).astype(int)
    test_scale = float(np.std(test_scores))
    if not np.isfinite(test_scale) or test_scale < 1e-12:
        test_scale = 1.0

    metrics: dict[str, Any] = {
        "n_human": int(human_mask.sum()),
        "n_ai": int(ai_mask.sum()),
    }
    if flags["calibration_diagnostics"]:
        metrics.update({
            "threshold_strategy": fitted["threshold_strategy"],
            "threshold_source_split": fitted["threshold_source_split"],
            "calibration_raw_auroc": fitted["calibration_raw_auroc"],
            "orientation": orientation,
            "calibration_human_rows": fitted["calibration_human_rows"],
            "calibration_ai_rows": fitted["calibration_ai_rows"],
        })
    else:
        metrics["orientation"] = orientation
    if flags["raw_auroc"]:
        metrics["test_raw_auroc"] = safe_auc(labels, test["fdg_discrepancy"])
    if flags["calibrated_auroc"]:
        metrics["test_calibrated_auroc"] = safe_auc(labels, test_scores)
    if flags["auprc"]:
        metrics["test_auprc"] = float(average_precision_score(labels, test_scores)) if len(np.unique(labels)) == 2 else float("nan")
    if flags["operating_points"]:
        metrics.update({
            "primary_target_fpr": primary.get("target_fpr"),
            "threshold": primary_threshold,
            "threshold_quantile": primary.get("threshold_quantile"),
            "calibration_human_fpr": primary.get("realized_calibration_human_fpr"),
            "calibration_ai_tpr": primary.get("calibration_ai_tpr"),
            "human_fpr": float(primary_predictions[human_mask].mean()) if human_mask.any() else float("nan"),
            "ai_tpr": float(primary_predictions[ai_mask].mean()) if ai_mask.any() else float("nan"),
        })
        for row in fitted["thresholds"]:
            target = row.get("target_fpr")
            if target is None or not np.isfinite(float(target)):
                continue
            suffix = _metric_suffix(float(target))
            threshold = float(row["threshold"])
            predictions = (test_scores >= threshold).astype(int)
            metrics[f"threshold_at_{suffix}_fpr"] = threshold
            metrics[f"calibration_human_fpr_at_{suffix}"] = row["realized_calibration_human_fpr"]
            metrics[f"calibration_ai_tpr_at_{suffix}_fpr"] = row["calibration_ai_tpr"]
            metrics[f"realized_human_fpr_at_{suffix}"] = float(predictions[human_mask].mean()) if human_mask.any() else float("nan")
            metrics[f"ai_tpr_at_{suffix}_fpr"] = float(predictions[ai_mask].mean()) if ai_mask.any() else float("nan")

    if build_error_ledger:
        ledger = test.copy()
        ledger["calibrated_score"] = test_scores
        ledger["threshold"] = primary_threshold
        ledger["target_fpr"] = primary.get("target_fpr")
        ledger["threshold_strategy"] = fitted["threshold_strategy"]
        ledger["threshold_source_split"] = "calibration"
        ledger["orientation"] = orientation
        ledger["prediction"] = primary_predictions
        ledger["score_margin"] = test_scores - primary_threshold
        ledger["normalized_score_margin"] = ledger["score_margin"] / test_scale
        ledger["is_error"] = ledger["prediction"] != ledger["label"]
        ledger["error_type"] = np.where(
            (ledger["label"] == 0) & (ledger["prediction"] == 1), "human_false_positive",
            np.where((ledger["label"] == 1) & (ledger["prediction"] == 0), "ai_false_negative", "correct"),
        )
    else:
        ledger = pd.DataFrame()
    metrics["_threshold_rows"] = fitted["thresholds"]
    return metrics, ledger


def source_bootstrap_ci(test_ledger: pd.DataFrame, replicates: int, seed: int = 42) -> dict[str, float]:
    ids = test_ledger["global_id"].drop_duplicates().to_numpy()
    if len(ids) < 2 or replicates <= 0:
        return {}
    # Integer source indices preserve the old rng.choice(ids) sample sequence.
    # A source's multiplicity weights ALL of its rows, including unequal clusters.
    codes, _ = pd.factorize(test_ledger["global_id"], sort=False)
    if (codes < 0).any():
        raise ValueError("Bootstrap source IDs must not be missing")
    labels = test_ledger["label"].to_numpy(int)
    scores = test_ledger["calibrated_score"].to_numpy(float)
    preds = test_ledger["prediction"].to_numpy(int)
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Bootstrap requires binary labels and finite scores")
    human, ai = labels == 0, labels == 1
    # Sort distinct scores once. Weighted Mann–Whitney AUROC gives half credit
    # to ties, exactly as sklearn's ROC integral, without sorting each replicate.
    _, ranks = np.unique(scores, return_inverse=True)
    bins = int(ranks.max()) + 1
    rng = np.random.default_rng(seed)
    aucs, fprs, tprs = [], [], []
    for _ in range(replicates):
        sampled = rng.choice(len(ids), size=len(ids), replace=True)
        multiplicity = np.bincount(sampled, minlength=len(ids))
        weights = multiplicity[codes]
        n_human, n_ai = weights[human].sum(), weights[ai].sum()
        if n_human and n_ai:
            negative = np.bincount(ranks[human], weights=weights[human], minlength=bins)
            positive = np.bincount(ranks[ai], weights=weights[ai], minlength=bins)
            below = np.cumsum(negative) - 0.5 * negative
            aucs.append(float(np.dot(positive, below) / (n_human * n_ai)))
        if n_human:
            fprs.append(float(np.dot(weights[human], preds[human]) / n_human))
        if n_ai:
            tprs.append(float(np.dot(weights[ai], preds[ai]) / n_ai))

    def interval(values, prefix):
        if not values:
            return {}
        low, high = np.quantile(values, [0.025, 0.975])
        return {f"{prefix}_ci_low": float(low), f"{prefix}_ci_high": float(high)}

    result = {}
    result.update(interval(aucs, "auroc"))
    result.update(interval(fprs, "human_fpr"))
    result.update(interval(tprs, "ai_tpr"))
    return result
