from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import enabled_models, load_yaml


METRICS = [
    "test_raw_auroc",
    "test_calibrated_auroc",
    "test_auprc",
    "human_fpr",
    "ai_tpr",
    "ai_tpr_at_1pct_fpr",
    "ai_tpr_at_5pct_fpr",
]


def _mean_table(data: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    groups = [column for column in groups if column in data.columns]
    values = [column for column in METRICS if column in data.columns]
    if not groups or not values or data.empty:
        return pd.DataFrame()
    result = data.groupby(groups, dropna=False)[values].mean().reset_index()
    count = data.groupby(groups, dropna=False).size().rename("condition_count").reset_index()
    return result.merge(count, on=groups, how="left")


def _model_inventory(config_path: str) -> pd.DataFrame:
    config = load_yaml(config_path)
    rows = []
    for model in enabled_models(config):
        rows.append({
            "model_id": model.get("id"),
            "hf_name": model.get("hf_name"),
            "family": model.get("family"),
            "tuning": model.get("tuning"),
            "architecture": model.get("architecture"),
            "size_label": model.get("size_label"),
            "total_parameters_b": model.get("total_parameters_b"),
            "active_parameters_b": model.get("active_parameters_b"),
            "scale_order": model.get("scale_order"),
            "matched_pair_id": model.get("matched_pair_id"),
            "hardware_profile": model.get("hardware_profile"),
        })
    return pd.DataFrame(rows).sort_values(["scale_order", "tuning", "model_id"], na_position="last")


def _matched_scorer_contrasts(data: pd.DataFrame) -> pd.DataFrame:
    required = {"scorer_matched_pair_id", "scorer_tuning", "test_calibrated_auroc"}
    if data.empty or not required.issubset(data.columns):
        return pd.DataFrame()
    paired = data[data["scorer_matched_pair_id"].notna()].copy()
    if paired.empty:
        return pd.DataFrame()
    index = [
        column for column in [
            "language", "generator_id", "generator_provider", "generator_tuning",
            "condition", "scoring_mode", "scorer_matched_pair_id",
        ] if column in paired.columns
    ]
    value_columns = [column for column in METRICS if column in paired.columns]
    # Local generator_provider is null. pivot_table drops these otherwise valid
    # groups; retain null-valued metadata while matching Base/Instruct scorers.
    wide = paired.groupby(index + ["scorer_tuning"], dropna=False)[value_columns].first().unstack("scorer_tuning")
    if wide.empty:
        return pd.DataFrame()
    wide.columns = [f"{metric}__{tuning}" for metric, tuning in wide.columns]
    wide = wide.reset_index()
    for metric in value_columns:
        base = f"{metric}__base"
        instruct = f"{metric}__instruct"
        if base in wide.columns and instruct in wide.columns:
            wide[f"delta_{metric}_instruct_minus_base"] = wide[instruct] - wide[base]
    return wide


def _generator_pair_contrasts(data: pd.DataFrame) -> pd.DataFrame:
    required = {"generator_matched_pair_id", "generator_tuning", "scorer_relation"}
    if data.empty or not required.issubset(data.columns):
        return pd.DataFrame()
    # Self-scoring keeps the primary "model detects itself" interpretation.
    paired = data[(data["generator_matched_pair_id"].notna()) & (data["scorer_relation"] == "self")].copy()
    if paired.empty:
        return pd.DataFrame()
    paired["task_family"] = np.where(
        paired["condition"].astype(str).str.contains("paraphrase"), "paraphrase", "continuation"
    )
    index = [
        column for column in [
            "language", "generator_matched_pair_id", "task_family", "scoring_mode"
        ] if column in paired.columns
    ]
    values = [column for column in METRICS if column in paired.columns]
    wide = paired.pivot_table(index=index, columns="generator_tuning", values=values, aggfunc="first")
    if wide.empty:
        return pd.DataFrame()
    wide.columns = [f"{metric}__{tuning}" for metric, tuning in wide.columns]
    wide = wide.reset_index()
    for metric in values:
        base = f"{metric}__base"
        instruct = f"{metric}__instruct"
        if base in wide.columns and instruct in wide.columns:
            wide[f"delta_{metric}_instruct_minus_base"] = wide[instruct] - wide[base]
    return wide


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize small-to-large Local scorer/generator results.")
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scope", choices=["local", "cloud"], required=True)
    args = parser.parse_args()

    metrics = pd.read_parquet(args.metrics)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    inventory = _model_inventory(args.models)
    inventory.to_csv(output / "model_inventory_small_to_large.csv", index=False)

    sort_columns = [
        column for column in [
            "scorer_scale_order", "generator_scale_order", "language", "condition", "scoring_mode"
        ] if column in metrics.columns
    ]
    sorted_metrics = metrics.sort_values(sort_columns, na_position="last") if sort_columns else metrics
    sorted_metrics.to_csv(output / "all_metrics_small_to_large.csv", index=False)
    sorted_metrics.to_parquet(output / "all_metrics_small_to_large.parquet", index=False)

    scorer_curve = _mean_table(metrics, [
        "language", "generator_provider", "condition", "scoring_mode",
        "scorer_scale_order", "scorer_total_parameters_b", "scorer_active_parameters_b",
        "scorer_id", "scorer_family", "scorer_tuning", "scorer_architecture",
    ])
    scorer_curve.to_csv(output / "scorer_size_curve.csv", index=False)

    matched_scorer = _matched_scorer_contrasts(metrics)
    matched_scorer.to_csv(output / "matched_base_instruct_scorer_contrasts.csv", index=False)

    outputs = {
        "scope": args.scope,
        "metric_groups": int(len(metrics)),
        "enabled_local_models": int(len(inventory)),
        "scorer_curve_rows": int(len(scorer_curve)),
        "matched_scorer_contrast_rows": int(len(matched_scorer)),
    }

    if args.scope == "local":
        self_metrics = metrics[metrics.get("scorer_relation", pd.Series(index=metrics.index, dtype=object)) == "self"].copy()
        self_metrics.to_csv(output / "self_detection_metrics.csv", index=False)
        generator_curve = _mean_table(self_metrics, [
            "language", "condition", "scoring_mode", "generator_scale_order",
            "generator_total_parameters_b", "generator_active_parameters_b",
            "generator_id", "generator_family", "generator_tuning", "generator_architecture",
        ])
        generator_curve.to_csv(output / "generator_size_curve_self_detection.csv", index=False)
        generator_contrasts = _generator_pair_contrasts(metrics)
        generator_contrasts.to_csv(output / "matched_base_instruct_generator_contrasts.csv", index=False)
        outputs.update({
            "self_detection_groups": int(len(self_metrics)),
            "generator_curve_rows": int(len(generator_curve)),
            "matched_generator_contrast_rows": int(len(generator_contrasts)),
        })

    (output / "scaling_analysis_summary.json").write_text(
        json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(outputs, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
