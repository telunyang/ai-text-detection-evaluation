from __future__ import annotations

import argparse
from pathlib import Path
import json
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Build source-level and condition-level Fast-DetectGPT error analyses.")
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--persistent-fraction", type=float, default=0.5)
    parser.add_argument("--near-boundary-normalized", type=float, default=0.25)
    args = parser.parse_args()

    ledger = pd.read_parquet(args.ledger)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if ledger.empty:
        raise ValueError("Error ledger is empty")

    human = ledger[ledger["label"] == 0].copy()
    ai = ledger[ledger["label"] == 1].copy()

    fp = (
        human.groupby(["language", "global_id"], dropna=False)
        .agg(
            eligible_conditions=("is_error", "size"),
            false_positive_count=("is_error", "sum"),
            mean_margin=("score_margin", "mean"),
            max_margin=("score_margin", "max"),
        )
        .reset_index()
    )
    fp["false_positive_fraction"] = fp["false_positive_count"] / fp["eligible_conditions"].clip(lower=1)
    fp["persistent"] = fp["false_positive_fraction"] >= args.persistent_fraction
    fp.sort_values(["persistent", "false_positive_fraction", "max_margin"], ascending=False).to_csv(
        output / "persistent_human_false_positives.csv", index=False
    )

    ai_source = (
        ai.groupby(["language", "global_id"], dropna=False)
        .agg(
            eligible_conditions=("is_error", "size"),
            false_negative_count=("is_error", "sum"),
            mean_margin=("score_margin", "mean"),
            min_margin=("score_margin", "min"),
        )
        .reset_index()
    )
    ai_source["false_negative_fraction"] = ai_source["false_negative_count"] / ai_source["eligible_conditions"].clip(lower=1)
    ai_source["persistent"] = ai_source["false_negative_fraction"] >= args.persistent_fraction
    ai_source.sort_values(["persistent", "false_negative_fraction", "min_margin"], ascending=[False, False, True]).to_csv(
        output / "persistent_ai_false_negatives.csv", index=False
    )

    grouping = ["language", "generator_id", "condition", "scorer_id", "scoring_mode"]
    fn = (
        ai.groupby(grouping, dropna=False)
        .agg(
            n=("is_error", "size"),
            false_negative_count=("is_error", "sum"),
            mean_score=("calibrated_score", "mean"),
            mean_margin=("score_margin", "mean"),
            mean_length_ratio=("generated_source_length_ratio", "mean") if "generated_source_length_ratio" in ai else ("is_error", "size"),
            mean_sequence_ratio=("source_generated_sequence_ratio", "mean") if "source_generated_sequence_ratio" in ai else ("is_error", "size"),
            mean_char4_jaccard=("source_generated_char4_jaccard", "mean") if "source_generated_char4_jaccard" in ai else ("is_error", "size"),
        )
        .reset_index()
    )
    fn["false_negative_rate"] = fn["false_negative_count"] / fn["n"].clip(lower=1)
    fn.sort_values("false_negative_rate", ascending=False).to_csv(output / "ai_false_negative_summary.csv", index=False)

    breakdown_columns = [
        "language", "generator_id", "generator_tuning", "condition",
        "scorer_id", "scorer_tuning", "scorer_size", "scorer_total_parameters_b",
        "scorer_active_parameters_b", "scorer_relation", "scoring_mode", "label", "error_type",
    ]
    breakdown_columns = [c for c in breakdown_columns if c in ledger]
    breakdown = ledger.groupby(breakdown_columns, dropna=False).size().rename("count").reset_index()
    breakdown.to_csv(output / "error_breakdown.csv", index=False)

    scorer_size_columns = [
        column for column in [
            "language", "generator_provider", "condition", "scoring_mode",
            "scorer_scale_order", "scorer_total_parameters_b", "scorer_active_parameters_b",
            "scorer_id", "scorer_family", "scorer_tuning", "scorer_relation", "label",
        ] if column in ledger.columns
    ]
    if scorer_size_columns:
        scorer_size = (
            ledger.groupby(scorer_size_columns, dropna=False)
            .agg(n=("is_error", "size"), error_count=("is_error", "sum"), mean_margin=("score_margin", "mean"))
            .reset_index()
        )
        scorer_size["error_rate"] = scorer_size["error_count"] / scorer_size["n"].clip(lower=1)
        scorer_size.sort_values([c for c in ["scorer_scale_order", "language", "condition"] if c in scorer_size.columns]).to_csv(
            output / "errors_by_scorer_size.csv", index=False
        )

    generator_size_columns = [
        column for column in [
            "language", "condition", "scoring_mode", "generator_scale_order",
            "generator_total_parameters_b", "generator_active_parameters_b",
            "generator_id", "generator_family", "generator_tuning", "label",
        ] if column in ledger.columns
    ]
    local_ledger = ledger[ledger.get("generator_provider", pd.Series(index=ledger.index, dtype=object)).isna()].copy()
    if generator_size_columns and not local_ledger.empty:
        generator_size = (
            local_ledger.groupby(generator_size_columns, dropna=False)
            .agg(n=("is_error", "size"), error_count=("is_error", "sum"), mean_margin=("score_margin", "mean"))
            .reset_index()
        )
        generator_size["error_rate"] = generator_size["error_count"] / generator_size["n"].clip(lower=1)
        generator_size.sort_values([c for c in ["generator_scale_order", "language", "condition"] if c in generator_size.columns]).to_csv(
            output / "errors_by_generator_size.csv", index=False
        )

    if "normalized_score_margin" in ledger:
        near = ledger[ledger["normalized_score_margin"].abs() <= args.near_boundary_normalized]
        near.groupby([c for c in grouping + ["label", "error_type"] if c in near], dropna=False).size().rename("count").reset_index().to_csv(
            output / "near_boundary_summary.csv", index=False
        )

    if "source_generated_sequence_ratio" in ledger:
        para = ai[ai["condition"].astype(str).str.contains("paraphrase")].copy()
        keep = [
            "language", "global_id", "generator_id", "scorer_id", "scoring_mode", "is_error",
            "source_generated_sequence_ratio", "source_generated_char4_jaccard",
            "generated_source_length_ratio", "score_margin", "source_text_sha256", "generated_text_sha256",
        ]
        para[[c for c in keep if c in para]].sort_values("score_margin").to_csv(
            output / "paraphrase_similarity_errors.csv", index=False
        )

    matrix = ledger.pivot_table(
        index=["language", "global_id", "label"],
        columns=["generator_id", "condition", "scorer_id", "scoring_mode"],
        values="prediction",
        aggfunc="first",
    )
    matrix.to_parquet(output / "prediction_matrix.parquet")

    condition_cols = ["generator_id", "condition", "scorer_id", "scoring_mode"]
    conditions = ledger[condition_cols].drop_duplicates().to_records(index=False)
    error_sets = {}
    for row in conditions:
        key = tuple(row)
        mask = (
            (ledger["generator_id"] == key[0])
            & (ledger["condition"] == key[1])
            & (ledger["scorer_id"] == key[2])
            & (ledger["scoring_mode"] == key[3])
            & ledger["is_error"]
        )
        error_sets[key] = set(zip(ledger.loc[mask, "language"], ledger.loc[mask, "global_id"], ledger.loc[mask, "label"]))
    keys = list(error_sets)
    disagreements = []
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            union = error_sets[left] | error_sets[right]
            inter = error_sets[left] & error_sets[right]
            disagreements.append(
                {
                    "left": "|".join(map(str, left)),
                    "right": "|".join(map(str, right)),
                    "error_jaccard": len(inter) / len(union) if union else 1.0,
                    "intersection": len(inter),
                    "union": len(union),
                }
            )
    pd.DataFrame(disagreements).to_csv(output / "error_jaccard.csv", index=False)

    summary = {
        "ledger_rows": len(ledger),
        "persistent_human_sources": int(fp["persistent"].sum()),
        "persistent_ai_sources": int(ai_source["persistent"].sum()),
        "error_conditions": len(keys),
        "near_boundary_normalized": args.near_boundary_normalized,
    }
    (output / "error_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
