from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json

import pandas as pd

from .checkpointing import atomic_text


COHORT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CohortArtifacts:
    manifest: Path
    selected_sources: Path
    failure_report: Path
    summary: Path


def generation_root(experiment: dict[str, Any]) -> dict[str, Any]:
    root = experiment.get("generation")
    if not isinstance(root, dict):
        raise ValueError("experiment.generation must be configured")
    return dict(root)


def length_alignment_config(experiment: dict[str, Any]) -> dict[str, Any]:
    root = generation_root(experiment)
    value = root.get("length_alignment")
    if not isinstance(value, dict):
        raise ValueError("experiment.generation.length_alignment must be configured")
    return dict(value)


def completion_policy(experiment: dict[str, Any], scope: str) -> dict[str, Any]:
    root = generation_root(experiment)
    completion = root.get("completion")
    if not isinstance(completion, dict):
        raise ValueError("experiment.generation.completion must be configured")
    raw = completion.get(scope)
    if not isinstance(raw, dict):
        raise ValueError(f"experiment.generation.completion.{scope} must be configured")

    required = {
        "enabled", "require_exact_target_count", "require_exact_length",
        "require_all_required_cells", "max_failure_rate_per_model_condition",
        "failure_rate_scope", "on_isolated_failure", "on_systematic_failure",
        "selection_order",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(
            f"experiment.generation.completion.{scope} missing settings: {missing}"
        )
    action = str(raw["on_systematic_failure"])
    if action not in {"error", "exclude_model_condition"}:
        raise ValueError(
            f"generation.completion.{scope}.on_systematic_failure must be "
            "error or exclude_model_condition"
        )
    if str(raw["on_isolated_failure"]) != "common_reserve":
        raise ValueError(
            f"generation.completion.{scope}.on_isolated_failure must be common_reserve"
        )
    if str(raw["failure_rate_scope"]) != "language_split":
        raise ValueError(
            f"generation.completion.{scope}.failure_rate_scope must be language_split"
        )
    if not bool(raw["require_all_required_cells"]):
        raise ValueError(
            f"generation.completion.{scope}.require_all_required_cells must be true"
        )
    if not bool(raw["require_exact_target_count"]):
        raise ValueError(
            f"generation.completion.{scope}.require_exact_target_count must be true"
        )
    threshold = float(raw["max_failure_rate_per_model_condition"])
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"generation.completion.{scope}.max_failure_rate_per_model_condition must be in [0, 1]"
        )
    order = list(raw["selection_order"] or [])
    if not order:
        raise ValueError(f"generation.completion.{scope}.selection_order must not be empty")
    return {
        "enabled": bool(raw["enabled"]),
        "require_exact_target_count": True,
        "require_exact_length": bool(raw["require_exact_length"]),
        "require_all_required_cells": True,
        "max_failure_rate_per_model_condition": threshold,
        "failure_rate_scope": "language_split",
        "on_isolated_failure": "common_reserve",
        "on_systematic_failure": action,
        "selection_order": order,
    }


def selected_ids_from_manifest(path: str | Path) -> set[str]:
    frame = pd.read_parquet(path, columns=["global_id", "selected"])
    selected = frame[frame["selected"].astype(bool)]
    return set(selected["global_id"].astype(str))


def filter_to_manifest(data: pd.DataFrame, manifest_path: str | Path | None) -> pd.DataFrame:
    if not manifest_path:
        return data
    selected = selected_ids_from_manifest(manifest_path)
    result = data[data["global_id"].astype(str).isin(selected)].copy()
    missing = selected - set(result["global_id"].astype(str))
    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} selected cohort IDs from {manifest_path}; "
            f"examples={sorted(missing)[:5]}"
        )
    return result


def _cell_id(frame: pd.DataFrame, path: Path) -> tuple[str, str, str]:
    if frame.empty:
        raise ValueError(f"Generation artifact is empty: {path}")
    generator_values = frame["generator_id"].dropna().astype(str).unique().tolist()
    condition_values = frame["condition"].dropna().astype(str).unique().tolist()
    provider_values = (
        frame["generator_provider"].dropna().astype(str).unique().tolist()
        if "generator_provider" in frame.columns else []
    )
    if len(generator_values) != 1 or len(condition_values) != 1:
        raise ValueError(
            f"Generation artifact must contain one generator and condition: {path}; "
            f"generators={generator_values}, conditions={condition_values}"
        )
    provider = provider_values[0] if len(provider_values) == 1 else "local"
    return generator_values[0], condition_values[0], provider


def _row_success(frame: pd.DataFrame, require_exact_length: bool) -> pd.Series:
    ok = frame.get("status", pd.Series("ok", index=frame.index)).astype(str).eq("ok")
    ok &= frame.get("generated_text", pd.Series("", index=frame.index)).fillna("").astype(str).str.strip().ne("")
    if require_exact_length:
        if "exact_target_token_match" in frame.columns:
            ok &= frame["exact_target_token_match"].fillna(False).astype(bool)
        elif "length_match_status" in frame.columns:
            ok &= frame["length_match_status"].fillna("").astype(str).eq("exact")
        else:
            raise ValueError("Generation artifact lacks exact-length status columns")
    return ok


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def build_common_cohort(
    *,
    sources_path: str | Path,
    generation_paths: Iterable[str | Path],
    targets_per_language: dict[str, int],
    experiment: dict[str, Any],
    scope: str,
    output_dir: str | Path,
) -> CohortArtifacts:
    policy = completion_policy(experiment, scope)
    if not policy["enabled"]:
        raise ValueError(f"Cohort completion is disabled for scope={scope}")

    sources_path = Path(sources_path)
    output_dir = Path(output_dir)
    artifacts = CohortArtifacts(
        manifest=output_dir / "cohort_manifest.parquet",
        selected_sources=output_dir / "selected_sources.parquet",
        failure_report=output_dir / "generation_failure_report.parquet",
        summary=output_dir / "cohort_summary.json",
    )
    sources = pd.read_parquet(sources_path)
    required_source_columns = {"global_id", "language", "split", "content"}
    missing_source = required_source_columns - set(sources.columns)
    if missing_source:
        raise ValueError(f"Cohort sources missing columns: {sorted(missing_source)}")
    if sources["global_id"].astype(str).duplicated().any():
        raise ValueError("Cohort sources contain duplicate global_id values")
    sources = sources.copy()
    sources["global_id"] = sources["global_id"].astype(str)
    source_ids = set(sources["global_id"])

    generation_paths = [Path(path) for path in generation_paths]
    if not generation_paths:
        raise ValueError(f"No generation artifacts supplied for scope={scope}")

    success_by_cell: dict[str, set[str]] = {}
    cell_metadata: dict[str, dict[str, Any]] = {}
    failure_rows: list[dict[str, Any]] = []
    systematic_cells: set[str] = set()

    for path in generation_paths:
        frame = pd.read_parquet(path)
        needed = {"global_id", "language", "split", "generator_id", "condition", "status", "generated_text"}
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"Generation artifact {path} missing columns: {sorted(missing)}")
        if frame["global_id"].astype(str).duplicated().any():
            raise ValueError(f"Generation artifact contains duplicate global_id values: {path}")
        generator_id, condition, provider = _cell_id(frame, path)
        cell = f"{generator_id}::{condition}"
        if cell in success_by_cell:
            raise ValueError(f"Duplicate generation cell supplied: {cell}")
        frame = frame.copy()
        frame["global_id"] = frame["global_id"].astype(str)
        foreign = set(frame["global_id"]) - source_ids
        if foreign:
            raise ValueError(f"Generation artifact {path} contains IDs outside the candidate source pool")
        if "source_text" not in frame.columns:
            raise ValueError(f"Generation artifact {path} missing source_text")
        expected_text = sources.set_index("global_id")["content"].fillna("").astype(str).str.strip()
        observed_text = frame.set_index("global_id")["source_text"].fillna("").astype(str).str.strip()
        mismatched = [gid for gid in observed_text.index if observed_text.loc[gid] != expected_text.loc[gid]]
        if mismatched:
            raise ValueError(
                f"Generation artifact {path} has source_text mismatches; examples={mismatched[:5]}"
            )
        success_mask = _row_success(frame, bool(policy["require_exact_length"]))
        successful = set(frame.loc[success_mask, "global_id"])
        success_by_cell[cell] = successful
        cell_metadata[cell] = {
            "cell_id": cell,
            "generator_id": generator_id,
            "condition": condition,
            "provider": provider,
            "path": str(path),
        }

        status_by_id = dict(zip(frame["global_id"], success_mask.astype(bool)))
        for (language, split), source_group in sources.groupby(["language", "split"], sort=True):
            ids = source_group["global_id"].tolist()
            successes = sum(bool(status_by_id.get(gid, False)) for gid in ids)
            attempted = len(ids)
            failures = attempted - successes
            rate = failures / attempted if attempted else 0.0
            row = {
                **cell_metadata[cell],
                "language": str(language),
                "split": str(split),
                "candidate_rows": attempted,
                "successful_rows": successes,
                "failed_or_missing_rows": failures,
                "failure_rate": rate,
                "threshold": policy["max_failure_rate_per_model_condition"],
                "systematic_failure": rate > policy["max_failure_rate_per_model_condition"],
            }
            failure_rows.append(row)
            if row["systematic_failure"]:
                systematic_cells.add(cell)

    excluded_cells: set[str] = set()
    if systematic_cells:
        if policy["on_systematic_failure"] == "error":
            excluded_cells = set()
        else:
            excluded_cells = set(systematic_cells)
    active_cells = [cell for cell in success_by_cell if cell not in excluded_cells]
    if not active_cells:
        raise ValueError(f"Every {scope} model-condition cell was excluded as systematic failure")

    required_count = len(active_cells)
    success_counts = {
        gid: sum(gid in success_by_cell[cell] for cell in active_cells)
        for gid in source_ids
    }
    complete_ids = {gid for gid, count in success_counts.items() if count == required_count}

    order_columns = [column for column in policy["selection_order"] if column in sources.columns]
    if "global_id" not in order_columns:
        order_columns.append("global_id")
    selected_ids: set[str] = set()
    shortages: list[dict[str, Any]] = []
    target_counts = {str(key): int(value) for key, value in targets_per_language.items()}
    for (language, split), group in sources.groupby(["language", "split"], sort=True):
        target = int(target_counts.get(str(split), 0))
        if target < 1:
            raise ValueError(f"Target count for split={split} must be >= 1")
        eligible = group[group["global_id"].isin(complete_ids)].sort_values(order_columns, kind="mergesort")
        selected_group = eligible.head(target)
        selected_ids.update(selected_group["global_id"].tolist())
        if len(selected_group) != target:
            shortages.append({
                "language": str(language),
                "split": str(split),
                "target": target,
                "complete_candidates": len(eligible),
                "shortfall": target - len(selected_group),
            })

    manifest = sources.copy()
    manifest["cohort_schema_version"] = COHORT_SCHEMA_VERSION
    manifest["cohort_scope"] = scope
    manifest["selected"] = manifest["global_id"].isin(selected_ids)
    manifest["complete_required_matrix"] = manifest["global_id"].isin(complete_ids)
    manifest["successful_required_cells"] = manifest["global_id"].map(success_counts).astype(int)
    manifest["required_cells"] = required_count
    manifest["candidate_rank_within_language_split"] = (
        manifest.sort_values(["language", "split", *order_columns], kind="mergesort")
        .groupby(["language", "split"], sort=False)
        .cumcount()
        .reindex(manifest.index)
        .astype(int)
    )
    manifest["selected_rank_within_language_split"] = pd.Series(pd.NA, index=manifest.index, dtype="Int64")
    selected_order = manifest[manifest["selected"]].sort_values(
        ["language", "split", *order_columns], kind="mergesort"
    )
    selected_ranks = selected_order.groupby(["language", "split"], sort=False).cumcount()
    manifest.loc[selected_order.index, "selected_rank_within_language_split"] = selected_ranks.astype("Int64")
    manifest["exclusion_reason"] = ""
    manifest.loc[~manifest["complete_required_matrix"], "exclusion_reason"] = "incomplete_generation_matrix"
    manifest.loc[manifest["complete_required_matrix"] & ~manifest["selected"], "exclusion_reason"] = "reserve_not_needed"
    manifest["excluded_systematic_cells_json"] = json.dumps(sorted(excluded_cells), ensure_ascii=False)

    failure_report = pd.DataFrame(failure_rows).sort_values(
        ["generator_id", "condition", "language", "split"], kind="mergesort"
    )
    selected_sources = sources[sources["global_id"].isin(selected_ids)].copy()
    selected_sources = selected_sources.sort_values(["language", "split", *order_columns], kind="mergesort")

    _atomic_parquet(manifest, artifacts.manifest)
    _atomic_parquet(selected_sources, artifacts.selected_sources)
    _atomic_parquet(failure_report, artifacts.failure_report)

    summary = {
        "cohort_schema_version": COHORT_SCHEMA_VERSION,
        "scope": scope,
        "sources": str(sources_path),
        "generation_artifacts": [str(path) for path in generation_paths],
        "policy": policy,
        "target_count_per_language": target_counts,
        "candidate_rows": len(sources),
        "selected_rows": len(selected_sources),
        "required_cells": [cell_metadata[cell] for cell in active_cells],
        "systematic_failure_cells": [cell_metadata[cell] for cell in sorted(systematic_cells)],
        "excluded_systematic_cells": [cell_metadata[cell] for cell in sorted(excluded_cells)],
        "shortages": shortages,
        "status": "error" if shortages or (systematic_cells and policy["on_systematic_failure"] == "error") else "ok",
    }
    atomic_text(artifacts.summary, json.dumps(summary, indent=2, ensure_ascii=False))

    if systematic_cells and policy["on_systematic_failure"] == "error":
        raise RuntimeError(
            f"{scope} generation has systematic failures above the configured threshold in "
            f"{len(systematic_cells)} model-condition cells. See {artifacts.failure_report}."
        )
    if shortages and policy["require_exact_target_count"]:
        raise RuntimeError(
            f"{scope} common cohort cannot reach the configured exact target count; "
            f"shortages={shortages}. Add reserve candidates or repair generation failures."
        )
    return artifacts
