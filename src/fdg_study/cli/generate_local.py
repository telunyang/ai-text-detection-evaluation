from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
import time

import pandas as pd
from tqdm import tqdm

from ..artifacts import canonical_hash
from ..checkpointing import ParquetCheckpoint, atomic_text, checkpoint_fingerprint, checkpoint_policy
from ..config import generation_semantics, load_yaml, model_by_id
from ..conditions import conditions_for_tuning
from ..generation import GenerationLengthError, generate_record, resolve_generation_parameters
from ..output_sanitization import (
    OutputSanitizationError,
    output_sanitization_config,
    output_sanitization_policy_sha256,
    sanitize_model_output,
    audit_persisted_visible_output,
)
from ..modeling import load_causal_lm, resolve_local_runtime_semantics


def parse_args():
    parser = argparse.ArgumentParser(description="Generate local Base/Instruct derivatives from YAML settings.")
    parser.add_argument("--models", required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--resume-config", default=None)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--conditions", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_cfg = load_yaml(args.models)
    hardware_cfg = load_yaml(args.hardware)
    experiment_cfg = load_yaml(args.experiment)["experiment"]
    prompt_cfg = load_yaml(args.prompts)
    resume_cfg = load_yaml(args.resume_config) if args.resume_config else {"resume": {"enabled": True}}
    entry = model_by_id(model_cfg, args.model_id)
    conditions = conditions_for_tuning(experiment_cfg, str(entry.get("tuning")), requested=args.conditions)

    data = pd.read_parquet(args.input)
    if args.limit is not None:
        data = data.head(args.limit)
    required = {"global_id", "content"}
    if not required.issubset(data.columns):
        raise ValueError(f"Input requires columns {sorted(required)}")

    output = Path(args.output)
    cp_policy = checkpoint_policy(resume_cfg, "local_generation")
    generation_view = generation_semantics(experiment_cfg, "local")
    model_semantics = {key: value for key, value in entry.items() if key != "_config_path"}
    runtime_semantics = resolve_local_runtime_semantics(entry, hardware_cfg)
    generation_semantics_sha256 = canonical_hash({
        "generation": generation_view, "model": model_semantics, "runtime": runtime_semantics,
        "prompts": prompt_cfg,
    })
    sanitization_policy = output_sanitization_config(experiment_cfg)
    sanitization_policy_sha256 = output_sanitization_policy_sha256(experiment_cfg)
    legacy_generation_view = dict(generation_view)
    legacy_generation_view.pop("output_sanitization", None)
    legacy_generation_semantics_sha256s = {
        canonical_hash({
            "generation": legacy_generation_view, "model": model_semantics, "runtime": runtime_semantics,
            "prompts": prompt_cfg,
        })
    }
    # The immediately preceding GPT-OSS configuration used the unsupported
    # enable_thinking=false option. Preserve clean completed rows while migrating
    # them to reasoning_effort=low and dropping the stored raw Harmony payload.
    if str(entry.get("family") or "").lower() == "gpt-oss":
        legacy_model_semantics = copy.deepcopy(model_semantics)
        legacy_model_semantics.setdefault("chat", {})["template_options"] = {"enable_thinking": False}
        legacy_generation_semantics_sha256s.add(canonical_hash({
            "generation": legacy_generation_view, "model": legacy_model_semantics,
            "runtime": runtime_semantics, "prompts": prompt_cfg,
        }))
    fingerprint, fingerprint_payload = checkpoint_fingerprint(
        stage="local_generation",
        config_paths=[entry.get("_config_path", args.models), args.hardware, args.prompts],
        input_paths=[],
        parameters={
            "checkpoint_schema": 4,
            "model_id": args.model_id,
            "conditions": conditions,
            "generation_semantics": generation_view,
            "model_semantics": model_semantics,
            "runtime_semantics": runtime_semantics,
        },
    )
    source_records = data.to_dict("records")
    source_by_id = {str(row["global_id"]): row for row in source_records}

    def validate_resumable_row(row: dict) -> bool | dict:
        gid = str(row.get("global_id") or "")
        source = source_by_id.get(gid)
        condition = str(row.get("condition") or "")
        if source is None or condition not in conditions:
            return False
        if str(row.get("status") or "") != "ok":
            return False
        if (
            str(row.get("source_text") or "").strip() != str(source.get("content") or "").strip()
            or str(row.get("generator_id") or "") != str(args.model_id)
            or row.get("language") != source.get("language")
            or row.get("split") != source.get("split")
        ):
            return False

        recorded_hash = str(row.get("generation_semantics_sha256") or "")
        if recorded_hash != generation_semantics_sha256 and recorded_hash not in legacy_generation_semantics_sha256s:
            return False
        if (
            recorded_hash in legacy_generation_semantics_sha256s
            and not bool(sanitization_policy["migrate_legacy_clean_rows"])
        ):
            return False

        def clean_text(value) -> str:
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return ""
            return str(value).strip()

        visible = (
            clean_text(row.get("generated_text"))
            if condition == "instruct_paraphrase"
            else clean_text(row.get("generated_continuation"))
        )
        raw_stored = clean_text(row.get("raw_generated_text"))
        migration_required = recorded_hash != generation_semantics_sha256 or bool(raw_stored)
        try:
            if migration_required:
                migrated_sanitization = audit_persisted_visible_output(
                    visible,
                    legacy_raw_text=raw_stored or None,
                    family=str(entry.get("family") or ""),
                    policy=sanitization_policy,
                )
            else:
                audited_visible = sanitize_model_output(
                    visible,
                    family=str(entry.get("family") or ""),
                    policy=sanitization_policy,
                )
                if audited_visible.text.strip() != visible:
                    return False
                migrated_sanitization = None
        except OutputSanitizationError:
            return False
        if condition != "instruct_paraphrase":
            recorded_full = clean_text(row.get("generated_text"))
            # Whitespace joining can differ across scripts; only require the stored
            # continuation to be a suffix of the full generated document.
            if visible and not recorded_full.endswith(visible):
                return False

        migrated = dict(row)
        migrated.pop("raw_generated_text", None)
        legacy_count = migrated.pop("raw_generated_token_count", None)
        if "pre_truncation_generated_token_count" not in migrated and legacy_count is not None:
            migrated["pre_truncation_generated_token_count"] = legacy_count
        if migrated_sanitization is not None:
            migrated.update(migrated_sanitization)
            migrated["output_sanitization_policy_sha256"] = sanitization_policy_sha256
            migrated["generation_semantics_sha256"] = generation_semantics_sha256
        return migrated


    checkpoint = ParquetCheckpoint(
        output=output,
        key_columns=("global_id", "condition"),
        fingerprint=fingerprint,
        fingerprint_payload=fingerprint_payload,
        enabled=cp_policy["enabled"],
        checkpoint_every=cp_policy["checkpoint_every"],
        retry_non_ok=cp_policy["retry_non_ok"],
        migration_safety_enabled=cp_policy["migration_safety_enabled"],
        backup_before_migration=cp_policy["backup_before_migration"],
        max_stale_rejection_fraction=cp_policy["max_stale_rejection_fraction"],
        minimum_stale_rows_for_abort=cp_policy["minimum_stale_rows_for_abort"],
        on_excess_stale_rejection=cp_policy["on_excess_stale_rejection"],
        backup_directory_name=cp_policy["backup_directory_name"],
        state_extra={
            "model_id": args.model_id, "stage_type": "local_generation",
            "generation_semantics_sha256": generation_semantics_sha256,
            "output_sanitization_policy_sha256": sanitization_policy_sha256,
            "current_input_rows": len(source_records), "input_path": str(args.input),
        },
    )
    checkpoint.load(allow_migration=True, row_validator=validate_resumable_row)
    resumed_rows = checkpoint.loaded_rows
    pending_items = max(0, len(source_records) * len(conditions) - resumed_rows)
    started = time.perf_counter()
    print(json.dumps({
        "resume_plan": "local_generation",
        "input_rows": len(source_records),
        "conditions": len(conditions),
        "reused_rows": resumed_rows,
        "rejected_non_ok_rows": checkpoint.rejected_non_ok_rows,
        "rejected_stale_rows": checkpoint.rejected_stale_rows,
        "pending_items": pending_items,
        "resume_mode": checkpoint.resume_mode,
    }, ensure_ascii=False))

    if pending_items == 0:
        frame = checkpoint.finalize(extra={"attempted_items_this_run": 0})
        requested_backend = str(runtime_semantics.get("attention_backend") or "")
        resolved_backend = (
            str(frame.iloc[0].get("resolved_attention_backend") or requested_backend)
            if not frame.empty else requested_backend
        )
        summary = {
            "model_id": args.model_id,
            "hf_name": entry["hf_name"],
            "hardware_profile": entry.get("hardware_profile"),
            "requested_attention_backend": requested_backend,
            "resolved_attention_backend": resolved_backend,
            "runtime_semantics": runtime_semantics,
            "conditions": conditions,
            "input": args.input,
            "output": str(output),
            "rows": len(frame),
            "ok_rows": int((frame.get("status", pd.Series(dtype=str)) == "ok").sum()),
            "error_rows": int((frame.get("status", pd.Series(dtype=str)) != "ok").sum()),
            "short_generation_rows": int((frame.get("error_type", pd.Series(dtype=str)) == "short_generation").sum()),
            "total_generation_attempts": int(pd.to_numeric(frame.get("generation_attempts", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()),
            "resumed_ok_rows": resumed_rows,
            "resume_mode": checkpoint.resume_mode,
            "rejected_non_ok_rows": checkpoint.rejected_non_ok_rows,
            "rejected_stale_rows": checkpoint.rejected_stale_rows,
            "generation_semantics_sha256": generation_semantics_sha256,
            "output_sanitization_policy_sha256": sanitization_policy_sha256,
            "attempted_items_this_run": 0,
            "checkpoint_path": str(checkpoint.state_path),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_text(output.with_suffix(".summary.json"), json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    loaded = load_causal_lm(entry, hardware_cfg)
    prefix_tokens = int(experiment_cfg["generation"]["prefix"]["fixed_tokens"])
    base_seed = int(experiment_cfg.get("seed", 0))
    attempted_items = 0
    try:
        for source_index, source_row in enumerate(tqdm(source_records, desc=f"generate:{args.model_id}")):
            for condition in conditions:
                item_key = (source_row["global_id"], condition)
                if checkpoint.has(item_key):
                    continue
                attempted_items += 1
                decoding = resolve_generation_parameters(experiment_cfg, entry, condition)
                seed = int(decoding.get("seed", base_seed)) + source_index
                try:
                    record = generate_record(
                        loaded=loaded,
                        source=source_row,
                        condition=condition,
                        prefix_tokens=prefix_tokens,
                        decoding=decoding,
                        seed=seed,
                        prompt_config=prompt_cfg,
                        model_entry=entry,
                        experiment=experiment_cfg,
                    )
                    record["generation_semantics_sha256"] = generation_semantics_sha256
                except Exception as exc:
                    details = dict(getattr(exc, "details", {}) or {})
                    record = {
                        "global_id": source_row["global_id"],
                        "language": source_row.get("language"),
                        "split": source_row.get("split"),
                        "source_text": source_row["content"],
                        "generator_id": args.model_id,
                        "generator_name": entry["hf_name"],
                        "generator_family": entry.get("family"),
                        "generator_tuning": entry.get("tuning"),
                        "generator_architecture": entry.get("architecture"),
                        "generator_size_label": entry.get("size_label"),
                        "generator_total_parameters_b": entry.get("total_parameters_b"),
                        "generator_active_parameters_b": entry.get("active_parameters_b"),
                        "generator_scale_order": entry.get("scale_order"),
                        "generator_matched_pair_id": entry.get("matched_pair_id"),
                        "condition": condition,
                        "seed": seed,
                        "generation_parameters_json": json.dumps(decoding, ensure_ascii=False, sort_keys=True),
                        "requested_attention_backend": loaded.requested_attention_backend,
                        "resolved_attention_backend": loaded.resolved_attention_backend,
                        "generation_semantics_sha256": generation_semantics_sha256,
                        "status": "error",
                        "error_type": (
                            "short_generation" if isinstance(exc, GenerationLengthError)
                            else "output_sanitization" if isinstance(exc, OutputSanitizationError)
                            else "generation_exception"
                        ),
                        "error": repr(exc),
                        **details,
                    }
                checkpoint.add(record)
    except KeyboardInterrupt:
        checkpoint.flush(status="interrupted")
        raise
    except Exception:
        checkpoint.flush(status="failed")
        raise
    finally:
        loaded.close()

    frame = checkpoint.finalize(extra={"attempted_items_this_run": attempted_items})
    summary = {
        "model_id": args.model_id,
        "hf_name": entry["hf_name"],
        "hardware_profile": entry.get("hardware_profile"),
        "requested_attention_backend": loaded.requested_attention_backend,
        "resolved_attention_backend": loaded.resolved_attention_backend,
        "runtime_semantics": runtime_semantics,
        "conditions": conditions,
        "input": args.input,
        "output": str(output),
        "rows": len(frame),
        "ok_rows": int((frame.get("status", pd.Series(dtype=str)) == "ok").sum()),
        "error_rows": int((frame.get("status", pd.Series(dtype=str)) != "ok").sum()),
        "short_generation_rows": int((frame.get("error_type", pd.Series(dtype=str)) == "short_generation").sum()),
        "total_generation_attempts": int(pd.to_numeric(frame.get("generation_attempts", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()),
        "resumed_ok_rows": resumed_rows,
        "resume_mode": checkpoint.resume_mode,
        "rejected_non_ok_rows": checkpoint.rejected_non_ok_rows,
        "rejected_stale_rows": checkpoint.rejected_stale_rows,
        "generation_semantics_sha256": generation_semantics_sha256,
        "output_sanitization_policy_sha256": sanitization_policy_sha256,
        "attempted_items_this_run": attempted_items,
        "checkpoint_path": str(checkpoint.state_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_text(output.with_suffix(".summary.json"), json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    # Row-level failures are resolved by the configured common-cohort gate.
    # Successful rows remain checkpointed and failed rows are retried on the next run.


if __name__ == "__main__":
    main()
