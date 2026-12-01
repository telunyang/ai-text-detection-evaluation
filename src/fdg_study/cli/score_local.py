from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import time
import hashlib
from difflib import SequenceMatcher

import pandas as pd
from tqdm import tqdm

from ..artifacts import canonical_hash
from ..checkpointing import ParquetCheckpoint, atomic_text, checkpoint_fingerprint, checkpoint_policy
from ..config import load_yaml, model_by_id, scoring_semantics
from ..cohorts import filter_to_manifest
from ..conditions import scoring_modes_for_record
from ..fdg import score_plain_text, score_target_with_context
from ..generation import apply_chat_template, raw_context
from ..modeling import load_causal_lm, resolve_local_runtime_semantics



def _char_ngram_jaccard(left: str, right: str, n: int = 4) -> float:
    def grams(text: str) -> set[str]:
        compact = "".join(str(text).split())
        return {compact[i:i+n] for i in range(max(0, len(compact)-n+1))}
    a, b = grams(left), grams(right)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a | b) else 0.0


def _text_hashes(record: dict) -> dict:
    source = str(record.get("source_text") or "")
    generated = str(record.get("generated_text") or "")
    return {
        "source_text_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "generated_text_sha256": hashlib.sha256(generated.encode("utf-8")).hexdigest(),
    }


def _text_diagnostics(record: dict) -> dict:
    source = str(record.get("source_text") or "")
    generated = str(record.get("generated_text") or "")
    return {
        **_text_hashes(record),
        "source_char_count": len(source),
        "generated_char_count": len(generated),
        "generated_source_length_ratio": len(generated) / max(1, len(source)),
        "source_generated_sequence_ratio": SequenceMatcher(None, source, generated, autojunk=False).ratio(),
        "source_generated_char4_jaccard": _char_ngram_jaccard(source, generated, 4),
    }


def _scorer_relation(record: dict, scorer: dict) -> str:
    generator_id = str(record.get("generator_id") or "")
    scorer_id = str(scorer.get("id") or "")
    if generator_id and generator_id == scorer_id:
        return "self"
    generator_pair = record.get("generator_matched_pair_id")
    scorer_pair = scorer.get("matched_pair_id")
    if generator_pair and scorer_pair and generator_pair == scorer_pair:
        return "matched_base_instruct"
    if record.get("generator_family") and record.get("generator_family") == scorer.get("family"):
        return "same_family_cross_size"
    return "cross_family"

FEATURE_KEYS = [
    "fdg_discrepancy", "fdg_raw_gap", "fdg_denom", "token_count_used",
    "ll_mean", "ll_std", "ref_mean", "ref_std", "var_mean", "var_std",
    "entropy_max", "entropy_min",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Score generated records with a local Fast-DetectGPT scorer.")
    parser.add_argument("--models", required=True)
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--resume-config", default=None)
    parser.add_argument("--scorer-id", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--cohort-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--modes", nargs="*", default=None)
    parser.add_argument("--save-token-details", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def append_score(rows, base, label, mode, result, save_tokens):
    if result is None:
        return
    out = dict(base)
    out.update({"label": label, "source_label": "ai" if label == 1 else "human", "scoring_mode": mode})
    for key in FEATURE_KEYS:
        out[key] = result.get(key)
    if save_tokens:
        out["token_contributions_json"] = json.dumps(result.get("token_contributions", []))
    rows.append(out)


def _usable_modes(experiment_cfg: dict, record: dict, requested_modes: list[str] | None) -> list[str]:
    modes = scoring_modes_for_record(
        experiment_cfg, record.get("generator_tuning"), requested=requested_modes
    )
    is_continuation = "continuation" in str(record.get("condition") or "")
    return [
        mode for mode in modes
        if mode == "full_plain" or (is_continuation and mode in {"suffix_plain", "context_aligned"})
    ]


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model_cfg = load_yaml(args.models)
    hardware_cfg = load_yaml(args.hardware)
    experiment_cfg = load_yaml(args.experiment)["experiment"]
    resume_cfg = load_yaml(args.resume_config) if args.resume_config else {"resume": {"enabled": True}}
    entry = model_by_id(model_cfg, args.scorer_id)
    data = pd.read_parquet(args.input)
    data = filter_to_manifest(data, args.cohort_manifest)
    data = data[data.get("status", "ok") == "ok"] if "status" in data.columns else data
    if args.limit is not None:
        data = data.head(args.limit)
    requested_modes = args.modes
    max_length = int((entry.get("scoring") or {}).get("max_length", experiment_cfg.get("length", {}).get("max_tokens", 850)))

    output = Path(args.output)
    cp_policy = checkpoint_policy(resume_cfg, "scoring")
    scope = "local"
    scoring_view = scoring_semantics(experiment_cfg, scope)
    scorer_semantics = {key: value for key, value in entry.items() if key != "_config_path"}
    runtime_semantics = resolve_local_runtime_semantics(entry, hardware_cfg)
    scoring_semantics_sha256 = canonical_hash({
        "scoring": scoring_view, "scorer": scorer_semantics, "runtime": runtime_semantics,
        "requested_modes": requested_modes, "save_token_details": bool(args.save_token_details),
        "max_length": max_length,
    })
    fingerprint, fingerprint_payload = checkpoint_fingerprint(
        stage="fast_detectgpt_scoring",
        config_paths=[entry.get("_config_path", args.models), args.hardware],
        input_paths=[args.cohort_manifest],
        parameters={
            "checkpoint_schema": 3,
            "scorer_id": args.scorer_id,
            "scope": scope,
            "scoring_semantics": scoring_view,
            "requested_modes": requested_modes,
            "save_token_details": args.save_token_details,
            "max_length": max_length,
            "cohort_manifest": str(args.cohort_manifest),
            "scorer_semantics": scorer_semantics,
            "runtime_semantics": runtime_semantics,
        },
    )
    input_records = data.to_dict("records")
    record_by_id = {str(record["global_id"]): record for record in input_records}

    def validate_resumable_row(row: dict) -> bool | dict:
        record = record_by_id.get(str(row.get("global_id") or ""))
        if record is None or str(row.get("scorer_id") or "") != str(args.scorer_id):
            return False
        if str(row.get("scoring_semantics_sha256") or "") != scoring_semantics_sha256:
            return False
        modes = _usable_modes(experiment_cfg, record, requested_modes)
        if str(row.get("scoring_mode") or "") not in modes or int(row.get("label", -1)) not in (0, 1):
            return False
        diagnostics = _text_hashes(record)
        if (
            str(row.get("source_text_sha256") or "") != diagnostics["source_text_sha256"]
            or str(row.get("generated_text_sha256") or "") != diagnostics["generated_text_sha256"]
        ):
            return False
        return row

    checkpoint = ParquetCheckpoint(
        output=output,
        key_columns=("global_id", "label", "scoring_mode"),
        fingerprint=fingerprint,
        fingerprint_payload=fingerprint_payload,
        enabled=cp_policy["enabled"],
        checkpoint_every=cp_policy["checkpoint_every"],
        retry_non_ok=False,
        migration_safety_enabled=cp_policy["migration_safety_enabled"],
        backup_before_migration=cp_policy["backup_before_migration"],
        max_stale_rejection_fraction=cp_policy["max_stale_rejection_fraction"],
        minimum_stale_rows_for_abort=cp_policy["minimum_stale_rows_for_abort"],
        on_excess_stale_rejection=cp_policy["on_excess_stale_rejection"],
        backup_directory_name=cp_policy["backup_directory_name"],
        state_extra={
            "scorer_id": args.scorer_id, "stage_type": "fast_detectgpt_scoring",
            "scoring_semantics_sha256": scoring_semantics_sha256,
            "current_input_rows": len(input_records), "input_path": str(args.input),
            "cohort_manifest": str(args.cohort_manifest),
        },
    )
    print("[RESUME] Reading and validating saved score rows on CPU...", flush=True)
    checkpoint.load(allow_migration=True, row_validator=validate_resumable_row)
    resumed_rows = checkpoint.loaded_rows
    print(json.dumps({
        "resume_plan": "fast_detectgpt_scoring",
        "input_records": len(input_records),
        "reused_score_rows": resumed_rows,
        "rejected_non_ok_rows": checkpoint.rejected_non_ok_rows,
        "rejected_stale_rows": checkpoint.rejected_stale_rows,
        "resume_mode": checkpoint.resume_mode,
    }, ensure_ascii=False), flush=True)

    loaded = None
    started = time.perf_counter()
    attempted_records = 0
    try:
        for record in tqdm(input_records, desc=f"score:{args.scorer_id}"):
            modes = _usable_modes(experiment_cfg, record, requested_modes)
            expected_keys = [
                (record["global_id"], label, mode)
                for mode in modes for label in (0, 1)
            ]
            if expected_keys and all(checkpoint.has(key) for key in expected_keys):
                continue
            if loaded is None:
                print(f"[MODEL] Loading {args.scorer_id} for missing scores...", flush=True)
                loaded = load_causal_lm(entry, hardware_cfg)
            # An interrupted record may have only some modes. Recompute that one
            # record atomically instead of mixing old and new scorer outputs.
            checkpoint.remove_prefix((record["global_id"],))
            attempted_records += 1
            base = {
                "global_id": record["global_id"],
                "language": record.get("language"),
                "split": record.get("split"),
                "generator_id": record.get("generator_id"),
                "generator_name": record.get("generator_name"),
                "generator_family": record.get("generator_family"),
                "generator_tuning": record.get("generator_tuning"),
                "generator_architecture": record.get("generator_architecture"),
                "generator_size_label": record.get("generator_size_label"),
                "generator_total_parameters_b": record.get("generator_total_parameters_b"),
                "generator_active_parameters_b": record.get("generator_active_parameters_b"),
                "generator_scale_order": record.get("generator_scale_order"),
                "generator_matched_pair_id": record.get("generator_matched_pair_id"),
                "condition": record.get("condition"),
                "seed": record.get("seed"),
                "scorer_id": args.scorer_id,
                "scorer_name": entry["hf_name"],
                "scorer_tuning": entry.get("tuning"),
                "scorer_family": entry.get("family"),
                "scorer_architecture": entry.get("architecture"),
                "scorer_size": entry.get("size_label"),
                "scorer_size_label": entry.get("size_label"),
                "scorer_total_parameters_b": entry.get("total_parameters_b"),
                "scorer_active_parameters_b": entry.get("active_parameters_b"),
                "scorer_scale_order": entry.get("scale_order"),
                "scorer_matched_pair_id": entry.get("matched_pair_id"),
                "scorer_relation": _scorer_relation(record, entry),
                "scorer_requested_attention_backend": loaded.requested_attention_backend,
                "scorer_resolved_attention_backend": loaded.resolved_attention_backend,
                "generator_provider": record.get("generator_provider"),
                "resolved_model": record.get("resolved_model"),
                "generation_seconds": record.get("generation_seconds"),
                "generated_token_count": record.get("generated_token_count"),
                "reasoning_tokens": record.get("reasoning_tokens"),
                "estimated_api_usd": record.get("estimated_api_usd"),
                "scoring_semantics_sha256": scoring_semantics_sha256,
            }
            base.update(_text_diagnostics(record))
            condition = str(record.get("condition"))
            is_continuation = "continuation" in condition
            record_rows: list[dict] = []

            if "full_plain" in modes:
                append_score(record_rows, base, 0, "full_plain", score_plain_text(loaded, record["source_text"], max_length), args.save_token_details)
                append_score(record_rows, base, 1, "full_plain", score_plain_text(loaded, record["generated_text"], max_length), args.save_token_details)

            if "suffix_plain" in modes and is_continuation:
                append_score(record_rows, base, 0, "suffix_plain", score_plain_text(loaded, record["human_suffix"], max_length), args.save_token_details)
                append_score(record_rows, base, 1, "suffix_plain", score_plain_text(loaded, record["generated_continuation"], max_length), args.save_token_details)

            if "context_aligned" in modes and is_continuation:
                same_model = str(record.get("generator_id")) == args.scorer_id
                if same_model and record.get("context_ids_json"):
                    context_ids = json.loads(record["context_ids_json"])
                else:
                    if condition == "base_raw_continuation":
                        context = raw_context(loaded.tokenizer, record["human_prefix"], loaded.input_device)
                    else:
                        messages = json.loads(record["messages_json"])
                        context = apply_chat_template(
                            loaded.tokenizer,
                            messages,
                            loaded.input_device,
                            dict((entry.get("chat") or {}).get("template_options") or {}),
                        )
                    context_ids = context["input_ids"][0].detach().cpu().tolist()

                if same_model and record.get("human_target_ids_json"):
                    human_target = json.loads(record["human_target_ids_json"])
                else:
                    human_target = loaded.tokenizer.encode(record["human_suffix"], add_special_tokens=False)
                if same_model and bool(record.get("exact_target_token_match")) and record.get("generated_target_ids_json"):
                    ai_target = json.loads(record["generated_target_ids_json"])
                else:
                    ai_target = loaded.tokenizer.encode(record["generated_continuation"], add_special_tokens=False)
                append_score(record_rows, base, 0, "context_aligned", score_target_with_context(loaded, context_ids, human_target, max_length), args.save_token_details)
                append_score(record_rows, base, 1, "context_aligned", score_target_with_context(loaded, context_ids, ai_target, max_length), args.save_token_details)

            if len(record_rows) != len(expected_keys):
                raise RuntimeError(
                    f"Scoring contract failed for {record['global_id']}: expected {len(expected_keys)} rows, got {len(record_rows)}"
                )
            checkpoint.add_many(record_rows)
    except KeyboardInterrupt:
        checkpoint.flush(status="interrupted")
        raise
    except Exception:
        checkpoint.flush(status="failed")
        raise
    finally:
        if loaded is not None:
            loaded.close()

    frame = checkpoint.finalize(extra={"attempted_records_this_run": attempted_records})
    summary = {
        "scorer_id": args.scorer_id,
        "hf_name": entry["hf_name"],
        "input": args.input,
        "output": str(output),
        "rows": len(frame),
        "resumed_rows": resumed_rows,
        "resume_mode": checkpoint.resume_mode,
        "rejected_non_ok_rows": checkpoint.rejected_non_ok_rows,
        "rejected_stale_rows": checkpoint.rejected_stale_rows,
        "scoring_semantics_sha256": scoring_semantics_sha256,
        "attempted_records_this_run": attempted_records,
        "checkpoint_path": str(checkpoint.state_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_text(output.with_suffix(".summary.json"), json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
