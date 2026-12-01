from __future__ import annotations

from typing import Any
import json
import math
import random
import time

import numpy as np

from .config import deep_merge
from .cohorts import generation_root, length_alignment_config
from .prompts import continuation_messages, paraphrase_messages
from .output_sanitization import (
    OutputSanitizationError,
    output_sanitization_config,
    sanitize_model_output,
)


class GenerationLengthError(RuntimeError):
    """Raised after bounded retries cannot produce the requested visible length."""

    def __init__(self, message: str, details: dict[str, Any]):
        super().__init__(message)
        self.details = details


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_input_dict(encoded: Any, input_device: Any) -> dict[str, Any]:
    import torch

    if isinstance(encoded, torch.Tensor):
        input_ids = encoded.to(input_device)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    if hasattr(encoded, "items"):
        moved = {key: value.to(input_device) for key, value in encoded.items()}
        if "attention_mask" not in moved:
            moved["attention_mask"] = torch.ones_like(moved["input_ids"])
        return moved
    raise TypeError(f"Unsupported tokenizer output: {type(encoded)}")


def apply_chat_template(
    tokenizer,
    messages: list[dict[str, str]],
    input_device: Any,
    template_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "return_tensors": "pt",
        "add_generation_prompt": True,
    }
    kwargs.update(template_options or {})
    try:
        encoded = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # ``enable_thinking`` is a harmless optional hint used by several model
        # families and may be absent on older templates. Other options (notably
        # GPT-OSS ``reasoning_effort``) must never be silently discarded.
        extras = set(kwargs) - {"return_tensors", "add_generation_prompt", "tokenize"}
        if extras - {"enable_thinking"}:
            raise
        safe = {k: v for k, v in kwargs.items() if k in {"return_tensors", "add_generation_prompt", "tokenize"}}
        encoded = tokenizer.apply_chat_template(messages, **safe)
    return _as_input_dict(encoded, input_device)


def raw_context(tokenizer, text: str, input_device: Any) -> dict[str, Any]:
    return _as_input_dict(tokenizer(text, return_tensors="pt", add_special_tokens=True), input_device)


def take_prefix_and_suffix(tokenizer, text: str, prefix_tokens: int) -> tuple[str, str, list[int], list[int]]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    prefix_ids = ids[:prefix_tokens]
    suffix_ids = ids[prefix_tokens:]
    prefix = tokenizer.decode(prefix_ids, skip_special_tokens=True)
    suffix = tokenizer.decode(suffix_ids, skip_special_tokens=True)
    return prefix.strip(), suffix.strip(), prefix_ids, suffix_ids


def resolve_generation_parameters(
    experiment: dict[str, Any],
    model_entry: dict[str, Any],
    condition: str,
) -> dict[str, Any]:
    """Merge YAML-defined global, model-level, and condition-level parameters."""
    generation = generation_root(experiment)
    global_defaults = generation.get("local_defaults")
    if not isinstance(global_defaults, dict) or not global_defaults:
        raise ValueError("experiment.generation.local_defaults must be a non-empty mapping")
    condition_overrides = generation.get("condition_overrides")
    if not isinstance(condition_overrides, dict) or condition not in condition_overrides:
        raise ValueError(
            f"experiment.generation.condition_overrides.{condition} must be configured"
        )
    configured_override = condition_overrides[condition]
    if configured_override is None:
        configured_override = {}
    if not isinstance(configured_override, dict):
        raise ValueError(
            f"experiment.generation.condition_overrides.{condition} must be a mapping"
        )

    model_generation = model_entry.get("generation")
    if not isinstance(model_generation, dict):
        raise ValueError(f"Model {model_entry.get('id')} must define generation settings")
    model_defaults = model_generation.get("defaults") or {}
    model_conditions = model_generation.get("conditions")
    if not isinstance(model_defaults, dict):
        raise ValueError(f"Model {model_entry.get('id')} generation.defaults must be a mapping")
    if not isinstance(model_conditions, dict) or condition not in model_conditions:
        raise ValueError(
            f"Model {model_entry.get('id')} must define generation.conditions.{condition}"
        )
    model_condition = model_conditions[condition] or {}
    if not isinstance(model_condition, dict):
        raise ValueError(
            f"Model {model_entry.get('id')} generation.conditions.{condition} must be a mapping"
        )
    return deep_merge(
        dict(global_defaults), dict(configured_override), dict(model_defaults), dict(model_condition)
    )


def _optional(kwargs: dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        kwargs[key] = value


def generate_tokens(
    loaded,
    context: dict[str, Any],
    max_new_tokens: int,
    decoding: dict[str, Any],
    *,
    min_new_tokens: int | None = None,
) -> tuple[list[int], str, float]:
    tokenizer = loaded.tokenizer
    model = loaded.model
    input_ids = context["input_ids"]
    do_sample = bool(decoding.get("do_sample", True))

    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": context.get("attention_mask"),
        "do_sample": do_sample,
        "max_new_tokens": max(1, int(max_new_tokens)),
        "num_return_sequences": int(decoding.get("num_return_sequences", 1)),
        "pad_token_id": tokenizer.pad_token_id,
        "use_cache": bool(decoding.get("use_cache", True)),
    }
    if min_new_tokens is not None and int(min_new_tokens) > 0:
        kwargs["min_new_tokens"] = min(int(min_new_tokens), kwargs["max_new_tokens"])
    if do_sample:
        _optional(kwargs, "temperature", float(decoding["temperature"]) if decoding.get("temperature") is not None else None)
        _optional(kwargs, "top_p", float(decoding["top_p"]) if decoding.get("top_p") is not None else None)
        top_k = decoding.get("top_k")
        if top_k is not None and int(top_k) > 0:
            kwargs["top_k"] = int(top_k)
        for key in ("min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"):
            if decoding.get(key) is not None:
                kwargs[key] = float(decoding[key])
    for key in ("repetition_penalty", "encoder_repetition_penalty", "length_penalty", "diversity_penalty"):
        if decoding.get(key) is not None:
            kwargs[key] = float(decoding[key])
    for key in ("no_repeat_ngram_size", "num_beams", "num_beam_groups"):
        if decoding.get(key) is not None:
            kwargs[key] = int(decoding[key])
    for key in ("renormalize_logits", "early_stopping"):
        if decoding.get(key) is not None:
            kwargs[key] = decoding[key]
    if decoding.get("max_time") is not None:
        kwargs["max_time"] = float(decoding["max_time"])
    if tokenizer.eos_token_id is not None:
        kwargs["eos_token_id"] = tokenizer.eos_token_id

    started = time.perf_counter()
    output = model.generate(**kwargs)
    elapsed = time.perf_counter() - started
    target_ids = output[0, input_ids.shape[1] :].detach().cpu().tolist()
    raw_text = tokenizer.decode(target_ids, skip_special_tokens=False)
    return target_ids, raw_text, elapsed


def _join(prefix: str, continuation: str) -> str:
    if prefix and continuation and prefix[-1].isascii() and continuation[0].isascii():
        return f"{prefix} {continuation}".strip()
    return f"{prefix}{continuation}".strip()


def _model_context_capacity(loaded) -> int | None:
    candidates = [
        getattr(getattr(loaded, "model", None), "config", None),
        getattr(getattr(getattr(loaded, "model", None), "config", None), "text_config", None),
    ]
    for config in candidates:
        if config is None:
            continue
        for key in ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length"):
            value = getattr(config, key, None)
            if isinstance(value, int) and 0 < value < 10_000_000:
                return value
    value = getattr(loaded.tokenizer, "model_max_length", None)
    if isinstance(value, int) and 0 < value < 10_000_000:
        return value
    return None


def _visible_text_and_ids(
    tokenizer,
    generated_ids: list[int],
    raw_text: str,
    *,
    family: str | None,
    sanitization_policy: dict[str, Any],
):
    # Decode with special tokens intact, then reduce the output to the single
    # user-visible response. Length alignment is performed only after this step.
    sanitized = sanitize_model_output(
        raw_text,
        family=family,
        policy=sanitization_policy,
        special_tokens=list(getattr(tokenizer, "all_special_tokens", []) or []),
    )
    ids = tokenizer.encode(sanitized.text, add_special_tokens=False) if sanitized.text else []
    return sanitized, ids


def _local_length_policy(experiment: dict[str, Any]) -> dict[str, Any]:
    root = length_alignment_config(experiment)
    configured = root.get("local")
    if not isinstance(configured, dict):
        raise ValueError("experiment.generation.length_alignment.local must be configured")
    required = {
        "max_attempts", "retry_on_short", "seed_stride", "request_growth_factor",
        "enforce_min_new_tokens", "min_new_tokens_buffer", "max_new_tokens_ceiling",
        "on_shortfall",
    }
    missing = sorted(required - set(configured))
    if missing:
        raise ValueError(f"Local length-alignment settings missing: {missing}")
    policy = {
        "max_attempts": int(configured["max_attempts"]),
        "retry_on_short": bool(configured["retry_on_short"]),
        "seed_stride": int(configured["seed_stride"]),
        "request_growth_factor": float(configured["request_growth_factor"]),
        "enforce_min_new_tokens": bool(configured["enforce_min_new_tokens"]),
        "min_new_tokens_buffer": int(configured["min_new_tokens_buffer"]),
        "max_new_tokens_ceiling": int(configured["max_new_tokens_ceiling"]),
        "on_shortfall": str(configured["on_shortfall"]),
    }
    if policy["max_attempts"] < 1 or policy["request_growth_factor"] < 1.0:
        raise ValueError("Local retry settings are invalid")
    if policy["min_new_tokens_buffer"] < 0 or policy["max_new_tokens_ceiling"] < 1:
        raise ValueError("Local output-token settings are invalid")
    if policy["on_shortfall"] != "error":
        raise ValueError("Local on_shortfall must be error")
    return policy


def _generate_visible_with_retries(
    *,
    loaded,
    context: dict[str, Any],
    decoding: dict[str, Any],
    target_length: int,
    base_max_new_tokens: int,
    seed: int,
    policy: dict[str, Any],
    family: str | None,
    sanitization_policy: dict[str, Any],
) -> dict[str, Any]:
    target_length = max(1, int(target_length))
    input_length = int(context["input_ids"].shape[1])
    capacity = _model_context_capacity(loaded)
    available = None if capacity is None else max(0, capacity - input_length)
    ceiling = int(policy["max_new_tokens_ceiling"])
    if available is not None:
        ceiling = min(ceiling, available)
    if ceiling < target_length:
        details = {
            "target_token_count": target_length,
            "input_token_count": input_length,
            "model_context_capacity": capacity,
            "available_new_tokens": available,
            "generation_attempts": 0,
            "length_match_status": "context_too_short",
        }
        raise GenerationLengthError(
            f"Model context permits at most {ceiling} new tokens, below target {target_length}",
            details,
        )

    attempts: list[dict[str, Any]] = []
    total_seconds = 0.0
    best: dict[str, Any] | None = None
    max_attempts = int(policy["max_attempts"])
    for attempt_index in range(max_attempts):
        attempt_seed = int(seed) + attempt_index * int(policy["seed_stride"])
        requested = int(math.ceil(max(target_length, base_max_new_tokens) * (float(policy["request_growth_factor"]) ** attempt_index)))
        requested = min(max(target_length, requested), ceiling)
        min_requested = None
        if bool(policy["enforce_min_new_tokens"]):
            min_requested = min(requested, target_length + int(policy["min_new_tokens_buffer"]))
        set_seed(attempt_seed)
        generated_ids, raw_text, elapsed = generate_tokens(
            loaded,
            context,
            requested,
            decoding,
            min_new_tokens=min_requested,
        )
        total_seconds += elapsed
        try:
            sanitized, visible_ids = _visible_text_and_ids(
                loaded.tokenizer,
                generated_ids,
                raw_text,
                family=family,
                sanitization_policy=sanitization_policy,
            )
        except OutputSanitizationError as exc:
            attempts.append({
                "attempt": attempt_index + 1,
                "seed": attempt_seed,
                "requested_max_new_tokens": requested,
                "requested_min_new_tokens": min_requested,
                "provider_generated_token_count": len(generated_ids),
                "visible_generated_tokens": 0,
                "enough_tokens": False,
                "generation_seconds": elapsed,
                "output_sanitization_error": str(exc),
                **dict(exc.details or {}),
            })
            if not bool(policy["retry_on_short"]) or requested >= ceiling:
                break
            continue
        visible_text = sanitized.text
        enough = len(visible_ids) >= target_length
        attempt = {
            "attempt": attempt_index + 1,
            "seed": attempt_seed,
            "requested_max_new_tokens": requested,
            "requested_min_new_tokens": min_requested,
            "provider_generated_token_count": len(generated_ids),
            "visible_generated_tokens": len(visible_ids),
            "enough_tokens": enough,
            "generation_seconds": elapsed,
            "output_sanitization_removed_char_count": sanitized.removed_char_count,
            "reasoning_or_control_content_detected": sanitized.reasoning_or_control_content_detected,
            "output_sanitization_rules_json": json.dumps(list(sanitized.rules), ensure_ascii=False),
        }
        attempts.append(attempt)
        candidate = {
            "raw_text": raw_text,
            "visible_text": visible_text,
            "visible_ids": visible_ids,
            "generated_ids": generated_ids,
            "sanitized": sanitized,
            "requested_max_new_tokens": requested,
            "requested_min_new_tokens": min_requested,
        }
        if best is None or len(visible_ids) > len(best["visible_ids"]):
            best = candidate
        if enough:
            candidate.update({
                "attempts": attempts,
                "generation_seconds": total_seconds,
                "successful_attempt": attempt_index + 1,
            })
            return candidate
        if not bool(policy["retry_on_short"]) or requested >= ceiling:
            break

    best = best or {
        "raw_text": "", "visible_text": "", "visible_ids": [], "generated_ids": [],
        "sanitized": None,
        "requested_max_new_tokens": 0, "requested_min_new_tokens": None,
    }
    details = {
        "target_token_count": target_length,
        "pre_truncation_generated_token_count": len(best["visible_ids"]),
        "generation_attempts": len(attempts),
        "generation_attempts_json": json.dumps(attempts, ensure_ascii=False),
        "generation_seconds": total_seconds,
        "requested_max_new_tokens": best["requested_max_new_tokens"],
        "requested_min_new_tokens": best["requested_min_new_tokens"],
        "length_match_status": "short_after_retries",
    }
    if best.get("sanitized") is not None:
        details.update(best["sanitized"].metadata())
    raise GenerationLengthError(
        f"Generated {len(best['visible_ids'])}/{target_length} visible tokens after {len(attempts)} attempts",
        details,
    )


def generate_record(
    loaded,
    source: dict[str, Any],
    condition: str,
    prefix_tokens: int,
    decoding: dict[str, Any],
    seed: int,
    prompt_config: dict[str, Any],
    model_entry: dict[str, Any],
    experiment: dict[str, Any],
) -> dict[str, Any]:
    tokenizer = loaded.tokenizer
    text = str(source["content"]).strip()
    prefix, human_suffix, prefix_ids_no_special, human_suffix_ids = take_prefix_and_suffix(tokenizer, text, prefix_tokens)
    source_ids = tokenizer.encode(text, add_special_tokens=False)
    continuation_target = max(1, len(human_suffix_ids))
    template_options = dict((model_entry.get("chat") or {}).get("template_options") or {})
    length_policy = length_alignment_config(experiment)
    local_policy = _local_length_policy(experiment)
    sanitization_policy = output_sanitization_config(experiment)
    family = str(model_entry.get("family") or "")
    truncate_to_target = bool(decoding.get("truncate_to_target", True))

    if condition == "base_raw_continuation":
        target_length = continuation_target
        context = raw_context(tokenizer, prefix, loaded.input_device)
        messages = None
        configured_extra = decoding.get("extra_tokens_override")
        extra = int(configured_extra if configured_extra is not None else length_policy["base_continuation_extra_tokens"])
        configured_max = decoding.get("max_new_tokens_override")
        base_max = int(configured_max) if configured_max is not None else target_length + extra
        result = _generate_visible_with_retries(
            loaded=loaded, context=context, decoding=decoding, target_length=target_length,
            base_max_new_tokens=base_max, seed=seed, policy=local_policy,
            family=family, sanitization_policy=sanitization_policy,
        )
        selected_ids = result["visible_ids"][:target_length] if truncate_to_target else result["visible_ids"]
        continuation = tokenizer.decode(selected_ids, skip_special_tokens=True).strip()
        generated_full = _join(prefix, continuation)
    elif condition == "instruct_prompted_continuation":
        target_length = continuation_target
        messages = continuation_messages(prefix, target_length, source.get("language"), prompt_config)
        context = apply_chat_template(tokenizer, messages, loaded.input_device, template_options)
        configured_extra = decoding.get("extra_tokens_override")
        extra = int(configured_extra if configured_extra is not None else length_policy["prompted_continuation_extra_tokens"])
        configured_max = decoding.get("max_new_tokens_override")
        base_max = int(configured_max) if configured_max is not None else target_length + extra
        result = _generate_visible_with_retries(
            loaded=loaded, context=context, decoding=decoding, target_length=target_length,
            base_max_new_tokens=base_max, seed=seed, policy=local_policy,
            family=family, sanitization_policy=sanitization_policy,
        )
        selected_ids = result["visible_ids"][:target_length] if truncate_to_target else result["visible_ids"]
        continuation = tokenizer.decode(selected_ids, skip_special_tokens=True).strip()
        generated_full = _join(prefix, continuation)
    elif condition == "instruct_paraphrase":
        target_length = max(1, len(source_ids))
        messages = paraphrase_messages(text, target_length, source.get("language"), prompt_config)
        context = apply_chat_template(tokenizer, messages, loaded.input_device, template_options)
        configured_extra = decoding.get("extra_tokens_override")
        extra = int(configured_extra if configured_extra is not None else length_policy["paraphrase_extra_tokens"])
        configured_max = decoding.get("max_new_tokens_override")
        base_max = int(configured_max) if configured_max is not None else target_length + extra
        result = _generate_visible_with_retries(
            loaded=loaded, context=context, decoding=decoding, target_length=target_length,
            base_max_new_tokens=base_max, seed=seed, policy=local_policy,
            family=family, sanitization_policy=sanitization_policy,
        )
        selected_ids = result["visible_ids"][:target_length] if truncate_to_target else result["visible_ids"]
        generated_full = tokenizer.decode(selected_ids, skip_special_tokens=True).strip()
        continuation = ""
    else:
        raise ValueError(f"Unsupported condition: {condition}")

    context_ids = context["input_ids"][0].detach().cpu().tolist()
    length_exact = len(selected_ids) == target_length
    return {
        "global_id": source["global_id"],
        "language": source.get("language"),
        "split": source.get("split"),
        "source_text": text,
        "human_prefix": prefix,
        "human_suffix": human_suffix,
        "generated_text": generated_full,
        "generated_continuation": continuation,
        "generator_id": loaded.model_id,
        "generator_name": loaded.hf_name,
        "generator_family": model_entry.get("family"),
        "generator_tuning": loaded.tuning,
        "generator_architecture": model_entry.get("architecture"),
        "generator_size_label": model_entry.get("size_label"),
        "generator_total_parameters_b": model_entry.get("total_parameters_b"),
        "generator_active_parameters_b": model_entry.get("active_parameters_b"),
        "generator_scale_order": model_entry.get("scale_order"),
        "generator_matched_pair_id": model_entry.get("matched_pair_id"),
        "requested_attention_backend": loaded.requested_attention_backend,
        "resolved_attention_backend": loaded.resolved_attention_backend,
        "condition": condition,
        "seed": seed,
        "prefix_tokens": prefix_tokens,
        "source_token_count": len(source_ids),
        "target_token_count": target_length,
        "generated_token_count": len(selected_ids),
        "pre_truncation_generated_token_count": len(result["visible_ids"]),
        "generation_seconds": float(result["generation_seconds"]),
        "generation_attempts": len(result["attempts"]),
        "successful_attempt": result.get("successful_attempt"),
        "generation_attempts_json": json.dumps(result["attempts"], ensure_ascii=False),
        "requested_max_new_tokens": result.get("requested_max_new_tokens"),
        "requested_min_new_tokens": result.get("requested_min_new_tokens"),
        "length_tokenizer": loaded.hf_name,
        "length_unit": "generator_native_visible_tokens",
        "length_match_status": "exact" if length_exact else "at_least_target",
        "context_ids_json": json.dumps(context_ids),
        "generated_target_ids_json": json.dumps(selected_ids),
        "human_target_ids_json": json.dumps(human_suffix_ids),
        "messages_json": json.dumps(messages, ensure_ascii=False) if messages is not None else None,
        "generation_parameters_json": json.dumps(decoding, ensure_ascii=False, sort_keys=True),
        **result["sanitized"].metadata(),
        "exact_target_token_match": length_exact,
        "status": "ok" if generated_full and (length_exact or not truncate_to_target) else "error",
        "error": None if generated_full and (length_exact or not truncate_to_target) else "length_mismatch",
    }
