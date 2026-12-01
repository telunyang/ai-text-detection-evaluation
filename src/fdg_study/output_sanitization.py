from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any
import json
import re

from .artifacts import canonical_hash


class OutputSanitizationError(RuntimeError):
    """Raised when model output cannot be reduced to clean user-visible text."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = dict(details or {})


@dataclass(frozen=True)
class SanitizedOutput:
    text: str
    raw_sha256: str
    raw_char_count: int
    sanitized_sha256: str
    sanitized_char_count: int
    removed_char_count: int
    rules: tuple[str, ...]
    reasoning_or_control_content_detected: bool
    policy_sha256: str

    def metadata(self) -> dict[str, Any]:
        return {
            "output_sanitization_policy_sha256": self.policy_sha256,
            "output_sanitization_applied": True,
            "output_sanitization_rules_json": json.dumps(list(self.rules), ensure_ascii=False),
            "output_sanitization_removed_char_count": int(self.removed_char_count),
            "reasoning_or_control_content_detected": bool(self.reasoning_or_control_content_detected),
            "raw_output_sha256": self.raw_sha256,
            "raw_output_char_count": int(self.raw_char_count),
            "sanitized_output_sha256": self.sanitized_sha256,
            "sanitized_output_char_count": int(self.sanitized_char_count),
            "raw_output_persisted": False,
        }


def output_sanitization_config(experiment: dict[str, Any]) -> dict[str, Any]:
    generation = experiment.get("generation")
    if not isinstance(generation, dict):
        raise ValueError("experiment.generation must be configured")
    configured = generation.get("output_sanitization")
    if not isinstance(configured, dict):
        raise ValueError("experiment.generation.output_sanitization must be configured")
    required = {
        "enabled",
        "store_raw_output",
        "store_removed_content",
        "on_residual_leak",
        "require_nonempty_output",
        "migrate_legacy_clean_rows",
        "harmony_families",
        "extract_final_channels",
        "extract_final_tagged_blocks",
        "drop_harmony_channels",
        "strip_tagged_blocks",
        "strip_labeled_reasoning_preamble",
        "strip_control_tokens",
        "prohibited_markers",
    }
    missing = sorted(required - set(configured))
    if missing:
        raise ValueError(f"generation.output_sanitization missing keys: {missing}")
    policy = {
        "enabled": bool(configured["enabled"]),
        "store_raw_output": bool(configured["store_raw_output"]),
        "store_removed_content": bool(configured["store_removed_content"]),
        "on_residual_leak": str(configured["on_residual_leak"]),
        "require_nonempty_output": bool(configured["require_nonempty_output"]),
        "migrate_legacy_clean_rows": bool(configured["migrate_legacy_clean_rows"]),
        "harmony_families": [str(value).lower() for value in configured["harmony_families"]],
        "extract_final_channels": [str(value).lower() for value in configured["extract_final_channels"]],
        "extract_final_tagged_blocks": [str(value).lower() for value in configured["extract_final_tagged_blocks"]],
        "drop_harmony_channels": [str(value).lower() for value in configured["drop_harmony_channels"]],
        "strip_tagged_blocks": [str(value).lower() for value in configured["strip_tagged_blocks"]],
        "strip_labeled_reasoning_preamble": bool(configured["strip_labeled_reasoning_preamble"]),
        "strip_control_tokens": bool(configured["strip_control_tokens"]),
        "prohibited_markers": [str(value).lower() for value in configured["prohibited_markers"]],
    }
    if not policy["enabled"]:
        raise ValueError("generation.output_sanitization.enabled must be true")
    if policy["store_raw_output"] or policy["store_removed_content"]:
        raise ValueError("Raw or removed reasoning content must not be persisted")
    if policy["on_residual_leak"] != "error":
        raise ValueError("generation.output_sanitization.on_residual_leak must be error")
    if not policy["extract_final_channels"]:
        raise ValueError("generation.output_sanitization.extract_final_channels must not be empty")
    return policy


def output_sanitization_policy_sha256(experiment: dict[str, Any]) -> str:
    return canonical_hash(output_sanitization_config(experiment))


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _extract_harmony_final(text: str, final_channels: list[str]) -> tuple[str, bool]:
    final_names = "|".join(re.escape(name) for name in final_channels)
    marker = re.compile(
        rf"<\|channel\|>\s*(?:{final_names})\s*<\|message\|>",
        flags=re.IGNORECASE,
    )
    matches = list(marker.finditer(text))
    if not matches:
        return text, False
    start = matches[-1].end()
    tail = text[start:]
    end = re.search(r"<\|(?:return|end|start|call)\|>", tail, flags=re.IGNORECASE)
    return (tail[: end.start()] if end else tail), True



def _extract_final_tagged_block(text: str, tags: list[str]) -> tuple[str, str | None]:
    candidates: list[tuple[int, str, str]] = []
    for tag in tags:
        pattern = re.compile(
            rf"<\s*{re.escape(tag)}\b[^>]*>(.*?)<\s*/\s*{re.escape(tag)}\s*>",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for match in pattern.finditer(text):
            candidates.append((match.start(), tag, match.group(1)))
    if not candidates:
        return text, None
    _start, tag, content = max(candidates, key=lambda item: item[0])
    return content, tag

def _strip_tagged_blocks(text: str, tags: list[str]) -> tuple[str, list[str]]:
    working = text
    rules: list[str] = []
    for tag in tags:
        escaped = re.escape(tag)
        block = re.compile(
            rf"<\s*{escaped}\b[^>]*>.*?<\s*/\s*{escaped}\s*>",
            flags=re.IGNORECASE | re.DOTALL,
        )
        changed = False
        for _ in range(8):
            updated, count = block.subn("", working)
            working = updated
            if count == 0:
                break
            changed = True
        if changed:
            rules.append(f"drop_tagged_block:{tag}")
    return working, rules


def _strip_labeled_reasoning_preamble(text: str) -> tuple[str, bool]:
    reasoning_start = re.match(
        r"^\s*(?:#{1,6}\s*)?(?:analysis|reasoning|thinking|thoughts?|thought process|scratchpad)\s*:?\s*",
        text,
        flags=re.IGNORECASE,
    )
    if not reasoning_start:
        return text, False
    final_label = re.search(
        r"(?im)^\s*(?:#{1,6}\s*)?(?:final(?:\s+answer)?|answer|response)\s*:\s*",
        text[reasoning_start.end():],
    )
    if not final_label:
        return text, False
    offset = reasoning_start.end() + final_label.end()
    return text[offset:], True


def _strip_leading_final_label(text: str) -> tuple[str, bool]:
    updated, count = re.subn(
        r"^\s*(?:#{1,6}\s*)?(?:final(?:\s+answer)?|answer|response)\s*:\s*",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    )
    return updated, bool(count)


def sanitize_model_output(
    raw_text: str,
    *,
    family: str | None,
    policy: dict[str, Any],
    special_tokens: list[str] | tuple[str, ...] | None = None,
) -> SanitizedOutput:
    raw = "" if raw_text is None else str(raw_text)
    working = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    rules: list[str] = []
    family_name = str(family or "").lower()
    expected_harmony_family = family_name in set(policy["harmony_families"])
    lower_raw = working.lower()
    dropped_harmony_channel_present = any(
        f"<|channel|>{channel}" in lower_raw for channel in policy["drop_harmony_channels"]
    )
    harmony_present = dropped_harmony_channel_present or any(
        token in lower_raw for token in ("<|channel|>", "<|message|>", "<|start|>")
    )

    extracted, found_final = _extract_harmony_final(working, policy["extract_final_channels"])
    if found_final:
        working = extracted
        rules.append("extract_harmony_final")
    elif harmony_present:
        details = {
            "raw_output_sha256": _digest(raw),
            "raw_output_char_count": len(raw),
            "reason": "harmony_final_channel_missing",
            "expected_harmony_family": expected_harmony_family,
        }
        raise OutputSanitizationError("Harmony output did not contain a final channel", details)

    working, final_tag = _extract_final_tagged_block(
        working, policy["extract_final_tagged_blocks"]
    )
    if final_tag is not None:
        rules.append(f"extract_final_tag:{final_tag}")

    working, tag_rules = _strip_tagged_blocks(working, policy["strip_tagged_blocks"])
    rules.extend(tag_rules)

    if policy["strip_labeled_reasoning_preamble"]:
        working, stripped = _strip_labeled_reasoning_preamble(working)
        if stripped:
            rules.append("drop_labeled_reasoning_preamble")

    working, stripped_final_label = _strip_leading_final_label(working)
    if stripped_final_label:
        rules.append("drop_final_label")

    if policy["strip_control_tokens"]:
        working, count = re.subn(r"<\|[^>]+?\|>", "", working)
        if count:
            rules.append("drop_control_tokens")

    removed_special = False
    for token in sorted(
        {str(token) for token in (special_tokens or []) if str(token)},
        key=len,
        reverse=True,
    ):
        if token in working:
            working = working.replace(token, "")
            removed_special = True
    if removed_special:
        rules.append("drop_tokenizer_special_tokens")

    working = working.strip()
    lower = working.lower()
    residual = sorted({marker for marker in policy["prohibited_markers"] if marker and marker in lower})
    for tag in policy["strip_tagged_blocks"]:
        if re.search(rf"<\s*/?\s*{re.escape(tag)}\b", working, flags=re.IGNORECASE):
            residual.append(f"<{tag}")
    residual = sorted(set(residual))
    if residual and policy["on_residual_leak"] == "error":
        details = {
            "raw_output_sha256": _digest(raw),
            "raw_output_char_count": len(raw),
            "sanitized_output_sha256": _digest(working),
            "sanitized_output_char_count": len(working),
            "residual_markers_json": json.dumps(residual, ensure_ascii=False),
            "reason": "residual_reasoning_or_control_marker",
        }
        raise OutputSanitizationError("Sanitized output still contains prohibited markers", details)
    if policy["require_nonempty_output"] and not working:
        details = {
            "raw_output_sha256": _digest(raw),
            "raw_output_char_count": len(raw),
            "reason": "empty_after_sanitization",
        }
        raise OutputSanitizationError("Model output is empty after sanitization", details)

    detected = (
        harmony_present
        or bool(tag_rules)
        or final_tag is not None
        or removed_special
        or "drop_labeled_reasoning_preamble" in rules
    )
    # Expected Harmony families may still provide already-parsed final-only text;
    # any raw Harmony control sequence, regardless of family, requires a final channel.
    return SanitizedOutput(
        text=working,
        raw_sha256=_digest(raw),
        raw_char_count=len(raw),
        sanitized_sha256=_digest(working),
        sanitized_char_count=len(working),
        removed_char_count=max(0, len(raw) - len(working)),
        rules=tuple(rules),
        reasoning_or_control_content_detected=detected,
        policy_sha256=canonical_hash(policy),
    )


def audit_persisted_visible_output(
    visible_text: str,
    *,
    legacy_raw_text: str | None,
    family: str | None,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Validate a persisted research-visible output without requiring it to equal
    the legacy pre-truncation provider payload.

    Older checkpoints may contain ``raw_generated_text`` that is longer than the
    token-aligned ``generated_text``/``generated_continuation``. The visible text
    is the actual research artifact and is therefore the value that must pass the
    sanitizer exactly. The legacy raw payload is never persisted again; it is only
    summarized irreversibly for migration diagnostics.
    """
    visible = "" if visible_text is None else str(visible_text).strip()
    audited = sanitize_model_output(
        visible,
        family=family,
        policy=policy,
    )
    if audited.text.strip() != visible:
        raise OutputSanitizationError(
            "Persisted visible output changes under the current sanitizer",
            {
                "reason": "persisted_visible_output_changed",
                "visible_output_sha256": _digest(visible),
                "visible_output_char_count": len(visible),
            },
        )

    metadata = audited.metadata()
    rules = list(audited.rules)
    if "migrate_persisted_visible_output" not in rules:
        rules.append("migrate_persisted_visible_output")

    raw = "" if legacy_raw_text is None else str(legacy_raw_text)
    if raw:
        metadata.update({
            "legacy_raw_output_sha256": _digest(raw),
            "legacy_raw_output_char_count": len(raw),
            "legacy_raw_output_discarded": True,
        })
        try:
            raw_audit = sanitize_model_output(
                raw,
                family=family,
                policy=policy,
            )
            metadata["reasoning_or_control_content_detected"] = bool(
                metadata.get("reasoning_or_control_content_detected")
                or raw_audit.reasoning_or_control_content_detected
            )
            metadata["legacy_raw_output_audit_status"] = "sanitized_and_discarded"
        except OutputSanitizationError:
            # The research-visible text is already clean and is the only content
            # retained. An unsafe/unparseable legacy raw payload is discarded.
            metadata["reasoning_or_control_content_detected"] = True
            metadata["legacy_raw_output_audit_status"] = "unsafe_and_discarded"
    else:
        metadata.update({
            "legacy_raw_output_sha256": None,
            "legacy_raw_output_char_count": 0,
            "legacy_raw_output_discarded": False,
            "legacy_raw_output_audit_status": "not_present",
        })

    metadata["output_sanitization_rules_json"] = json.dumps(rules, ensure_ascii=False)
    metadata["sanitized_output_sha256"] = _digest(visible)
    metadata["sanitized_output_char_count"] = len(visible)
    metadata["raw_output_persisted"] = False
    return metadata
