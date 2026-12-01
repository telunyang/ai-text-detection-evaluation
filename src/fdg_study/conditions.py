from __future__ import annotations

from typing import Any

SUPPORTED_CONDITIONS_BY_TUNING: dict[str, tuple[str, ...]] = {
    "base": ("base_raw_continuation",),
    "instruct": (
        "instruct_prompted_continuation",
        "instruct_paraphrase",
    ),
    "cloud_instruct": (
        "instruct_prompted_continuation",
        "instruct_paraphrase",
    ),
}

def conditions_for_tuning(
    experiment: dict[str, Any],
    tuning: str,
    requested: list[str] | None = None,
) -> list[str]:
    """Resolve generation conditions from the experiment YAML.

    The experiment configuration is authoritative.  The hard-coded table only
    validates that a requested condition is meaningful for a checkpoint type.
    """
    tuning = str(tuning)
    supported = set(SUPPORTED_CONDITIONS_BY_TUNING.get(tuning, ()))
    if not supported:
        raise ValueError(f"Unsupported tuning type: {tuning!r}")

    if requested is not None:
        conditions = list(requested)
    else:
        generation = experiment.get("generation") or {}
        mapping = generation.get("conditions_by_tuning") or {}
        configured = mapping.get(tuning)
        if configured is None:
            raise ValueError(
                f"experiment.generation.conditions_by_tuning.{tuning} must be configured"
            )
        conditions = [str(item) for item in configured]

    if not conditions:
        raise ValueError(f"No generation conditions configured for tuning={tuning!r}")

    invalid = set(conditions) - supported
    if invalid:
        raise ValueError(
            f"Invalid conditions for tuning={tuning!r}: {sorted(invalid)}; "
            f"supported={sorted(supported)}"
        )
    return conditions


def scoring_modes_for_record(
    experiment: dict[str, Any],
    generator_tuning: str | None,
    requested: list[str] | None = None,
) -> list[str]:
    if requested is not None:
        return list(requested)
    key = "cloud_scoring_modes" if str(generator_tuning) == "cloud_instruct" else "scoring_modes"
    configured = experiment.get(key)
    if not isinstance(configured, list) or not configured:
        raise ValueError(f"experiment.{key} must be a non-empty list")
    return [str(value) for value in configured]
