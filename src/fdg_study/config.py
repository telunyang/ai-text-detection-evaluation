from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import copy
import os
import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def _resolve_include(index_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    # Prefer paths relative to the project root when the entry starts with configs/.
    project_root = index_path.resolve().parent.parent
    rooted = project_root / candidate
    if rooted.exists():
        return rooted
    return index_path.resolve().parent / candidate


def _expand_registry(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(data)

    model_files = result.pop("model_files", None)
    if model_files is not None:
        models: list[dict[str, Any]] = []
        for item in model_files:
            file_path = _resolve_include(path, str(item))
            payload = _read_yaml(file_path)
            entry = payload.get("model", payload)
            if not isinstance(entry, dict) or "id" not in entry:
                raise ValueError(f"Local-model file must contain model.id: {file_path}")
            entry = copy.deepcopy(entry)
            entry["_config_path"] = str(file_path)
            models.append(entry)
        result["models"] = models

    cloud_files = result.pop("cloud_model_files", None)
    if cloud_files is not None:
        models = []
        for item in cloud_files:
            file_path = _resolve_include(path, str(item))
            payload = _read_yaml(file_path)
            entry = payload.get("model", payload)
            if not isinstance(entry, dict) or "id" not in entry:
                raise ValueError(f"Cloud-model file must contain model.id: {file_path}")
            entry = copy.deepcopy(entry)
            entry["_config_path"] = str(file_path)
            models.append(entry)
        result["cloud_models"] = models

    profile_files = result.pop("profile_files", None)
    if profile_files is not None:
        profiles: dict[str, Any] = {}
        for item in profile_files:
            file_path = _resolve_include(path, str(item))
            payload = _read_yaml(file_path)
            profile = payload.get("profile", payload)
            if not isinstance(profile, dict) or "id" not in profile:
                raise ValueError(f"Hardware-profile file must contain profile.id: {file_path}")
            profile = copy.deepcopy(profile)
            profile_id = str(profile.pop("id"))
            profile["_config_path"] = str(file_path)
            profiles[profile_id] = profile
        result.setdefault("hardware", {})["profiles"] = profiles

    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    actual = Path(path)
    data = _read_yaml(actual)
    return _expand_registry(actual, data)


def deep_merge(*mappings: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mapping in mappings:
        for key, value in mapping.items():
            if isinstance(value, dict) and isinstance(result.get(key), dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
    return result


def apply_environment(hardware_config: dict[str, Any]) -> None:
    hardware = hardware_config.get("hardware", hardware_config)
    visible = hardware.get("cuda_visible_devices")
    if visible is not None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(visible))
    for key, value in (hardware.get("environment") or {}).items():
        os.environ.setdefault(str(key), str(value))


def _groups(model: dict[str, Any]) -> set[str]:
    raw = model.get("groups") or []
    if isinstance(raw, str):
        return {raw}
    return {str(item) for item in raw}


def enabled_models(model_config: dict[str, Any], group: str | None = None) -> list[dict[str, Any]]:
    models = [dict(model) for model in model_config.get("models", []) if bool(model.get("enabled", True))]
    if group:
        models = [model for model in models if group in _groups(model)]
    return models


def model_by_id(model_config: dict[str, Any], model_id: str) -> dict[str, Any]:
    for model in model_config.get("models", []):
        if model.get("id") == model_id:
            return dict(model)
    available = ", ".join(str(m.get("id")) for m in model_config.get("models", []))
    raise KeyError(f"Unknown model id {model_id!r}. Available: {available}")


def cloud_model_by_id(model_config: dict[str, Any], model_id: str) -> dict[str, Any]:
    for model in model_config.get("cloud_models", []):
        if model.get("id") == model_id:
            return dict(model)
    available = ", ".join(str(m.get("id")) for m in model_config.get("cloud_models", []))
    raise KeyError(f"Unknown cloud model id {model_id!r}. Available: {available}")


def scorer_set(model_config: dict[str, Any], name: str) -> list[str]:
    sets = model_config.get("scorer_sets") or {}
    if name not in sets:
        raise KeyError(f"Unknown scorer set {name!r}. Available: {sorted(sets)}")
    return [str(item) for item in sets[name]]


def resolve_model_hardware(hardware_config: dict[str, Any], model_entry_or_id: dict[str, Any] | str) -> dict[str, Any]:
    root = dict(hardware_config.get("hardware", hardware_config))
    defaults = dict(root.get("defaults") or {})
    profiles = dict(root.get("profiles") or {})
    if isinstance(model_entry_or_id, dict):
        model_id = str(model_entry_or_id["id"])
        profile_name = str(model_entry_or_id.get("hardware_profile") or "")
    else:
        model_id = str(model_entry_or_id)
        profile_name = ""
    if not profile_name:
        profile_name = str((root.get("model_profiles") or {}).get(model_id, defaults.get("profile", "")))
    profile = dict(profiles.get(profile_name) or {})
    if profile_name and profile_name not in profiles:
        raise KeyError(f"Unknown hardware profile {profile_name!r} for model {model_id!r}")

    resolved = deep_merge(defaults, profile)
    resolved.pop("profile", None)
    resolved["profile_name"] = profile_name
    resolved["cuda_visible_devices"] = root.get("cuda_visible_devices", "0,1,2,3")
    resolved["environment"] = dict(root.get("environment") or {})
    resolved["telemetry"] = dict(root.get("telemetry") or {})
    resolved["runtime_memory_guard"] = deep_merge(
        dict(root.get("runtime_memory_guard") or {}),
        dict(resolved.get("runtime_memory_guard") or {}),
    )

    allowed = [int(x) for x in resolved.get("allowed_gpus", [])]
    visible_text = str(root.get("cuda_visible_devices", "0,1,2,3"))
    visible_count = len([x for x in visible_text.split(",") if x.strip()])
    invalid_allowed = sorted({index for index in allowed if index < 0 or index >= visible_count})
    if invalid_allowed:
        raise ValueError(
            f"Hardware profile {profile_name!r} for {model_id!r} references logical GPUs "
            f"{invalid_allowed}, but cuda_visible_devices exposes {visible_count} device(s)"
        )

    explicit_max_memory = resolved.get("max_memory")
    if explicit_max_memory:
        memory_map = dict(explicit_max_memory)
        invalid_keys = sorted(
            int(key) for key in memory_map
            if key != "cpu" and str(key).lstrip("-").isdigit()
            and (int(key) < 0 or int(key) >= visible_count)
        )
        if invalid_keys:
            raise ValueError(
                f"Hardware profile {profile_name!r} for {model_id!r} has max_memory "
                f"entries for unavailable logical GPUs {invalid_keys}"
            )
        resolved["max_memory"] = memory_map
        resolved.setdefault("device_map", "auto")
    elif allowed:
        per_gpu = str(resolved.get("max_memory_per_gpu", "22GiB"))
        # Only list devices that are actually allowed.  A tiny positive value such
        # as 1MiB does *not* disable a device in Accelerate: it remains part of the
        # allocation order and can push the first unsplittable layer, followed by
        # the whole model, onto disk.
        max_memory: dict[Any, str] = {index: per_gpu for index in allowed}
        allow_cpu = bool(resolved.get("allow_cpu_offload", False))
        if allow_cpu:
            max_memory["cpu"] = str(
                resolved.get("cpu_memory", root.get("cpu_memory_when_enabled", "64GiB"))
            )
        resolved["max_memory"] = max_memory
        resolved.setdefault("device_map", "auto")

    return {"hardware": resolved}


def config_paths_from_registry(index_path: str | Path, field: str) -> list[Path]:
    path = Path(index_path)
    raw = _read_yaml(path)
    return [_resolve_include(path, str(item)) for item in raw.get(field, [])]


def resolve_evaluation_config(experiment: dict[str, Any], scope: str = "local") -> dict[str, Any]:
    """Resolve common evaluation settings plus a scope-specific override."""
    root = dict(experiment.get("evaluation") or {})
    scoped = dict(root.get(scope) or {})
    common = {key: value for key, value in root.items() if key not in {"local", "cloud", "binoculars"}}
    resolved = deep_merge(common, scoped)
    resolved["metrics"] = deep_merge(
        {
            "calibration_diagnostics": True,
            "raw_auroc": True,
            "calibrated_auroc": True,
            "auprc": True,
            "operating_points": True,
            "bootstrap_ci": True,
        },
        dict(resolved.get("metrics") or {}),
    )
    resolved["artifacts"] = deep_merge(
        {
            "metrics_csv": True,
            "metrics_parquet": True,
            "thresholds_csv": True,
            "thresholds_parquet": True,
            "error_ledger_parquet": True,
            "summary_json": True,
        },
        dict(resolved.get("artifacts") or {}),
    )
    return resolved


def generation_semantics(experiment: dict[str, Any], scope: str) -> dict[str, Any]:
    """Return the configuration that can change generated text."""
    generation = copy.deepcopy(experiment.get("generation") or {})
    if not generation:
        raise ValueError("experiment.generation must be configured")
    length_root = copy.deepcopy(generation.get("length_alignment") or {})
    selected_length = {key: value for key, value in length_root.items() if key not in {"local", "cloud"}}
    selected_length[scope] = copy.deepcopy(length_root.get(scope) or {})
    condition_map = copy.deepcopy(generation.get("conditions_by_tuning") or {})
    if scope == "local":
        selected_conditions = {key: condition_map.get(key) for key in ("base", "instruct") if key in condition_map}
    elif scope == "cloud":
        selected_conditions = {"cloud_instruct": condition_map.get("cloud_instruct")} if "cloud_instruct" in condition_map else {}
    else:
        raise ValueError(f"Unknown generation scope: {scope}")
    common = {
        "seed": experiment.get("seed", 0),
        "prefix": copy.deepcopy(generation.get("prefix") or {}),
        "length_alignment": selected_length,
        "conditions_by_tuning": selected_conditions,
        "output_sanitization": copy.deepcopy(generation.get("output_sanitization") or {}),
    }
    if scope == "local":
        common.update({
            "local_defaults": copy.deepcopy(generation.get("local_defaults") or {}),
            "condition_overrides": copy.deepcopy(generation.get("condition_overrides") or {}),
        })
    return common


def scoring_semantics(experiment: dict[str, Any], scope: str) -> dict[str, Any]:
    """Return only settings that can change Fast-DetectGPT score rows."""
    if scope == "local":
        modes = experiment.get("scoring_modes") or []
    elif scope == "cloud":
        modes = experiment.get("cloud_scoring_modes") or []
    else:
        raise ValueError(f"Unknown scoring scope: {scope}")
    return {
        "length": copy.deepcopy(experiment.get("length") or {}),
        "scoring_modes": copy.deepcopy(modes),
    }


def evaluation_computation_config(experiment: dict[str, Any], scope: str) -> dict[str, Any]:
    """Configuration that changes computed evaluation values.

    Most artifact switches merely serialize already-computed internal tables and
    therefore do not invalidate group checkpoints. Building an error ledger is the
    exception because it requires retaining per-example predictions.
    """
    resolved = resolve_evaluation_config(experiment, scope)
    artifacts = dict(resolved.pop("artifacts", {}) or {})
    metrics = dict(resolved.get("metrics") or {})
    resolved["build_error_ledger"] = bool(
        artifacts.get("error_ledger_parquet", True) or metrics.get("bootstrap_ci", True)
    )
    return resolved
