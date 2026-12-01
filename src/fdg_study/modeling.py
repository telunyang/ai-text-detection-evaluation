from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import gc
import logging
import os
import re

from .config import apply_environment, resolve_model_hardware
from .dependencies import (
    incompatible_dependencies,
    local_stack_repair_command,
    missing_dependencies,
)

LOGGER = logging.getLogger(__name__)


ATTENTION_BACKENDS = {
    "auto",
    "eager",
    "sdpa",
    "flash_attention_2",
    "flash_attention_3",
    "flash_attention_4",
    "flex_attention",
}


def _resolve_attention_backend(
    loading: dict[str, Any], hardware: dict[str, Any], model_entry: dict[str, Any] | None = None
) -> str:
    """Resolve the configured attention backend with model override precedence.

    All project configuration uses ``loading.attention_backend`` and
    ``hardware.defaults.attention_backend``. ``auto`` deliberately omits the
    Transformers argument and lets the library choose.
    """
    configured = loading.get("attention_backend")
    if configured in (None, "") and model_entry is not None:
        family = str(model_entry.get("family") or "")
        configured = dict(hardware.get("attention_backend_by_family") or {}).get(family)
    if configured in (None, ""):
        configured = hardware.get("attention_backend")
    normalized = str(configured or "auto").strip().lower()
    if normalized not in ATTENTION_BACKENDS:
        raise ValueError(
            f"Unsupported attention backend {configured!r}. "
            f"Choose one of {sorted(ATTENTION_BACKENDS)}."
        )
    return normalized


def resolve_local_runtime_semantics(
    model_entry: dict[str, Any], hardware_config: dict[str, Any]
) -> dict[str, Any]:
    """Settings outside the model file that can change local numeric outputs.

    This payload participates in row-level resume fingerprints.  Changing the
    attention backend or hardware placement therefore cannot silently mix old
    and new generation/scoring rows.
    """
    hardware = resolve_model_hardware(hardware_config, model_entry)["hardware"]
    loading = dict(model_entry.get("loading") or {})
    quantization = dict(hardware.get("quantization") or {})
    quantization.update(model_entry.get("quantization") or {})
    quantization.update(loading.get("quantization") or {})
    return {
        "attention_backend": _resolve_attention_backend(loading, hardware, model_entry),
        "dtype": str(loading.get("dtype", model_entry.get("dtype", hardware.get("dtype", "bfloat16")))),
        "quantization": quantization,
        "hardware_profile": hardware.get("profile_name"),
        "placement_strategy": hardware.get("placement_strategy"),
        "allowed_gpus": list(hardware.get("allowed_gpus") or []),
        "device_map": hardware.get("device_map"),
    }


def _reported_attention_backend(model: Any) -> str | None:
    candidates = [getattr(model, "config", None)]
    root = candidates[0]
    if root is not None:
        text_config = getattr(root, "text_config", None)
        if text_config is not None:
            candidates.append(text_config)
        get_text_config = getattr(root, "get_text_config", None)
        if callable(get_text_config):
            try:
                candidates.append(get_text_config())
            except Exception:
                pass
    for config in candidates:
        if config is None:
            continue
        for key in ("_attn_implementation", "attn_implementation"):
            value = getattr(config, key, None)
            if value not in (None, ""):
                return str(value)
    return None


def _torch_dtype(name: str):
    import torch

    normalized = str(name).lower().replace("torch.", "")
    if normalized == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[normalized]


def _normalize_max_memory(raw: dict[Any, Any] | None) -> dict[Any, str] | None:
    if not raw:
        return None
    result: dict[Any, str] = {}
    for key, value in raw.items():
        try:
            key = int(key)
        except (TypeError, ValueError):
            pass
        result[key] = str(value)
    return result


def _memory_to_bytes(value: Any) -> int:
    if isinstance(value, int):
        return value
    text = str(value).strip()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([KMGT]?i?B)?", text, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Unsupported memory value: {value!r}")
    amount = float(match.group(1))
    unit = (match.group(2) or "B").upper()
    binary = {"B": 1, "KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}
    decimal = {"KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12}
    factor = binary.get(unit, decimal.get(unit))
    if factor is None:
        raise ValueError(f"Unsupported memory unit in {value!r}")
    return int(amount * factor)


def _format_gib(value: int) -> str:
    return f"{value / (2**30):.2f}GiB"


def _weight_bytes_per_parameter(dtype: Any, model_entry: dict[str, Any], quant: dict[str, Any]) -> float:
    if bool(quant.get("enabled", False)):
        return int(quant.get("bits", 4)) / 8.0
    native = str(model_entry.get("native_quantization") or "").lower()
    if native in {"mxfp4", "fp4", "int4"}:
        return 0.5
    normalized = str(dtype).lower()
    if normalized == "auto":
        # Most non-native-quantized checkpoints in this project are BF16.
        return 2.0
    if any(token in normalized for token in ("bfloat16", "float16", "bf16", "fp16")):
        return 2.0
    if any(token in normalized for token in ("float32", "fp32")):
        return 4.0
    return 2.0


def _estimated_weight_bytes(
    model_entry: dict[str, Any], dtype: Any, quant: dict[str, Any], safety_factor: float
) -> int | None:
    parameters_b = model_entry.get("total_parameters_b")
    if parameters_b is None:
        return None
    try:
        parameter_count = float(parameters_b) * 1_000_000_000
    except (TypeError, ValueError):
        return None
    return int(parameter_count * _weight_bytes_per_parameter(dtype, model_entry, quant) * safety_factor)


def _resolve_runtime_placement(
    model_entry: dict[str, Any], hardware: dict[str, Any], dtype: Any, quant: dict[str, Any]
) -> tuple[Any, dict[Any, int | str] | None, dict[str, Any]]:
    import torch

    requested_device_map = hardware.get("device_map", "auto")
    requested_max_memory = _normalize_max_memory(hardware.get("max_memory")) or {}
    allowed = [int(index) for index in hardware.get("allowed_gpus", [])]
    if not allowed:
        allowed = sorted(key for key in requested_max_memory if isinstance(key, int))

    if isinstance(requested_device_map, dict):
        return requested_device_map, requested_max_memory or None, {
            "strategy": "explicit_device_map",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    if allowed and not torch.cuda.is_available():
        raise RuntimeError(
            "The selected hardware profile requires CUDA, but torch.cuda.is_available() is false. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}. "
            "Run nvidia-smi and verify that the generation process can see the configured GPUs."
        )
    visible_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    unavailable = [index for index in allowed if index < 0 or index >= visible_count]
    if unavailable:
        raise RuntimeError(
            f"The hardware profile requests logical GPUs {unavailable}, but this process sees "
            f"{visible_count} CUDA device(s). CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}."
        )

    guard = dict(hardware.get("runtime_memory_guard") or {})
    guard_enabled = bool(guard.get("enabled", True))
    clamp = bool(guard.get("clamp_to_current_free_memory", True))
    reserve = _memory_to_bytes(guard.get("reserve_per_gpu", "1GiB"))
    minimum = _memory_to_bytes(guard.get("minimum_usable_per_gpu", "512MiB"))
    safety_factor = float(guard.get("weight_safety_factor", 1.15))

    effective_max_memory: dict[Any, int | str] = {}
    gpu_diagnostics: dict[str, Any] = {}
    for index in allowed:
        requested = _memory_to_bytes(requested_max_memory.get(index, "22GiB"))
        free, total = torch.cuda.mem_get_info(index)
        usable_free = max(0, int(free) - reserve)
        effective = min(requested, usable_free) if guard_enabled and clamp else requested
        gpu_diagnostics[str(index)] = {
            "name": torch.cuda.get_device_name(index),
            "free": _format_gib(int(free)),
            "total": _format_gib(int(total)),
            "requested_cap": _format_gib(requested),
            "effective_cap": _format_gib(effective),
        }
        if effective < minimum:
            raise RuntimeError(
                f"GPU {index} has only {_format_gib(int(free))} free; after reserving "
                f"{_format_gib(reserve)}, only {_format_gib(effective)} remains. "
                "Stop other GPU jobs or select another hardware profile before retrying."
            )
        effective_max_memory[index] = effective

    allow_cpu = bool(hardware.get("allow_cpu_offload", False))
    allow_disk = bool(hardware.get("allow_disk_offload", False))
    if allow_cpu and "cpu" in requested_max_memory:
        effective_max_memory["cpu"] = requested_max_memory["cpu"]

    estimated = _estimated_weight_bytes(model_entry, dtype, quant, safety_factor)
    gpu_capacity = sum(int(value) for key, value in effective_max_memory.items() if isinstance(key, int))
    if estimated is not None and not allow_cpu and estimated > gpu_capacity:
        raise RuntimeError(
            f"Estimated model-weight requirement {_format_gib(estimated)} exceeds the currently usable "
            f"GPU capacity {_format_gib(gpu_capacity)} for profile {hardware.get('profile_name')!r}. "
            "The loader will not silently offload the whole model to disk. Free GPU memory, "
            "choose a wider GPU profile, or explicitly enable CPU offload."
        )

    strategy = str(hardware.get("placement_strategy") or "auto_gpu_only")
    if strategy == "single_gpu":
        if len(allowed) != 1:
            raise ValueError(f"single_gpu placement requires exactly one allowed GPU, found {allowed}")
        device_map: Any = {"": allowed[0]}
        max_memory = None
    elif strategy in {"auto_gpu_only", "auto_cpu_offload"}:
        device_map = requested_device_map
        max_memory = effective_max_memory or None
    else:
        raise ValueError(f"Unsupported placement_strategy: {strategy!r}")

    diagnostics = {
        "strategy": strategy,
        "profile": hardware.get("profile_name"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_cuda_devices": visible_count,
        "gpus": gpu_diagnostics,
        "estimated_weight_requirement": _format_gib(estimated) if estimated is not None else None,
        "allow_cpu_offload": allow_cpu,
        "allow_disk_offload": allow_disk,
    }
    return device_map, max_memory, diagnostics


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    input_device: Any
    model_id: str
    hf_name: str
    tuning: str
    hardware_profile: str
    requested_attention_backend: str
    resolved_attention_backend: str | None

    def close(self) -> None:
        import torch

        del self.model
        del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def resolve_input_device(model):
    import torch

    try:
        device = model.get_input_embeddings().weight.device
        if device.type != "meta":
            return device
    except Exception:
        pass
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _check_transformers_kernel_stack() -> None:
    relevant = {"transformers", "kernels"}
    missing = [item for item in missing_dependencies(["local"]) if item.module in relevant]
    incompatible = [item for item in incompatible_dependencies(["local"]) if item.module in relevant]
    if not missing and not incompatible:
        return

    details: list[str] = []
    details.extend(f"missing {item.requirement}" for item in missing)
    details.extend(
        f"{item.module}={item.installed_version!r} does not satisfy {item.requirement}"
        for item in incompatible
    )
    raise RuntimeError(
        "Unsupported Transformers/kernels runtime: " + "; ".join(details) + ". "
        "The project pins a tested pair because Transformers 5.10.x and kernels >=0.15 "
        "fail while importing ordinary Qwen models. Repair with: "
        + local_stack_repair_command()
    )


def load_causal_lm(model_entry: dict[str, Any], hardware_config: dict[str, Any]) -> LoadedModel:
    apply_environment(hardware_config)
    _check_transformers_kernel_stack()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except Exception as exc:
        message = str(exc)
        hint = ""
        if "Either a revision or a version must be specified" in message:
            hint = (
                " This is the known Transformers 5.10.x / kernels >=0.15 incompatibility."
            )
        raise RuntimeError(
            "Unable to import the supported local-model runtime." + hint + " Repair with: "
            + local_stack_repair_command()
        ) from exc

    resolved_config = resolve_model_hardware(hardware_config, model_entry)
    hardware = resolved_config["hardware"]
    loading = dict(model_entry.get("loading") or {})
    dtype = _torch_dtype(loading.get("dtype", model_entry.get("dtype", hardware.get("dtype", "bfloat16"))))
    quant = dict(hardware.get("quantization") or {})
    quant.update(model_entry.get("quantization") or {})
    quant.update(loading.get("quantization") or {})
    attention_backend = _resolve_attention_backend(loading, hardware, model_entry)

    cache_dir = os.environ.get("HF_HUB_CACHE")
    local_files_only = bool(loading.get("local_files_only", True))
    device_map, max_memory, placement_diagnostics = _resolve_runtime_placement(
        model_entry, hardware, dtype, quant
    )
    kwargs: dict[str, Any] = {
        "device_map": device_map,
        "dtype": dtype,
        "trust_remote_code": bool(loading.get("trust_remote_code", hardware.get("trust_remote_code", True))),
        "low_cpu_mem_usage": bool(loading.get("low_cpu_mem_usage", hardware.get("low_cpu_mem_usage", True))),
        "local_files_only": local_files_only,
    }
    if max_memory:
        kwargs["max_memory"] = max_memory
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if attention_backend != "auto":
        kwargs["attn_implementation"] = attention_backend
    for option in ("use_safetensors", "revision"):
        value = loading.get(option)
        if value is not None:
            kwargs[option] = value

    offload_folder = hardware.get("offload_folder")
    if bool(hardware.get("allow_disk_offload", False)) and offload_folder:
        os.makedirs(offload_folder, exist_ok=True)
        kwargs["offload_folder"] = offload_folder
        kwargs["offload_state_dict"] = True

    if bool(quant.get("enabled", False)):
        bits = int(quant.get("bits", 4))
        if bits not in {4, 8}:
            raise ValueError("Quantization bits must be 4 or 8")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=bits == 4,
            load_in_8bit=bits == 8,
            bnb_4bit_compute_dtype=_torch_dtype(quant.get("compute_dtype", "bfloat16")),
            bnb_4bit_use_double_quant=bool(quant.get("use_double_quant", True)),
            bnb_4bit_quant_type=str(quant.get("quant_type", "nf4")),
        )

    hf_name = str(model_entry["hf_name"])
    LOGGER.info("[PLACEMENT] %s", placement_diagnostics)
    LOGGER.info(
        "Loading %s profile=%s device_map=%s max_memory=%s dtype=%s attention_backend=%s local_files_only=%s cache_dir=%s",
        hf_name,
        hardware.get("profile_name"),
        kwargs["device_map"],
        kwargs.get("max_memory"),
        dtype,
        attention_backend,
        local_files_only,
        cache_dir,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_name, **kwargs)
    except Exception as exc:
        message = str(exc)
        if "Either a revision or a version must be specified" in message:
            raise RuntimeError(
                "Transformers/kernels compatibility failure while importing the model. Repair with: "
                + local_stack_repair_command()
            ) from exc
        if "offload the whole model to the disk" in message.lower():
            raise RuntimeError(
                f"Accelerate mapped the whole model {hf_name} to disk. This is blocked because disk-only "
                f"execution is not a valid local experiment configuration. Placement diagnostics: "
                f"{placement_diagnostics}. Stop other GPU jobs or select a profile with enough usable GPU/CPU memory."
            ) from exc
        if local_files_only and any(token in message.lower() for token in ("couldn't connect", "not find", "not found", "local")):
            raise RuntimeError(
                f"Model {hf_name} is not complete in the project Hugging Face cache {cache_dir!r}. "
                "Run the model-download stage before local generation."
            ) from exc
        raise
    model.eval()
    resolved_attention_backend = _reported_attention_backend(model)
    try:
        import torch

        attention_diagnostics = {
            "configured": attention_backend,
            "model_reported": resolved_attention_backend,
            "flash_sdpa_available": bool(torch.backends.cuda.is_flash_attention_available())
            if torch.cuda.is_available() else False,
            "flash_sdpa_enabled": bool(torch.backends.cuda.flash_sdp_enabled())
            if torch.cuda.is_available() else False,
            "memory_efficient_sdpa_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled())
            if torch.cuda.is_available() else False,
        }
    except Exception:
        attention_diagnostics = {
            "configured": attention_backend,
            "model_reported": resolved_attention_backend,
        }
    LOGGER.info("[ATTENTION] %s", attention_diagnostics)
    tokenizer_cfg = dict(model_entry.get("tokenizer") or {})
    tokenizer_kwargs: dict[str, Any] = {
        "use_fast": bool(tokenizer_cfg.get("use_fast", True)),
        "trust_remote_code": bool(
            tokenizer_cfg.get(
                "trust_remote_code",
                loading.get("trust_remote_code", hardware.get("trust_remote_code", True)),
            )
        ),
        "local_files_only": local_files_only,
    }
    if cache_dir:
        tokenizer_kwargs["cache_dir"] = cache_dir
    if tokenizer_cfg.get("revision") is not None:
        tokenizer_kwargs["revision"] = tokenizer_cfg["revision"]
    tokenizer = AutoTokenizer.from_pretrained(hf_name, **tokenizer_kwargs)
    for attribute in (
        "padding_side", "truncation_side", "model_max_length",
        "clean_up_tokenization_spaces", "add_bos_token", "add_eos_token",
    ):
        value = tokenizer_cfg.get(attribute)
        if value is not None and hasattr(tokenizer, attribute):
            setattr(tokenizer, attribute, value)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    input_device = resolve_input_device(model)

    if hasattr(model, "hf_device_map"):
        LOGGER.info("hf_device_map=%s", model.hf_device_map)
    LOGGER.info("input_device=%s dtype=%s", input_device, next(model.parameters()).dtype)
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        input_device=input_device,
        model_id=str(model_entry["id"]),
        hf_name=hf_name,
        tuning=str(model_entry.get("tuning", "unknown")),
        hardware_profile=str(hardware.get("profile_name", "")),
        requested_attention_backend=attention_backend,
        resolved_attention_backend=resolved_attention_backend,
    )
