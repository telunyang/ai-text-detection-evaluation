from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

from .config import load_yaml


PROFILE_ENV_KEYS = (
    "HF_HUB_DISABLE_XET",
    "HF_XET_HIGH_PERFORMANCE",
    "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY",
    "HF_HUB_DOWNLOAD_TIMEOUT",
    "HF_HUB_ETAG_TIMEOUT",
    "HF_HUB_VERBOSITY",
    "HF_XET_NUM_CONCURRENT_RANGE_GETS",
    "HF_XET_FIXED_DOWNLOAD_CONCURRENCY",
    "HF_XET_CHUNK_CACHE_SIZE_BYTES",
    "HF_XET_SHARD_CACHE_SIZE_LIMIT",
    "RUST_LOG",
)


@dataclass(frozen=True)
class DatasetStreamingPolicy:
    max_rounds: int
    retry_backoff_seconds: float
    seed_stride: int
    stop_after_no_progress_rounds: int

    def public_dict(self) -> dict[str, Any]:
        return {
            "max_rounds": self.max_rounds,
            "retry_backoff_seconds": self.retry_backoff_seconds,
            "seed_stride": self.seed_stride,
            "stop_after_no_progress_rounds": self.stop_after_no_progress_rounds,
        }


@dataclass(frozen=True)
class DownloadProfile:
    name: str
    description: str
    max_workers: int
    active_lock_policy: str
    lock_wait_timeout_seconds: float
    lock_poll_seconds: float
    stall_timeout_seconds: float
    progress_report_seconds: float
    max_attempts: int
    retry_backoff_seconds: float
    orphan_process_policy: str
    interrupt_grace_seconds: float
    terminate_grace_seconds: float
    environment: dict[str, str]
    dataset_streaming: DatasetStreamingPolicy
    reuse_complete_cache: bool
    verify_snapshot: bool
    cleanup_stale_locks: bool
    config_path: Path

    def public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "max_workers": self.max_workers,
            "active_lock_policy": self.active_lock_policy,
            "lock_wait_timeout_seconds": self.lock_wait_timeout_seconds,
            "lock_poll_seconds": self.lock_poll_seconds,
            "stall_timeout_seconds": self.stall_timeout_seconds,
            "progress_report_seconds": self.progress_report_seconds,
            "max_attempts": self.max_attempts,
            "retry_backoff_seconds": self.retry_backoff_seconds,
            "orphan_process_policy": self.orphan_process_policy,
            "interrupt_grace_seconds": self.interrupt_grace_seconds,
            "terminate_grace_seconds": self.terminate_grace_seconds,
            "environment": dict(self.environment),
            "dataset_streaming": self.dataset_streaming.public_dict(),
            "reuse_complete_cache": self.reuse_complete_cache,
            "verify_snapshot": self.verify_snapshot,
            "cleanup_stale_locks": self.cleanup_stale_locks,
            "config_path": str(self.config_path),
        }


def _positive_float(raw: Mapping[str, Any], key: str, default: float, profile_name: str) -> float:
    value = float(raw.get(key, default))
    if value <= 0:
        raise ValueError(f"download profile {profile_name!r}: {key} must be > 0")
    return value


def _nonnegative_float(raw: Mapping[str, Any], key: str, default: float, profile_name: str) -> float:
    value = float(raw.get(key, default))
    if value < 0:
        raise ValueError(f"download profile {profile_name!r}: {key} must be >= 0")
    return value


def resolve_download_profile(
    config_path: str | Path,
    requested_profile: str | None = None,
) -> DownloadProfile:
    path = Path(config_path).resolve()
    root = load_yaml(path).get("download") or {}
    name = str(
        requested_profile
        or os.getenv("FDG_DOWNLOAD_PROFILE")
        or root.get("default_profile")
        or "http_safe"
    )
    profiles = root.get("profiles") or {}
    if name not in profiles:
        raise KeyError(f"Unknown download profile {name!r}; available={sorted(profiles)}")
    raw = dict(profiles[name] or {})
    max_workers = int(raw.get("max_workers", 8))
    if max_workers < 1:
        raise ValueError(f"download profile {name!r}: max_workers must be >= 1")
    lock_policy = str(raw.get("active_lock_policy", "error"))
    if lock_policy not in {"error", "wait"}:
        raise ValueError(
            f"download profile {name!r}: active_lock_policy must be 'error' or 'wait'"
        )
    orphan_policy = str(raw.get("orphan_process_policy", root.get("orphan_process_policy", "terminate")))
    if orphan_policy not in {"error", "terminate"}:
        raise ValueError(
            f"download profile {name!r}: orphan_process_policy must be 'error' or 'terminate'"
        )
    environment = {str(key): str(value) for key, value in (raw.get("environment") or {}).items()}
    unknown = sorted(set(environment) - set(PROFILE_ENV_KEYS))
    if unknown:
        raise ValueError(f"download profile {name!r}: unsupported environment keys: {unknown}")

    streaming_raw = dict(root.get("dataset_streaming") or {})
    streaming_raw.update(dict(raw.get("dataset_streaming") or {}))
    max_rounds = int(streaming_raw.get("max_rounds", 4))
    retry_backoff_seconds = float(streaming_raw.get("retry_backoff_seconds", 5))
    seed_stride = int(streaming_raw.get("seed_stride", 1000003))
    stop_after_no_progress_rounds = int(streaming_raw.get("stop_after_no_progress_rounds", 2))
    if max_rounds < 1:
        raise ValueError(f"download profile {name!r}: dataset_streaming.max_rounds must be >= 1")
    if retry_backoff_seconds < 0:
        raise ValueError(
            f"download profile {name!r}: dataset_streaming.retry_backoff_seconds must be >= 0"
        )
    if seed_stride < 1:
        raise ValueError(f"download profile {name!r}: dataset_streaming.seed_stride must be >= 1")
    if stop_after_no_progress_rounds < 1:
        raise ValueError(
            f"download profile {name!r}: dataset_streaming.stop_after_no_progress_rounds must be >= 1"
        )
    streaming_policy = DatasetStreamingPolicy(
        max_rounds=max_rounds,
        retry_backoff_seconds=retry_backoff_seconds,
        seed_stride=seed_stride,
        stop_after_no_progress_rounds=stop_after_no_progress_rounds,
    )

    max_attempts = int(raw.get("max_attempts", 2))
    if max_attempts < 1:
        raise ValueError(f"download profile {name!r}: max_attempts must be >= 1")

    return DownloadProfile(
        name=name,
        description=str(raw.get("description") or ""),
        max_workers=max_workers,
        active_lock_policy=lock_policy,
        lock_wait_timeout_seconds=_positive_float(raw, "lock_wait_timeout_seconds", 600, name),
        lock_poll_seconds=_positive_float(raw, "lock_poll_seconds", 5, name),
        stall_timeout_seconds=_positive_float(raw, "stall_timeout_seconds", 1800, name),
        progress_report_seconds=_positive_float(raw, "progress_report_seconds", 30, name),
        max_attempts=max_attempts,
        retry_backoff_seconds=_nonnegative_float(raw, "retry_backoff_seconds", 15, name),
        orphan_process_policy=orphan_policy,
        interrupt_grace_seconds=_nonnegative_float(raw, "interrupt_grace_seconds", 15, name),
        terminate_grace_seconds=_nonnegative_float(raw, "terminate_grace_seconds", 5, name),
        environment=environment,
        dataset_streaming=streaming_policy,
        reuse_complete_cache=bool(root.get("reuse_complete_cache", True)),
        verify_snapshot=bool(root.get("verify_snapshot", True)),
        cleanup_stale_locks=bool(root.get("cleanup_stale_locks", False)),
        config_path=path,
    )


def effective_download_environment(
    profile: DownloadProfile,
    base_environment: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Return an environment for a worker plus externally overridden profile values."""
    env = dict(os.environ if base_environment is None else base_environment)
    overrides: dict[str, dict[str, str]] = {}
    for key, configured in profile.environment.items():
        if key in env and str(env[key]) != configured:
            overrides[key] = {"configured": configured, "effective": str(env[key])}
        else:
            env[key] = configured
    env["FDG_ACTIVE_DOWNLOAD_PROFILE"] = profile.name
    env["FDG_DOWNLOAD_CONFIG"] = str(profile.config_path)
    effective = {key: str(env[key]) for key in profile.environment}
    return env, overrides


def apply_download_profile(profile: DownloadProfile) -> dict[str, str]:
    """Apply a profile before importing huggingface_hub/datasets/transformers.

    Caller-exported HF_* variables retain precedence. The selected profile is
    still recorded so reports can reproduce the effective transfer strategy.
    """
    env, _ = effective_download_environment(profile)
    effective: dict[str, str] = {}
    for key in profile.environment:
        os.environ[key] = env[key]
        effective[key] = env[key]
    os.environ["FDG_ACTIVE_DOWNLOAD_PROFILE"] = profile.name
    os.environ["FDG_DOWNLOAD_CONFIG"] = str(profile.config_path)
    return effective


def repo_storage_dir(cache_dir: str | Path, repo_id: str, repo_type: str = "model") -> Path:
    prefix = {"model": "models", "dataset": "datasets", "space": "spaces"}.get(repo_type, repo_type + "s")
    storage_name = f"{prefix}--{repo_id.replace('/', '--')}"
    return Path(cache_dir) / storage_name


def repo_lock_dir(cache_dir: str | Path, repo_id: str, repo_type: str = "model") -> Path:
    return Path(cache_dir) / ".locks" / repo_storage_dir(cache_dir, repo_id, repo_type).name


def _linux_lock_holder_pids(path: Path) -> list[int]:
    """Read Linux /proc/locks and return PIDs holding this inode.

    This is diagnostic-only. The authoritative active/stale decision remains a
    non-blocking FileLock acquisition, which also works on non-Linux systems.
    """
    proc_locks = Path("/proc/locks")
    if not proc_locks.is_file():
        return []
    try:
        stat = path.stat()
        expected_major = os.major(stat.st_dev)
        expected_minor = os.minor(stat.st_dev)
        expected_inode = stat.st_ino
        holders: set[int] = set()
        for line in proc_locks.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                pid = int(parts[4])
                major_hex, minor_hex, inode_raw = parts[5].split(":", 2)
                major = int(major_hex, 16)
                minor = int(minor_hex, 16)
                inode = int(inode_raw)
            except (TypeError, ValueError):
                continue
            if (major, minor, inode) == (expected_major, expected_minor, expected_inode):
                holders.add(pid)
        return sorted(holders)
    except OSError:
        return []


def _process_detail(pid: int) -> dict[str, Any]:
    try:
        import psutil

        process = psutil.Process(pid)
        return {
            "pid": pid,
            "ppid": process.ppid(),
            "status": process.status(),
            "create_time": process.create_time(),
            "cmdline": process.cmdline(),
        }
    except Exception as exc:
        return {"pid": pid, "error": repr(exc)}


def inspect_repo_locks(
    cache_dir: str | Path,
    repo_id: str,
    *,
    cleanup_stale: bool,
) -> dict[str, Any]:
    """Distinguish actively held file locks from harmless stale lock files."""
    from filelock import FileLock, Timeout

    lock_dir = repo_lock_dir(cache_dir, repo_id)
    active: list[str] = []
    stale: list[str] = []
    cleaned: list[str] = []
    holders: dict[str, list[dict[str, Any]]] = {}
    if not lock_dir.is_dir():
        return {"active": active, "stale": stale, "cleaned": cleaned, "holders": holders}
    for path in sorted(lock_dir.glob("*.lock")):
        lock = FileLock(str(path))
        try:
            lock.acquire(timeout=0)
        except Timeout:
            active.append(str(path))
            pids = _linux_lock_holder_pids(path)
            holders[str(path)] = [_process_detail(pid) for pid in pids]
            continue
        else:
            lock.release()
            stale.append(str(path))
            if cleanup_stale:
                try:
                    path.unlink(missing_ok=True)
                    cleaned.append(str(path))
                except OSError:
                    pass
    return {"active": active, "stale": stale, "cleaned": cleaned, "holders": holders}


def format_lock_report(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    for lock_path in report.get("active") or []:
        details = (report.get("holders") or {}).get(lock_path) or []
        if not details:
            lines.append(lock_path)
            continue
        rendered = []
        for detail in details:
            cmdline = " ".join(str(item) for item in detail.get("cmdline") or [])
            rendered.append(
                f"pid={detail.get('pid')} ppid={detail.get('ppid')} "
                f"status={detail.get('status')} cmd={cmdline!r}"
            )
        lines.append(f"{lock_path} ({'; '.join(rendered)})")
    return "\n".join(lines)


def wait_for_repo_locks(
    cache_dir: str | Path,
    repo_id: str,
    profile: DownloadProfile,
) -> dict[str, Any]:
    started = time.monotonic()
    last_report = 0.0
    while True:
        report = inspect_repo_locks(
            cache_dir,
            repo_id,
            cleanup_stale=profile.cleanup_stale_locks,
        )
        if not report["active"]:
            return report
        rendered = format_lock_report(report)
        if profile.active_lock_policy == "error":
            raise RuntimeError(
                "Another process still holds Hugging Face locks for this repository. "
                "Do not delete the model cache while that process is alive. Active locks:\n"
                + rendered
            )
        elapsed = time.monotonic() - started
        if elapsed >= profile.lock_wait_timeout_seconds:
            raise RuntimeError(
                f"Timed out after {elapsed:.1f}s waiting for Hugging Face repository locks. "
                "The lock is active, not merely a leftover file. Holder details:\n"
                + rendered
            )
        if time.monotonic() - last_report >= profile.progress_report_seconds:
            print(
                f"[LOCK_WAIT] repo={repo_id} elapsed={elapsed:.1f}s "
                f"timeout={profile.lock_wait_timeout_seconds:.1f}s\n{rendered}",
                flush=True,
            )
            last_report = time.monotonic()
        time.sleep(profile.lock_poll_seconds)


def _weight_files_from_index(snapshot: Path, index_path: Path) -> list[str]:
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = payload.get("weight_map") or {}
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise ValueError(f"Weight index has no weight_map: {index_path}")
    return sorted({str(value) for value in weight_map.values()})


def build_snapshot_manifest(snapshot_path: str | Path) -> dict[str, Any]:
    snapshot = Path(snapshot_path)
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Cached model snapshot is missing: {snapshot}")

    files: list[dict[str, Any]] = []
    broken_links: list[str] = []
    for path in sorted(snapshot.rglob("*")):
        if path.is_symlink() and not path.exists():
            broken_links.append(str(path.relative_to(snapshot)))
            continue
        if not path.is_file():
            continue
        stat = path.stat()
        resolved = path.resolve()
        files.append(
            {
                "path": str(path.relative_to(snapshot)),
                "size": int(stat.st_size),
                "blob": resolved.name if resolved != path else None,
            }
        )
    if broken_links:
        raise ValueError(f"Broken snapshot links in {snapshot}: {broken_links[:10]}")
    if not files:
        raise ValueError(f"Cached model snapshot is empty: {snapshot}")

    paths = {item["path"] for item in files}
    if "config.json" not in paths:
        raise ValueError(f"Model snapshot has no config.json: {snapshot}")

    index_names = [
        name for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
        if name in paths
    ]
    if index_names:
        weight_files: list[str] = []
        for name in index_names:
            weight_files.extend(_weight_files_from_index(snapshot, snapshot / name))
        weight_files = sorted(set(weight_files))
    else:
        weight_files = sorted(
            name for name in paths
            if name.endswith(".safetensors") or name.endswith(".bin")
        )
    if not weight_files:
        raise ValueError(f"Model snapshot has no recognized weight files: {snapshot}")
    missing_weights = [name for name in weight_files if name not in paths]
    if missing_weights:
        raise ValueError(f"Model snapshot is missing indexed weight shards: {missing_weights[:10]}")
    zero_weights = [item["path"] for item in files if item["path"] in weight_files and item["size"] <= 0]
    if zero_weights:
        raise ValueError(f"Model snapshot has empty weight files: {zero_weights}")

    tokenizer_assets = {
        "tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json",
        "vocab.txt", "merges.txt",
    }
    if not (paths & tokenizer_assets):
        raise ValueError(f"Model snapshot has no recognized tokenizer vocabulary/model asset: {snapshot}")

    return {
        "snapshot_path": str(snapshot.resolve()),
        "revision": snapshot.name,
        "file_count": len(files),
        "total_bytes": sum(int(item["size"]) for item in files),
        "weight_files": weight_files,
        "files": files,
    }


def compare_snapshot_manifest(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
    for key in ("revision", "file_count", "total_bytes", "weight_files", "files"):
        if expected.get(key) != actual.get(key):
            raise ValueError(f"Cached snapshot manifest changed at {key}")
