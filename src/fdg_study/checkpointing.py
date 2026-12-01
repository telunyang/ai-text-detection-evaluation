from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable
from datetime import datetime, timezone
import json
import os
import shutil
import uuid

import pandas as pd

from .artifacts import canonical_hash, file_descriptor, utc_now


def checkpoint_fingerprint(
    *,
    stage: str,
    config_paths: Iterable[str | Path] = (),
    input_paths: Iterable[str | Path] = (),
    parameters: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build a stable fingerprint for an in-stage checkpoint.

    Checkpoints intentionally exclude source-code hashes. A checkpoint schema version
    and the stage-specific parameters must be bumped whenever incompatible code changes
    are introduced. This permits safe resume after ordinary code-only maintenance while
    still invalidating on data/config/model changes.
    """

    payload = {
        "stage": stage,
        "configs": [file_descriptor(path) for path in config_paths],
        "inputs": [file_descriptor(path) for path in input_paths],
        "parameters": parameters or {},
    }
    return canonical_hash(payload), payload



class CheckpointMigrationSafetyError(RuntimeError):
    """Raised before a resumable checkpoint would discard too many prior rows."""


def _safe_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def atomic_parquet(frame: pd.DataFrame, path: str | Path) -> None:
    actual = Path(path)
    actual.parent.mkdir(parents=True, exist_ok=True)
    temporary = actual.with_suffix(actual.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, actual)


def atomic_text(path: str | Path, text: str) -> None:
    actual = Path(path)
    actual.parent.mkdir(parents=True, exist_ok=True)
    temporary = actual.with_suffix(actual.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, actual)


def _key_tuple(row: dict[str, Any], key_columns: tuple[str, ...]) -> tuple[str, ...]:
    return tuple("" if row.get(column) is None else str(row.get(column)) for column in key_columns)


@dataclass
class ParquetCheckpoint:
    """Atomic row-level checkpoint for long-running deterministic stages."""

    output: Path
    key_columns: tuple[str, ...]
    fingerprint: str
    fingerprint_payload: dict[str, Any]
    enabled: bool = True
    checkpoint_every: int = 1
    retry_non_ok: bool = True
    state_extra: dict[str, Any] = field(default_factory=dict)
    migration_safety_enabled: bool = True
    backup_before_migration: bool = True
    max_stale_rejection_fraction: float = 0.05
    minimum_stale_rows_for_abort: int = 5
    on_excess_stale_rejection: str = "error"
    backup_directory_name: str = ".checkpoint_backups"
    rows_by_key: dict[tuple[str, ...], dict[str, Any]] = field(default_factory=dict, init=False)
    loaded_rows: int = field(default=0, init=False)
    dirty_items: int = field(default=0, init=False)
    resume_mode: str = field(default="none", init=False)
    rejected_rows: int = field(default=0, init=False)
    rejected_non_ok_rows: int = field(default=0, init=False)
    rejected_stale_rows: int = field(default=0, init=False)
    candidate_rows: int = field(default=0, init=False)
    migration_backup_paths: tuple[str, ...] = field(default=(), init=False)

    @property
    def partial_path(self) -> Path:
        return self.output.with_suffix(".partial" + self.output.suffix)

    @property
    def state_path(self) -> Path:
        return self.output.with_suffix(self.output.suffix + ".checkpoint.json")

    def _state_matches(self) -> bool:
        if not self.state_path.is_file():
            return False
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        return state.get("fingerprint") == self.fingerprint

    def _backup_checkpoint_sources(self, candidates: list[Path], *, reason: str) -> tuple[str, ...]:
        existing = [path for path in [*candidates, self.state_path] if path.is_file()]
        if not existing:
            return ()
        backup_root = (
            self.output.parent
            / self.backup_directory_name
            / self.output.name
            / f"{_safe_timestamp()}-{uuid.uuid4().hex[:8]}"
        )
        backup_root.mkdir(parents=True, exist_ok=False)
        copied: list[str] = []
        for source in existing:
            destination = backup_root / source.name
            shutil.copy2(source, destination)
            copied.append(str(destination))
        _atomic_json(
            backup_root / "backup.json",
            {
                "created_at": utc_now(),
                "reason": reason,
                "output": str(self.output),
                "source_files": [str(path) for path in existing],
                "backup_files": copied,
                "fingerprint": self.fingerprint,
            },
        )
        return tuple(copied)

    def load(
        self,
        *,
        allow_migration: bool = False,
        row_validator: Callable[[dict[str, Any]], bool | dict[str, Any] | None] | None = None,
    ) -> pd.DataFrame:
        """Load resumable rows, optionally migrating a prior input-sized checkpoint.

        Exact checkpoint fingerprints are preferred. Long-running stages whose input
        is a deterministic superset may opt into migration and validate every retained
        row against the current input/configuration. This is what lets a paid Cloud
        sample grow from 50 to 100 without repeating the first 50 API requests.
        """
        if not self.enabled:
            self.rows_by_key = {}
            return pd.DataFrame()
        exact = self._state_matches()
        if not exact and not allow_migration:
            self.rows_by_key = {}
            return pd.DataFrame()
        candidates = [path for path in (self.output, self.partial_path) if path.is_file()]
        # When both files exist, retain duplicate keys from the newest file. This covers
        # both an interrupted rerun (newer partial) and a crash after final output was
        # atomically committed but before the partial file was removed (newer output).
        candidates.sort(key=lambda path: (path.stat().st_mtime_ns, path == self.output))
        frames: list[pd.DataFrame] = []
        read_failures: list[tuple[Path, Exception]] = []
        for candidate in candidates:
            try:
                frames.append(pd.read_parquet(candidate))
            except Exception as exc:
                read_failures.append((candidate, exc))
        if read_failures and self.migration_safety_enabled:
            self.migration_backup_paths = self._backup_checkpoint_sources(candidates, reason="checkpoint_read_failure")
            details = "; ".join(f"{path}: {exc!r}" for path, exc in read_failures)
            backup_text = ", ".join(self.migration_backup_paths) or "backup unavailable"
            raise CheckpointMigrationSafetyError(
                "Checkpoint resume safety stopped execution because an existing checkpoint "
                f"could not be read ({details}). Existing files were preserved at: {backup_text}."
            )
        if not frames:
            return pd.DataFrame()
        frame = pd.concat(frames, ignore_index=True)
        missing = set(self.key_columns) - set(frame.columns)
        if missing:
            if self.migration_safety_enabled:
                self.migration_backup_paths = self._backup_checkpoint_sources(candidates, reason="checkpoint_schema_mismatch")
                backup_text = ", ".join(self.migration_backup_paths) or "backup unavailable"
                raise CheckpointMigrationSafetyError(
                    "Checkpoint resume safety stopped execution because existing checkpoint "
                    f"files are missing key columns {sorted(missing)}. Existing files were "
                    f"preserved at: {backup_text}."
                )
            return pd.DataFrame()
        frame = frame.drop_duplicates(list(self.key_columns), keep="last").reset_index(drop=True)
        self.candidate_rows = len(frame)
        rejected_non_ok = 0
        rejected_stale = 0
        for original in frame.to_dict("records"):
            row = dict(original)
            if self.retry_non_ok and "status" in row and str(row.get("status")) != "ok":
                rejected_non_ok += 1
                continue
            if row_validator is not None:
                checked = row_validator(row)
                if checked is False or checked is None:
                    rejected_stale += 1
                    continue
                if isinstance(checked, dict):
                    row = checked
            self.rows_by_key[_key_tuple(row, self.key_columns)] = row
        self.loaded_rows = len(self.rows_by_key)
        self.rejected_non_ok_rows = rejected_non_ok
        self.rejected_stale_rows = rejected_stale
        self.rejected_rows = rejected_non_ok + rejected_stale
        self.resume_mode = "exact" if exact else "migrated"

        backup_reason = None
        if self.migration_safety_enabled:
            if not exact and self.backup_before_migration:
                backup_reason = "checkpoint_migration"
            elif rejected_stale > 0:
                backup_reason = "stale_rows_rejected"
        if backup_reason is not None:
            self.migration_backup_paths = self._backup_checkpoint_sources(candidates, reason=backup_reason)

        denominator = max(1, self.candidate_rows)
        stale_fraction = rejected_stale / denominator
        excessive_rejection = (
            self.migration_safety_enabled
            and rejected_stale >= max(1, int(self.minimum_stale_rows_for_abort))
            and stale_fraction > float(self.max_stale_rejection_fraction)
        )
        if excessive_rejection and self.on_excess_stale_rejection != "allow":
            backup_text = ", ".join(self.migration_backup_paths) or "backup unavailable"
            raise CheckpointMigrationSafetyError(
                "Checkpoint resume safety stopped execution: "
                f"{rejected_stale}/{self.candidate_rows} rows "
                f"({stale_fraction:.2%}) were rejected as stale, exceeding "
                f"the configured limit {float(self.max_stale_rejection_fraction):.2%}. "
                f"Existing checkpoint files were preserved at: {backup_text}. "
                "Review configuration/semantic changes before explicitly allowing a rerun."
            )
        return self.frame()

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.rows_by_key.values()))

    def has(self, key: tuple[Any, ...]) -> bool:
        normalized = tuple("" if value is None else str(value) for value in key)
        return normalized in self.rows_by_key

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        normalized = tuple("" if value is None else str(value) for value in key)
        return self.rows_by_key.get(normalized)

    def remove_prefix(self, prefix: tuple[Any, ...]) -> None:
        normalized = tuple("" if value is None else str(value) for value in prefix)
        targets = [key for key in self.rows_by_key if key[: len(normalized)] == normalized]
        for key in targets:
            self.rows_by_key.pop(key, None)
        if targets:
            self.dirty_items += 1

    def add(self, row: dict[str, Any], *, flush: bool = True) -> None:
        key = _key_tuple(row, self.key_columns)
        self.rows_by_key[key] = dict(row)
        self.dirty_items += 1
        if flush and self.dirty_items >= max(1, int(self.checkpoint_every)):
            self.flush(status="running")

    def add_many(self, rows: Iterable[dict[str, Any]], *, flush: bool = True) -> None:
        for row in rows:
            self.rows_by_key[_key_tuple(row, self.key_columns)] = dict(row)
        self.dirty_items += 1
        if flush and self.dirty_items >= max(1, int(self.checkpoint_every)):
            self.flush(status="running")

    def flush(self, *, status: str = "running", extra: dict[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        frame = self.frame()
        if not frame.empty or len(frame.columns) > 0:
            atomic_parquet(frame, self.partial_path)
        _atomic_json(
            self.state_path,
            {
                "status": status,
                "updated_at": utc_now(),
                "fingerprint": self.fingerprint,
                "fingerprint_payload": self.fingerprint_payload,
                "output": str(self.output),
                "partial_path": str(self.partial_path),
                "key_columns": list(self.key_columns),
                "rows": len(self.rows_by_key),
                "loaded_rows": self.loaded_rows,
                "resume_mode": self.resume_mode,
                "rejected_rows": self.rejected_rows,
                "rejected_non_ok_rows": self.rejected_non_ok_rows,
                "rejected_stale_rows": self.rejected_stale_rows,
                "candidate_rows": self.candidate_rows,
                "migration_backup_paths": list(self.migration_backup_paths),
                **self.state_extra,
                **(extra or {}),
            },
        )
        self.dirty_items = 0

    def finalize(self, *, extra: dict[str, Any] | None = None) -> pd.DataFrame:
        frame = self.frame()
        atomic_parquet(frame, self.output)
        if self.enabled:
            _atomic_json(
                self.state_path,
                {
                    "status": "complete",
                    "updated_at": utc_now(),
                    "fingerprint": self.fingerprint,
                    "fingerprint_payload": self.fingerprint_payload,
                    "output": str(self.output),
                    "key_columns": list(self.key_columns),
                    "rows": len(frame),
                    "resume_mode": self.resume_mode,
                    "rejected_rows": self.rejected_rows,
                    "rejected_non_ok_rows": self.rejected_non_ok_rows,
                    "rejected_stale_rows": self.rejected_stale_rows,
                    "candidate_rows": self.candidate_rows,
                    "migration_backup_paths": list(self.migration_backup_paths),
                    **self.state_extra,
                    **(extra or {}),
                },
            )
            self.partial_path.unlink(missing_ok=True)
        return frame


def checkpoint_policy(resume_config: dict[str, Any], stage_name: str) -> dict[str, Any]:
    root = dict(resume_config.get("resume", resume_config) or {})
    checkpoints = dict(root.get("checkpoints") or {})
    common = dict(checkpoints.get("defaults") or {})
    stage = dict(checkpoints.get(stage_name) or {})
    merged = {**common, **stage}
    migration = dict(root.get("migration_safety") or {})
    return {
        "enabled": bool(merged.get("enabled", root.get("enabled", True))),
        "checkpoint_every": max(1, int(merged.get("checkpoint_every", 1))),
        "retry_non_ok": bool(merged.get("retry_non_ok", True)),
        "migration_safety_enabled": bool(migration.get("enabled", True)),
        "backup_before_migration": bool(migration.get("backup_before_migration", True)),
        "max_stale_rejection_fraction": float(migration.get("max_stale_rejection_fraction", 0.05)),
        "minimum_stale_rows_for_abort": max(1, int(migration.get("minimum_stale_rows_for_abort", 5))),
        "on_excess_stale_rejection": str(migration.get("on_excess_stale_rejection", "error")),
        "backup_directory_name": str(migration.get("backup_directory_name", ".checkpoint_backups")),
    }
