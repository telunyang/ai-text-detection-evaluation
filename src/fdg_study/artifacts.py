from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json
import os


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    actual = Path(path)
    digest = hashlib.sha256()
    with actual.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(paths: Iterable[str | Path], suffixes: tuple[str, ...] = (".py", ".sh")) -> str:
    digest = hashlib.sha256()
    files: list[Path] = []
    for item in paths:
        path = Path(item)
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(p for p in path.rglob("*") if p.is_file() and p.suffix in suffixes)
    for file in sorted(files, key=lambda p: str(p)):
        digest.update(str(file).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(file).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def file_descriptor(path: str | Path, *, hash_content: bool = True) -> dict[str, Any]:
    actual = Path(path)
    result: dict[str, Any] = {"path": str(actual)}
    if not actual.exists():
        result["exists"] = False
        return result
    result.update({"exists": True, "size": actual.stat().st_size, "mtime_ns": actual.stat().st_mtime_ns})
    if actual.is_file() and hash_content:
        result["sha256"] = sha256_file(actual)
    elif actual.is_dir():
        files = sorted(p for p in actual.rglob("*") if p.is_file())
        result["file_count"] = len(files)
        result["tree_sha256"] = canonical_hash([
            (str(p.relative_to(actual)), p.stat().st_size, sha256_file(p)) for p in files
        ])
    return result


def build_fingerprint(
    *,
    stage: str,
    config_paths: Iterable[str | Path] = (),
    input_paths: Iterable[str | Path] = (),
    parameters: dict[str, Any] | None = None,
    code_paths: Iterable[str | Path] = (),
) -> tuple[str, dict[str, Any]]:
    payload = {
        "stage": stage,
        "configs": [file_descriptor(path) for path in config_paths],
        "inputs": [file_descriptor(path) for path in input_paths],
        "parameters": parameters or {},
        "code_sha256": sha256_tree(code_paths),
    }
    return canonical_hash(payload), payload


def metadata_path(output: str | Path) -> Path:
    path = Path(output)
    if path.suffix:
        return path.with_suffix(path.suffix + ".meta.json")
    return path / "_stage.meta.json"


def _parquet_info(
    path: Path,
    required_columns: Iterable[str] = (),
    *,
    require_all_status_ok: bool = False,
    unique_key: Iterable[str] = (),
    unique_columns: Iterable[str] = (),
    non_null_columns: Iterable[str] = (),
    status_ok_non_null_columns: Iterable[str] = (),
    allowed_values: dict[str, Iterable[Any]] | None = None,
    verify_content_hash: bool = False,
    content_column: str = "content",
    content_hash_column: str = "content_sha256",
) -> dict[str, Any]:
    import pandas as pd

    data = pd.read_parquet(path)
    missing = sorted(set(required_columns) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    unique_key = tuple(str(value) for value in unique_key)
    unique_columns = tuple(str(value) for value in unique_columns)
    non_null_columns = tuple(str(value) for value in non_null_columns)
    status_ok_non_null_columns = tuple(str(value) for value in status_ok_non_null_columns)
    conditional_columns = set(status_ok_non_null_columns) | ({"status"} if status_ok_non_null_columns else set())
    hash_columns = {content_column, content_hash_column} if verify_content_hash else set()
    missing_contract = sorted((set(unique_key) | set(unique_columns) | set(non_null_columns) | conditional_columns | set((allowed_values or {})) | hash_columns) - set(data.columns))
    if missing_contract:
        raise ValueError(f"Contract columns missing in {path}: {missing_contract}")
    if unique_key and bool(data.duplicated(list(unique_key)).any()):
        duplicates = int(data.duplicated(list(unique_key), keep=False).sum())
        raise ValueError(f"Duplicate rows for key {list(unique_key)} in {path}: {duplicates}")
    for column in unique_columns:
        duplicate_mask = data[column].duplicated(keep=False)
        if bool(duplicate_mask.any()):
            raise ValueError(
                f"Duplicate values in required-unique column {column!r} of {path}: "
                f"{int(duplicate_mask.sum())}"
            )
    content_hash_mismatches = 0
    if verify_content_hash:
        computed = data[content_column].fillna("").astype(str).map(
            lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
        )
        recorded = data[content_hash_column].fillna("").astype(str).str.strip()
        mismatch = recorded.ne(computed)
        content_hash_mismatches = int(mismatch.sum())
        if content_hash_mismatches:
            raise ValueError(
                f"Content SHA-256 mismatch in {path}: {content_hash_mismatches} rows "
                f"between {content_column!r} and {content_hash_column!r}"
            )
    for column in non_null_columns:
        series = data[column]
        invalid = series.isna()
        if series.dtype == object or str(series.dtype).startswith("string"):
            invalid = invalid | series.fillna("").astype(str).str.strip().eq("")
        if bool(invalid.any()):
            raise ValueError(f"Null/blank values in required column {column!r} of {path}: {int(invalid.sum())}")
    ok_mask = data["status"].astype(str).eq("ok") if status_ok_non_null_columns else None
    for column in status_ok_non_null_columns:
        series = data[column]
        invalid = series.isna()
        if series.dtype == object or str(series.dtype).startswith("string"):
            invalid = invalid | series.fillna("").astype(str).str.strip().eq("")
        invalid = invalid & ok_mask
        if bool(invalid.any()):
            raise ValueError(
                f"Null/blank values for status=ok in column {column!r} of {path}: {int(invalid.sum())}"
            )
    allowed_report: dict[str, list[Any]] = {}
    for column, values in (allowed_values or {}).items():
        allowed = list(values)
        actual = data[column].dropna().unique().tolist()
        unexpected = [value for value in actual if value not in allowed]
        if unexpected:
            raise ValueError(f"Unexpected values in {path}:{column}: {unexpected[:20]}; allowed={allowed}")
        allowed_report[column] = actual
    status_counts = (
        data["status"].astype(str).value_counts(dropna=False).to_dict()
        if "status" in data.columns else {}
    )
    if require_all_status_ok and status_counts:
        invalid = {key: value for key, value in status_counts.items() if key != "ok" and int(value) > 0}
        if invalid:
            raise ValueError(f"Non-ok status values in {path}: {invalid}")
    exact_length_mismatches = 0
    if {"status", "target_token_count", "generated_token_count"}.issubset(data.columns):
        ok = data["status"].astype(str).eq("ok")
        target = pd.to_numeric(data["target_token_count"], errors="coerce")
        generated = pd.to_numeric(data["generated_token_count"], errors="coerce")
        mismatch = ok & (target.isna() | generated.isna() | target.ne(generated))
        exact_length_mismatches = int(mismatch.sum())
        if exact_length_mismatches:
            raise ValueError(
                f"Exact token-length contract failed in {path}: {exact_length_mismatches} status=ok rows "
                "have generated_token_count != target_token_count"
            )
        if "length_match_status" in data.columns:
            bad_status = ok & data["length_match_status"].fillna("").astype(str).ne("exact")
            if bool(bad_status.any()):
                raise ValueError(
                    f"Length status contract failed in {path}: {int(bad_status.sum())} status=ok rows "
                    "do not have length_match_status='exact'"
                )
    return {
        "rows": len(data),
        "columns": list(data.columns),
        "status_counts": status_counts,
        "unique_key": list(unique_key),
        "unique_columns": list(unique_columns),
        "content_hash_verified": bool(verify_content_hash),
        "content_hash_mismatches": content_hash_mismatches,
        "non_null_columns": list(non_null_columns),
        "status_ok_non_null_columns": list(status_ok_non_null_columns),
        "observed_allowed_values": allowed_report,
        "exact_length_mismatches": exact_length_mismatches,
    }


def _validate_model_marker(
    path: Path,
    expected_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    from .downloads import build_snapshot_manifest, compare_snapshot_manifest

    payload = json.loads(path.read_text(encoding="utf-8"))
    models = payload.get("models") or []
    if not models:
        raise ValueError(f"No model records in download marker: {path}")
    expected_cache = Path(expected_cache_dir).expanduser().resolve() if expected_cache_dir else None
    if expected_cache is not None:
        recorded_root = payload.get("cache_dir")
        if not recorded_root or Path(str(recorded_root)).expanduser().resolve() != expected_cache:
            raise ValueError(
                f"Model marker cache root mismatch in {path}: recorded={recorded_root!r}, "
                f"expected={str(expected_cache)!r}"
            )
    snapshots = []
    for row in models:
        if row.get("status") != "ok":
            raise ValueError(f"Model download not complete in {path}: {row}")
        if expected_cache is not None:
            row_cache = row.get("cache_dir")
            if not row_cache or Path(str(row_cache)).expanduser().resolve() != expected_cache:
                raise ValueError(
                    f"Model row cache root mismatch in {path}: recorded={row_cache!r}, "
                    f"expected={str(expected_cache)!r}"
                )
        snapshot = Path(str(row.get("snapshot_path") or "")).expanduser().resolve()
        if expected_cache is not None:
            try:
                snapshot.relative_to(expected_cache)
            except ValueError as exc:
                raise ValueError(
                    f"Model snapshot is outside the required project cache in {path}: "
                    f"snapshot={snapshot}, expected_cache={expected_cache}"
                ) from exc
        actual = build_snapshot_manifest(snapshot)
        recorded = row.get("snapshot_manifest")
        if recorded:
            compare_snapshot_manifest(recorded, actual)
        snapshots.append({
            "path": str(snapshot),
            "revision": actual["revision"],
            "file_count": actual["file_count"],
            "total_bytes": actual["total_bytes"],
        })
    return {"models": len(models), "snapshots": snapshots}


def validate_output(
    output: str | Path,
    *,
    kind: str = "file",
    required_columns: Iterable[str] = (),
    expected_rows: int | None = None,
    minimum_rows: int | None = 1,
    require_all_status_ok: bool = False,
    unique_key: Iterable[str] = (),
    unique_columns: Iterable[str] = (),
    non_null_columns: Iterable[str] = (),
    status_ok_non_null_columns: Iterable[str] = (),
    allowed_values: dict[str, Iterable[Any]] | None = None,
    verify_content_hash: bool = False,
    content_column: str = "content",
    content_hash_column: str = "content_sha256",
    expected_model_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    path = Path(output)
    if kind == "directory":
        if not path.is_dir():
            raise FileNotFoundError(path)
        files = sorted(str(p.relative_to(path)) for p in path.rglob("*") if p.is_file())
        if not files:
            raise ValueError(f"Directory is empty: {path}")
        return {"kind": kind, "files": files, "file_count": len(files), "tree_sha256": file_descriptor(path).get("tree_sha256")}
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    details: dict[str, Any] = {
        "kind": kind,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    if kind == "parquet":
        details.update(_parquet_info(
            path, required_columns,
            require_all_status_ok=require_all_status_ok,
            unique_key=unique_key,
            unique_columns=unique_columns,
            non_null_columns=non_null_columns,
            status_ok_non_null_columns=status_ok_non_null_columns,
            allowed_values=allowed_values,
            verify_content_hash=verify_content_hash,
            content_column=content_column,
            content_hash_column=content_hash_column,
        ))
        rows = int(details["rows"])
        if expected_rows is not None and rows != expected_rows:
            raise ValueError(f"Expected {expected_rows} rows in {path}, found {rows}")
        if minimum_rows is not None and rows < minimum_rows:
            raise ValueError(f"Expected at least {minimum_rows} rows in {path}, found {rows}")
    elif kind == "json":
        details["json"] = json.loads(path.read_text(encoding="utf-8"))
    elif kind == "model_marker":
        details.update(_validate_model_marker(path, expected_model_cache_dir))
    return details


@dataclass
class ArtifactCheck:
    valid: bool
    reason: str
    metadata: dict[str, Any] | None = None


def check_artifact(
    output: str | Path,
    fingerprint: str,
    *,
    kind: str = "file",
    required_columns: Iterable[str] = (),
    expected_rows: int | None = None,
    minimum_rows: int | None = 1,
    require_all_status_ok: bool = False,
    unique_key: Iterable[str] = (),
    unique_columns: Iterable[str] = (),
    non_null_columns: Iterable[str] = (),
    status_ok_non_null_columns: Iterable[str] = (),
    allowed_values: dict[str, Iterable[Any]] | None = None,
    verify_content_hash: bool = False,
    content_column: str = "content",
    content_hash_column: str = "content_sha256",
) -> ArtifactCheck:
    meta_path = metadata_path(output)
    if not meta_path.is_file():
        return ArtifactCheck(False, "metadata_missing")
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ArtifactCheck(False, f"metadata_invalid:{exc!r}")
    if metadata.get("status") != "complete":
        return ArtifactCheck(False, "metadata_not_complete", metadata)
    if metadata.get("fingerprint") != fingerprint:
        return ArtifactCheck(False, "fingerprint_changed", metadata)
    try:
        details = validate_output(
            output,
            kind=kind,
            required_columns=required_columns,
            expected_rows=expected_rows,
            minimum_rows=minimum_rows,
            require_all_status_ok=require_all_status_ok,
            unique_key=unique_key,
            unique_columns=unique_columns,
            non_null_columns=non_null_columns,
            status_ok_non_null_columns=status_ok_non_null_columns,
            allowed_values=allowed_values,
            verify_content_hash=verify_content_hash,
            content_column=content_column,
            content_hash_column=content_hash_column,
        )
    except Exception as exc:
        return ArtifactCheck(False, f"output_invalid:{exc!r}", metadata)
    recorded = metadata.get("output") or {}
    if kind != "directory" and recorded.get("sha256") and recorded.get("sha256") != details.get("sha256"):
        return ArtifactCheck(False, "output_hash_changed", metadata)
    return ArtifactCheck(True, "current", metadata)


def finalize_artifact(
    output: str | Path,
    *,
    stage: str,
    fingerprint: str,
    fingerprint_payload: dict[str, Any],
    kind: str = "file",
    required_columns: Iterable[str] = (),
    expected_rows: int | None = None,
    minimum_rows: int | None = 1,
    require_all_status_ok: bool = False,
    unique_key: Iterable[str] = (),
    non_null_columns: Iterable[str] = (),
    status_ok_non_null_columns: Iterable[str] = (),
    allowed_values: dict[str, Iterable[Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    details = validate_output(
        output,
        kind=kind,
        required_columns=required_columns,
        expected_rows=expected_rows,
        minimum_rows=minimum_rows,
        require_all_status_ok=require_all_status_ok,
        unique_key=unique_key,
        non_null_columns=non_null_columns,
        status_ok_non_null_columns=status_ok_non_null_columns,
        allowed_values=allowed_values,
    )
    payload = {
        "status": "complete",
        "stage": stage,
        "completed_at": utc_now(),
        "fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "output": details,
        "extra": extra or {},
    }
    path = metadata_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)
    return path
