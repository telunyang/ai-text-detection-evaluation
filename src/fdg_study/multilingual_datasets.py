from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator
import gc
import hashlib
import io
import json
import logging
import os
import random
import re
import time
import unicodedata
from urllib.parse import urljoin, urlparse

import pandas as pd
from tqdm import tqdm

LOGGER = logging.getLogger(__name__)

# These markers are deliberately conservative. They are not a full OpenCC
# conversion table; they only reject obviously wrong-script documents.
_TRADITIONAL_MARKERS = set(
    "臺灣這個為與於從將對學國時會來說還後裡體應發現間過麼實點問題經當業開關長產種樣給著讓進無頭機動總區設計論資訊據較數據網頁軟硬專業歷優勢環境標準檔案資料庫處理並變萬風門車馬魚鳥龍氣電腦醫藥廣東東西愛聽讀寫買賣歡見觀認識難簡繁線後續雲服務"
)
_SIMPLIFIED_MARKERS = set(
    "台湾这个为与于从将对学国时会来说还后里体应发现间过么实点问题经当业开关长产种样给着让进无头机动总区设计论资讯据较数据网页软硬专业历优势环境标准档案资料库处理并变万风门车马鱼鸟龙气电脑医药广东东西爱听读写买卖欢见观认识难简繁线后续云服务"
)
# Ignore characters whose glyph is identical in both writing systems.
_SHARED_SCRIPT_MARKERS = _TRADITIONAL_MARKERS & _SIMPLIFIED_MARKERS
_TRADITIONAL_MARKERS -= _SHARED_SCRIPT_MARKERS
_SIMPLIFIED_MARKERS -= _SHARED_SCRIPT_MARKERS

_TEXT_COLUMN_CANDIDATES = (
    "content",
    "text",
    "document",
    "article",
    "article_text",
    "essay",
    "essay_text",
    "body",
)
_ID_COLUMN_CANDIDATES = (
    "global_id",
    "id",
    "article_id",
    "essay_id",
    "url",
    "link",
)


@dataclass(frozen=True)
class LanguagePaths:
    language: str
    raw_cache: Path
    raw_metadata: Path
    calibration: Path
    test: Path
    split_metadata: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFC", str(value))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[\t \u3000]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def first_nonempty(record: dict[str, Any], fields: Iterable[str]) -> Any:
    for field in fields:
        value = record.get(field)
        if value is not None and str(value).strip():
            return value
    return None


def _count_range(text: str, start: int, end: int) -> int:
    return sum(start <= ord(char) <= end for char in text)


def language_compatible(text: str, language: str) -> bool:
    """Cheap safety filter; source dataset language remains the main signal."""
    if not text:
        return False
    if language in {"zh_tw", "zh_cn"}:
        cjk = _count_range(text, 0x4E00, 0x9FFF)
        return cjk >= 20
    if language == "ja":
        hiragana = _count_range(text, 0x3040, 0x309F)
        katakana = _count_range(text, 0x30A0, 0x30FF)
        return hiragana + katakana >= 5
    if language == "ko":
        hangul = _count_range(text, 0xAC00, 0xD7AF)
        return hangul >= 20
    if language == "en":
        letters = sum(char.isascii() and char.isalpha() for char in text)
        visible = sum(not char.isspace() for char in text)
        return letters >= 100 and letters / max(visible, 1) >= 0.35
    return True


def script_compatible(text: str, mode: str | None, minimum_evidence: int) -> bool:
    if not mode:
        return True
    trad = sum(text.count(char) for char in _TRADITIONAL_MARKERS)
    simp = sum(text.count(char) for char in _SIMPLIFIED_MARKERS)
    mode = mode.lower()
    if mode == "traditional":
        return trad >= minimum_evidence and trad >= simp
    if mode == "simplified":
        return simp >= minimum_evidence and simp >= trad
    raise ValueError(f"Unsupported script_filter: {mode}")


def build_paths(settings: dict[str, Any], language: str, project_root: Path) -> LanguagePaths:
    raw_dir = (project_root / str(settings.get("raw_dir", "data/raw"))).resolve()
    normalized_dir = (project_root / str(settings.get("normalized_dir", "data/normalized"))).resolve()
    raw_format = str(settings.get("raw_format", "parquet")).lower().lstrip(".")
    if raw_format != "parquet":
        raise ValueError("raw_format currently must be parquet so cached source pools remain typed and reproducible")
    train_split_name = str(settings.get("train_split_name", "calibration"))
    return LanguagePaths(
        language=language,
        raw_cache=raw_dir / f"{language}_human_pool.parquet",
        raw_metadata=raw_dir / f"{language}_download_info.json",
        calibration=normalized_dir / f"{language}_{train_split_name}.parquet",
        test=normalized_dir / f"{language}_test.parquet",
        split_metadata=normalized_dir / f"{language}_prepare_dataset_split_info.json",
    )


def is_valid_split(path: Path, language: str, split: str, expected_rows: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        data = pd.read_parquet(path, columns=["global_id", "content", "language", "split"])
    except Exception:
        return False
    if len(data) != expected_rows:
        return False
    if data["global_id"].isna().any() or data["global_id"].duplicated().any():
        return False
    if not (data["language"].astype(str) == language).all():
        return False
    if not (data["split"].astype(str) == split).all():
        return False
    return bool(data["content"].fillna("").astype(str).str.strip().ne("").all())


def outputs_ready(paths: LanguagePaths, settings: dict[str, Any]) -> bool:
    train_split_name = str(settings.get("train_split_name", "calibration"))
    return is_valid_split(paths.calibration, paths.language, train_split_name, int(settings["num_train"])) and is_valid_split(
        paths.test, paths.language, "test", int(settings["num_test"])
    )


def atomic_to_parquet(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    data.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)



def read_local_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported local dataset format: {path}")


def find_local_source(raw_dir: Path, language: str, dataset_cfg: dict[str, Any], raw_cache: Path) -> Path | None:
    explicit = dataset_cfg.get("local_path")
    if explicit:
        candidate = Path(str(explicit))
        if not candidate.is_absolute():
            candidate = raw_dir.parent.parent / candidate
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"Configured local_path does not exist: {candidate}")
    for extension in ("parquet", "csv", "xlsx", "xls", "jsonl", "json"):
        for stem in (language, f"{language}_raw", f"{language}_human"):
            candidate = raw_dir / f"{stem}.{extension}"
            if candidate.is_file() and candidate.resolve() != raw_cache.resolve():
                return candidate.resolve()
    return None


def _infer_column(frame: pd.DataFrame, configured: str | None, candidates: Iterable[str], purpose: str) -> str | None:
    if configured:
        if configured not in frame.columns:
            raise ValueError(f"Configured {purpose} column {configured!r} is missing. Columns={list(frame.columns)}")
        return configured
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def normalize_local_pool(
    frame: pd.DataFrame,
    language: str,
    dataset_cfg: dict[str, Any],
    source_path: Path,
) -> pd.DataFrame:
    text_column = _infer_column(frame, dataset_cfg.get("local_text_column"), _TEXT_COLUMN_CANDIDATES, "text")
    if text_column is None:
        raise ValueError(f"Cannot infer local text column for {source_path}. Columns={list(frame.columns)}")
    id_column = _infer_column(frame, dataset_cfg.get("local_id_column"), _ID_COLUMN_CANDIDATES, "id")
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(frame.to_dict("records")):
        text = normalize_text(record.get(text_column))
        if not text:
            continue
        source_id = str(record.get(id_column)) if id_column and record.get(id_column) is not None else str(index)
        content_hash = sha256_text(text)
        stable_key = f"local\0{source_path.resolve()}\0{source_id}\0{content_hash}"
        rows.append(
            {
                "global_id": f"{language}_{sha256_text(stable_key)[:24]}",
                "content": text,
                "language": language,
                "content_sha256": content_hash,
                "source_dataset": f"local:{source_path.name}",
                "source_config": None,
                "source_split": None,
                "source_revision": sha256_file(source_path),
                "source_record_id": source_id,
                "source_url": str(record.get("url") or record.get("link") or ""),
                "title": str(record.get("title") or ""),
                "authority": "local file",
                "license": "user-provided",
            }
        )
    return deduplicate_pool(pd.DataFrame(rows))


def deduplicate_pool(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize content and enforce content-addressed uniqueness.

    ``content_sha256`` is derived data, not trusted input.  Recomputing it here
    prevents a stale or partially-written hash column from collapsing thousands
    of otherwise distinct documents during a later prepare stage.
    """
    if frame.empty:
        return frame
    out = frame.copy()
    out["content"] = out["content"].map(normalize_text)
    out = out[out["content"].ne("")].copy()
    out["content_sha256"] = out["content"].map(sha256_text)
    out = out.drop_duplicates("content_sha256", keep="first").copy()

    if "global_id" not in out.columns:
        out["global_id"] = out["content_sha256"].map(
            lambda digest: f"raw_{sha256_text(str(digest))[:24]}"
        )
    else:
        ids = out["global_id"].fillna("").astype(str).str.strip()
        duplicate_or_blank = ids.eq("") | ids.duplicated(keep=False)
        if bool(duplicate_or_blank.any()):
            language_values = (
                out.get("language", pd.Series("raw", index=out.index))
                .fillna("raw")
                .astype(str)
            )
            out.loc[duplicate_or_blank, "global_id"] = [
                f"{language}_{sha256_text('raw' + chr(0) + digest)[:24]}"
                for language, digest in zip(
                    language_values.loc[duplicate_or_blank],
                    out.loc[duplicate_or_blank, "content_sha256"].astype(str),
                )
            ]
    out = out.drop_duplicates("global_id", keep="first")
    return out.reset_index(drop=True)


def raw_download_config_payload(
    language: str,
    dataset_cfg: dict[str, Any],
    settings: dict[str, Any],
    local_path: Path | None = None,
    *,
    expected_rows: int | None = None,
    row_contract_mode: str | None = None,
) -> dict[str, Any]:
    """Return only settings that can change the raw human-text pool.

    Split sizes, token limits, and tokenizer settings intentionally do not
    participate. Changing those values should rebuild normalized splits, not
    redownload the raw corpus.
    """
    raw_setting_keys = ("raw_max_rows", "scan_limit", "seed")
    payload: dict[str, Any] = {
        "language": language,
        "settings": {key: settings.get(key) for key in raw_setting_keys},
        "dataset": dataset_cfg,
    }
    if expected_rows is not None:
        payload["row_contract"] = {
            "mode": row_contract_mode or "explicit",
            "expected_rows": int(expected_rows),
        }
    if local_path is not None and local_path.is_file():
        payload["local_source"] = {
            "path": str(local_path.resolve()),
            "sha256": sha256_file(local_path),
        }
    return payload


def raw_download_config_sha256(
    language: str,
    dataset_cfg: dict[str, Any],
    settings: dict[str, Any],
    local_path: Path | None = None,
    *,
    expected_rows: int | None = None,
    row_contract_mode: str | None = None,
) -> str:
    payload = raw_download_config_payload(
        language,
        dataset_cfg,
        settings,
        local_path,
        expected_rows=expected_rows,
        row_contract_mode=row_contract_mode,
    )
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _normalized_raw_download_config_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize older raw fingerprints without changing their semantics."""
    normalized = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    if "row_contract" not in normalized:
        configured = (normalized.get("settings") or {}).get("raw_max_rows")
        if configured is not None:
            normalized["row_contract"] = {
                "mode": "configured_exact",
                "expected_rows": int(configured),
            }
        elif "local_source" in normalized:
            # Older releases applied the remote 10,000-row default even to an
            # ad-hoc local source.  Keep this distinct from the corrected
            # local-source-all-rows contract so the cache is rebuilt once.
            normalized["row_contract"] = {
                "mode": "historical_local_default_10000",
                "expected_rows": 10000,
            }
        else:
            normalized["row_contract"] = {
                "mode": "remote_default_10000",
                "expected_rows": 10000,
            }
    return normalized


def raw_download_configs_equivalent(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> bool:
    """Compare raw-source configurations across fingerprint schema revisions."""
    if not isinstance(previous, dict):
        return False
    return _normalized_raw_download_config_payload(previous) == (
        _normalized_raw_download_config_payload(current)
    )


def ensure_raw_pool_schema(frame: pd.DataFrame, language: str) -> tuple[pd.DataFrame, list[str]]:
    """Validate and safely migrate a language-specific raw pool.

    Older project archives produced valid raw Parquet files without a
    ``language`` column. This function upgrades those files in place rather
    than downloading the source dataset again. Missing IDs and content hashes
    are also repaired when they can be derived without ambiguity.
    """
    if frame.empty:
        raise ValueError(f"Raw pool for {language} is empty")
    if "content" not in frame.columns:
        raise ValueError(
            f"Raw pool for {language} is missing the required 'content' column. "
            f"Columns={list(frame.columns)}"
        )

    out = frame.copy()
    repairs: list[str] = []
    out["content"] = out["content"].map(normalize_text)
    out = out[out["content"].ne("")].copy()
    if out.empty:
        raise ValueError(f"Raw pool for {language} has no non-empty content")

    computed_hashes = out["content"].map(sha256_text)
    if "content_sha256" not in out.columns:
        out["content_sha256"] = computed_hashes
        repairs.append("added_content_sha256")
    else:
        stored_hashes = out["content_sha256"].fillna("").astype(str).str.strip()
        mismatched_hash = stored_hashes.ne(computed_hashes)
        if bool(mismatched_hash.any()):
            mismatch_count = int(mismatched_hash.sum())
            out.loc[mismatched_hash, "content_sha256"] = computed_hashes.loc[mismatched_hash]
            repairs.append(f"recomputed_content_sha256:{mismatch_count}")

    def derived_id(digest: str) -> str:
        return f"{language}_{sha256_text('raw' + chr(0) + digest)[:24]}"

    if "global_id" not in out.columns:
        out["global_id"] = out["content_sha256"].astype(str).map(derived_id)
        repairs.append("added_global_id")
    else:
        missing_id = out["global_id"].isna() | out["global_id"].astype(str).str.strip().eq("")
        if bool(missing_id.any()):
            out.loc[missing_id, "global_id"] = out.loc[missing_id, "content_sha256"].astype(str).map(derived_id)
            repairs.append("filled_global_id")

    if "language" not in out.columns:
        out["language"] = language
        repairs.append("added_language")
    else:
        missing_language = out["language"].isna() | out["language"].astype(str).str.strip().eq("")
        if bool(missing_language.any()):
            out.loc[missing_language, "language"] = language
            repairs.append("filled_language")
        unexpected = sorted(set(out["language"].astype(str)) - {language})
        if unexpected:
            raise ValueError(
                f"Raw pool for {language} contains other language labels: {unexpected}. "
                "Refusing to overwrite them automatically."
            )

    # Deduplicate only after hashes have been verified.  If distinct contents
    # inherited the same stale ID, derive stable content-addressed IDs instead
    # of silently dropping valid rows.
    duplicate_ids = out["global_id"].fillna("").astype(str).duplicated(keep=False)
    if bool(duplicate_ids.any()):
        duplicate_count = int(duplicate_ids.sum())
        out.loc[duplicate_ids, "global_id"] = out.loc[duplicate_ids, "content_sha256"].astype(str).map(derived_id)
        repairs.append(f"recomputed_duplicate_global_id:{duplicate_count}")

    before_dedup = len(out)
    out = deduplicate_pool(out)
    removed = before_dedup - len(out)
    if removed:
        repairs.append(f"deduplicated_rows:{removed}")
    leading = ["global_id", "content", "language", "content_sha256"]
    remaining = [column for column in out.columns if column not in leading]
    return out[leading + remaining].reset_index(drop=True), repairs


def resolve_hf_revision(dataset_id: str, requested_revision: str | None, token: str | None) -> str | None:
    if requested_revision:
        return requested_revision
    try:
        from huggingface_hub import HfApi

        return HfApi(token=token).dataset_info(dataset_id).sha
    except Exception as exc:
        LOGGER.warning("Could not resolve commit SHA for %s: %s", dataset_id, exc)
        return None


@dataclass
class HuggingFaceRecordStream:
    """Own a remote record stream and release native resources deterministically.

    The name is retained for compatibility with earlier project tests, but the
    wrapper now also owns HPLT3 HTTP/Zstandard streams.  Explicit teardown is
    required because some versions of ``datasets``/Arrow abort with exit 134
    when an abandoned streaming iterator is destroyed during interpreter
    shutdown.
    """

    dataset: Any
    iterator: Iterator[dict[str, Any]]
    revision: str | None
    metadata: dict[str, Any] | None = None
    closed: bool = False

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self.iterator

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        iterator = self.iterator
        dataset = self.dataset
        self.iterator = iter(())
        self.dataset = None

        iterator_close = getattr(iterator, "close", None)
        if callable(iterator_close):
            try:
                iterator_close()
            except Exception as exc:
                LOGGER.warning("Could not close remote stream iterator cleanly: %s", exc)

        dataset_close = getattr(dataset, "close", None)
        if callable(dataset_close):
            try:
                dataset_close()
            except Exception as exc:
                LOGGER.warning("Could not close remote stream owner cleanly: %s", exc)
        del iterator
        del dataset
        gc.collect()


def iter_huggingface_records(
    source_cfg: dict[str, Any], seed: int, token: str | None
) -> HuggingFaceRecordStream:
    from datasets import load_dataset

    dataset_id = str(source_cfg["dataset_id"])
    requested_revision = source_cfg.get("revision")
    revision = resolve_hf_revision(
        dataset_id,
        str(requested_revision) if requested_revision else None,
        token,
    )
    kwargs: dict[str, Any] = {
        "path": dataset_id,
        "split": str(source_cfg.get("split", "train")),
        "streaming": bool(source_cfg.get("streaming", True)),
        "trust_remote_code": bool(source_cfg.get("trust_remote_code", False)),
    }
    if source_cfg.get("config"):
        kwargs["name"] = str(source_cfg["config"])
    if revision:
        kwargs["revision"] = revision
    if token:
        kwargs["token"] = token
    dataset = load_dataset(**kwargs)
    if bool(source_cfg.get("shuffle", True)):
        buffer_size = int(source_cfg.get("shuffle_buffer", 10000))
        dataset = dataset.shuffle(seed=seed, buffer_size=buffer_size)
    return HuggingFaceRecordStream(
        dataset=dataset,
        iterator=iter(dataset),
        revision=revision,
        metadata={"transport": "huggingface_datasets"},
    )


def _hplt3_shard_sort_key(url: str) -> tuple[int, int, str]:
    """Sort HPLT3 shards by quality bin descending, then shard number."""
    name = Path(urlparse(url).path).name
    match = re.fullmatch(r"(\d+)_([0-9]+)\.jsonl\.zst", name)
    if match:
        return (-int(match.group(1)), int(match.group(2)), url)
    return (0, 0, url)


def parse_hplt3_map(
    map_text: str,
    *,
    map_url: str,
    max_shards: int | None = None,
) -> list[str]:
    """Parse and validate an official HPLT3 language map.

    Only HTTPS URLs hosted by ``data.hplt-project.org`` are accepted by
    default.  This prevents a modified mapping response from turning the
    downloader into an arbitrary URL fetcher.
    """
    seen: set[str] = set()
    urls: list[str] = []
    for raw_line in map_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        resolved = urljoin(map_url, line)
        parsed = urlparse(resolved)
        if parsed.scheme != "https" or parsed.hostname != "data.hplt-project.org":
            raise ValueError(f"Unsafe HPLT3 shard URL in {map_url}: {resolved}")
        if not parsed.path.endswith(".jsonl.zst"):
            raise ValueError(f"Unexpected HPLT3 shard filename in {map_url}: {resolved}")
        if resolved not in seen:
            seen.add(resolved)
            urls.append(resolved)
    urls.sort(key=_hplt3_shard_sort_key)
    if max_shards is not None:
        urls = urls[: max(1, int(max_shards))]
    if not urls:
        raise RuntimeError(f"HPLT3 map contains no usable shards: {map_url}")
    return urls


def _buffered_shuffle_records(
    iterator: Iterator[dict[str, Any]],
    *,
    seed: int,
    buffer_size: int,
) -> Iterator[dict[str, Any]]:
    """Deterministically shuffle a streaming iterator with bounded memory."""
    rng = random.Random(seed)
    buffer: list[dict[str, Any]] = []
    try:
        for _ in range(max(1, buffer_size)):
            try:
                buffer.append(next(iterator))
            except StopIteration:
                break
        while buffer:
            index = rng.randrange(len(buffer))
            item = buffer[index]
            try:
                buffer[index] = next(iterator)
            except StopIteration:
                buffer.pop(index)
            yield item
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def iter_hplt3_records(
    source_cfg: dict[str, Any],
    seed: int,
) -> HuggingFaceRecordStream:
    """Stream public HPLT3 JSONL/Zstandard shards without Hub authentication."""
    try:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
    except ImportError as exc:  # pragma: no cover - exercised by environment setup
        raise RuntimeError(
            f"HPLT3 streaming requires requests. Install it with: "
            f"{os.sys.executable} -m pip install --upgrade 'requests>=2.32'"
        ) from exc
    try:
        import zstandard as zstd
    except ImportError as exc:  # pragma: no cover - exercised by environment setup
        raise RuntimeError(
            f"HPLT3 streaming requires the Python zstandard package. Install it in "
            f"the active environment with: {os.sys.executable} -m pip install "
            f"--upgrade 'zstandard>=0.23'; then rerun the same stage. Partial "
            f"outputs are preserved."
        ) from exc

    language_code = str(source_cfg.get("language_code") or source_cfg.get("config") or "").strip()
    if not language_code:
        raise ValueError("HPLT3 source requires language_code or config")
    map_url = str(
        source_cfg.get("map_url")
        or f"https://data.hplt-project.org/three/sorted/{language_code}.map"
    )
    parsed_map = urlparse(map_url)
    if parsed_map.scheme != "https" or parsed_map.hostname != "data.hplt-project.org":
        raise ValueError(f"HPLT3 map_url must use the official HTTPS host: {map_url}")

    connect_timeout = float(source_cfg.get("connect_timeout_seconds", 30))
    read_timeout = float(
        source_cfg.get("read_timeout_seconds")
        or os.getenv("HF_HUB_DOWNLOAD_TIMEOUT")
        or 300
    )
    map_timeout = float(source_cfg.get("map_timeout_seconds", 60))
    max_shards = int(source_cfg.get("max_shards", 8))
    retry_total = max(0, int(source_cfg.get("http_retries", 3)))

    session = requests.Session()
    retry = Retry(
        total=retry_total,
        connect=retry_total,
        read=retry_total,
        status=retry_total,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "fdg-study-hplt3/1"})

    try:
        response = session.get(map_url, timeout=(connect_timeout, map_timeout))
        response.raise_for_status()
        map_text = response.text
        map_sha256 = sha256_text(map_text)
        source_urls = parse_hplt3_map(
            map_text,
            map_url=map_url,
            max_shards=max_shards,
        )
    except Exception:
        session.close()
        raise

    def rows() -> Iterator[dict[str, Any]]:
        try:
            for shard_url in source_urls:
                with session.get(
                    shard_url,
                    stream=True,
                    timeout=(connect_timeout, read_timeout),
                ) as shard_response:
                    shard_response.raise_for_status()
                    shard_response.raw.decode_content = False
                    decompressor = zstd.ZstdDecompressor()
                    with decompressor.stream_reader(
                        shard_response.raw,
                        read_across_frames=True,
                    ) as reader:
                        text_stream = io.TextIOWrapper(reader, encoding="utf-8")
                        try:
                            for line_number, line in enumerate(text_stream, start=1):
                                line = line.strip()
                                if not line:
                                    continue
                                record = json.loads(line)
                                if not isinstance(record, dict):
                                    continue
                                record["__fdg_source_shard"] = shard_url
                                record["__fdg_source_line"] = line_number
                                yield record
                        finally:
                            text_stream.close()
        finally:
            session.close()

    iterator: Iterator[dict[str, Any]] = rows()
    if bool(source_cfg.get("shuffle", True)):
        iterator = _buffered_shuffle_records(
            iterator,
            seed=seed,
            buffer_size=int(source_cfg.get("shuffle_buffer", 10000)),
        )
    release = str(source_cfg.get("release") or "3.0")
    revision = f"hplt-{release}-map-{map_sha256[:16]}"
    return HuggingFaceRecordStream(
        dataset=session,
        iterator=iterator,
        revision=revision,
        metadata={
            "transport": "hplt3_https_zstd",
            "map_url": map_url,
            "map_sha256": map_sha256,
            "selected_shards": source_urls,
            "selected_shard_count": len(source_urls),
            "release": release,
        },
    )


def huggingface_source_key(source: dict[str, Any]) -> str:
    """Return a stable key for any configured remote dataset source.

    The historical function name is retained because stage metadata and tests
    already depend on it.
    """
    source_type = str(source.get("type") or "huggingface")
    dataset_id = str(source.get("dataset_id") or "")
    config = str(source.get("config") or source.get("language_code") or "")
    split = str(source.get("split") or "train")
    map_url = str(source.get("map_url") or "")
    return f"{source_type}\0{dataset_id}\0{config}\0{split}\0{map_url}"


def source_error_retryable(exc: Exception) -> bool:
    """Classify permanent access/configuration failures conservatively."""
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    permanent_markers = (
        "gated dataset",
        "ask for access",
        "access to this dataset is restricted",
        "repository not found",
        "datasetnotfounderror",
        "unsupported source type",
        "unsafe hplt3 shard url",
        "hplt3 map_url must use",
    )
    if any(marker in message for marker in permanent_markers):
        return False
    if name == "datasetnotfounderror" and any(
        marker in message for marker in ("gated", "private", "not found")
    ):
        return False
    return True


def _first_numeric(value: Any) -> float | None:
    values = value if isinstance(value, (list, tuple)) else [value]
    for item in values:
        try:
            return float(item)
        except (TypeError, ValueError):
            continue
    return None


def normalize_hf_record(
    record: dict[str, Any],
    language: str,
    source_cfg: dict[str, Any],
    source_revision: str | None,
    source_rank: int,
    row_index: int,
) -> dict[str, Any] | None:
    text = normalize_text(
        first_nonempty(record, source_cfg.get("text_fields") or _TEXT_COLUMN_CANDIDATES)
    )
    min_chars = int(source_cfg.get("min_chars", 1))
    max_chars = int(source_cfg.get("max_chars", 10**9))
    if not (min_chars <= len(text) <= max_chars):
        return None
    if bool(source_cfg.get("language_filter", True)) and not language_compatible(text, language):
        return None
    if not script_compatible(
        text,
        source_cfg.get("script_filter"),
        int(source_cfg.get("minimum_script_evidence", 0)),
    ):
        return None

    source_id_value = first_nonempty(record, source_cfg.get("id_fields") or [])
    source_id = str(source_id_value) if source_id_value is not None else str(row_index)
    content_hash = sha256_text(text)
    dataset_id = str(source_cfg.get("dataset_id") or "HPLT/HPLT3.0")
    dataset_config = str(source_cfg.get("config") or source_cfg.get("language_code") or "")
    split = str(source_cfg.get("split", "train"))
    stable_key = (
        f"{dataset_id}\0{dataset_config}\0{split}\0{source_revision or ''}"
        f"\0{source_id}\0{content_hash}"
    )
    scores = record.get("doc_scores")
    return {
        "global_id": f"{language}_{sha256_text(stable_key)[:24]}",
        "content": text,
        "language": language,
        "content_sha256": content_hash,
        "source_dataset": dataset_id,
        "source_config": dataset_config or None,
        "source_split": split,
        "source_revision": source_revision,
        "source_record_id": source_id,
        "source_url": str(first_nonempty(record, source_cfg.get("url_fields") or []) or ""),
        "source_shard": str(record.get("__fdg_source_shard") or record.get("f") or ""),
        "source_line": record.get("__fdg_source_line"),
        "source_crawl_id": str(record.get("crawl_id") or record.get("dump") or ""),
        "source_timestamp": str(record.get("ts") or record.get("date") or ""),
        "source_quality_score": _first_numeric(scores),
        "source_doc_scores_json": json.dumps(scores, ensure_ascii=False) if scores is not None else "",
        "title": str(first_nonempty(record, source_cfg.get("title_fields") or []) or ""),
        "authority": str(source_cfg.get("authority") or ""),
        "license": str(source_cfg.get("license") or ""),
        "source_rank": source_rank,
    }


def download_pool(
    language: str,
    dataset_cfg: dict[str, Any],
    settings: dict[str, Any],
    initial_pool: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    target_rows = int(settings.get("raw_max_rows", 10000))
    default_scan_limit = int(settings.get("scan_limit", 100000))
    seed = int(settings.get("seed", 42))
    token = os.getenv("HF_TOKEN") or None
    starting_pool = deduplicate_pool(initial_pool) if initial_pool is not None else pd.DataFrame()
    if len(starting_pool) > target_rows:
        starting_pool = (
            starting_pool.sort_values("global_id", kind="mergesort")
            .head(target_rows)
            .reset_index(drop=True)
        )
    accepted: list[dict[str, Any]] = starting_pool.to_dict("records")
    seen_hashes: set[str] = set(
        starting_pool.get("content_sha256", pd.Series(dtype=str)).astype(str)
    )
    source_reports: list[dict[str, Any]] = []
    initial_rows = len(accepted)

    if initial_rows >= target_rows:
        return starting_pool.reset_index(drop=True), source_reports

    for source_rank, source_cfg in enumerate(dataset_cfg.get("sources") or []):
        if not bool(source_cfg.get("enabled", True)):
            LOGGER.info(
                "[SOURCE_SKIP] %s disabled source %s",
                language,
                source_cfg.get("dataset_id"),
            )
            continue
        source_type = str(source_cfg.get("type", "huggingface"))
        dataset_id = str(source_cfg.get("dataset_id") or source_cfg.get("map_url") or source_type)
        source_scan_limit = max(1, int(source_cfg.get("scan_limit", default_scan_limit)))
        report: dict[str, Any] = {
            "source_type": source_type,
            "dataset_id": dataset_id,
            "config": source_cfg.get("config") or source_cfg.get("language_code"),
            "split": source_cfg.get("split", "train"),
            "source_key": huggingface_source_key(source_cfg),
            "started_at": utc_now(),
            "initial_pool_rows": initial_rows,
            "target_rows": target_rows,
            "scan_limit": source_scan_limit,
            "scanned": 0,
            "accepted": 0,
            "status": "running",
            "termination": "unknown",
            "exhausted": False,
            "retryable": True,
        }
        stream: HuggingFaceRecordStream | None = None
        progress: tqdm[Any] | None = None
        try:
            if source_type == "huggingface":
                stream = iter_huggingface_records(source_cfg, seed + source_rank, token)
            elif source_type == "hplt3":
                stream = iter_hplt3_records(source_cfg, seed + source_rank)
            else:
                raise ValueError(f"Unsupported source type: {source_type}")
            revision = stream.revision
            report["revision"] = revision
            if stream.metadata:
                report.update(stream.metadata)
            progress = tqdm(
                iter(stream),
                total=source_scan_limit,
                desc=f"download:{language}:{dataset_id}",
                leave=False,
            )
            termination = "source_exhausted"
            for row_index, record in enumerate(progress):
                if row_index >= source_scan_limit:
                    termination = "scan_limit"
                    break
                if len(accepted) >= target_rows:
                    termination = "target_reached"
                    break
                report["scanned"] += 1
                normalized = normalize_hf_record(
                    record,
                    language,
                    source_cfg,
                    revision,
                    source_rank,
                    row_index,
                )
                if normalized is None:
                    continue
                content_hash = str(normalized["content_sha256"])
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)
                accepted.append(normalized)
                report["accepted"] += 1
                progress.set_postfix(accepted=len(accepted))
            report["status"] = "ok"
            report["termination"] = termination
            report["exhausted"] = termination == "source_exhausted"
        except Exception as exc:
            report["status"] = "error"
            report["error"] = repr(exc)
            report["termination"] = "error"
            report["retryable"] = source_error_retryable(exc)
            LOGGER.exception("Source failed for %s: %s", language, dataset_id)
        finally:
            if progress is not None:
                progress.close()
                progress = None
            if stream is not None:
                stream.close()
                stream = None
            gc.collect()
            report["finished_at"] = utc_now()
            report["pool_rows_after_source"] = len(accepted)
            source_reports.append(report)
        if len(accepted) >= target_rows:
            break

    pool = deduplicate_pool(pd.DataFrame(accepted))
    if pool.empty:
        failures = "; ".join(
            f"{item['dataset_id']}: {item.get('error', item['status'])}"
            for item in source_reports
        )
        raise RuntimeError(f"No usable records downloaded for {language}. {failures}")
    return pool, source_reports


def resolve_raw_row_contract(
    settings: dict[str, Any],
    *,
    local_pool: pd.DataFrame | None = None,
) -> tuple[int, str]:
    """Resolve the exact raw-row contract and record how it was chosen.

    Production configurations explicitly set ``raw_max_rows`` and remain
    strict.  For ad-hoc local files and unit tests that omit the setting, all
    unique non-empty local rows form the exact contract.  Remote sources keep
    the historical 10,000-row default when no explicit value is supplied.
    """
    configured = settings.get("raw_max_rows")
    if configured is not None:
        expected = int(configured)
        mode = "configured_exact"
    elif local_pool is not None:
        expected = len(local_pool)
        mode = "local_source_all_unique_rows"
    else:
        expected = 10000
        mode = "remote_default_10000"
    if expected <= 0:
        raise ValueError(f"raw row contract must be positive, found {expected}")
    return expected, mode


def raw_pool_row_status(pool: pd.DataFrame, expected_rows: int) -> tuple[str, int, int]:
    """Classify a raw cache against an already-resolved exact row contract."""
    expected = int(expected_rows)
    actual = len(pool)
    if actual == expected:
        return "complete", actual, expected
    if actual < expected:
        return "incomplete", actual, expected
    return "overfull", actual, expected


def trim_raw_pool_to_contract(pool: pd.DataFrame, expected_rows: int) -> tuple[pd.DataFrame, str | None]:
    """Deterministically trim an overfull pool while preserving reproducibility."""
    actual = len(pool)
    if actual <= expected_rows:
        return pool, None
    trimmed = (
        pool.sort_values("global_id", kind="mergesort")
        .head(expected_rows)
        .reset_index(drop=True)
    )
    return trimmed, f"trimmed_rows:{actual}->{expected_rows}"


def count_tokens(tokenizer: Any, texts: list[str], batch_size: int, add_special_tokens: bool) -> list[int]:
    lengths: list[int] = []
    for start in tqdm(range(0, len(texts), batch_size), desc="token-count", leave=False):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            batch,
            add_special_tokens=add_special_tokens,
            truncation=False,
            padding=False,
            return_length=True,
            return_attention_mask=False,
        )
        if "length" in encoded:
            batch_lengths = encoded["length"]
        else:
            batch_lengths = [len(ids) for ids in encoded["input_ids"]]
        lengths.extend(int(value) for value in batch_lengths)
    return lengths


def _batch_decode_token_windows(tokenizer: Any, token_windows: list[list[int]]) -> list[str]:
    if hasattr(tokenizer, "batch_decode"):
        values = tokenizer.batch_decode(
            token_windows,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    elif hasattr(tokenizer, "decode"):
        values = [
            tokenizer.decode(
                ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for ids in token_windows
        ]
    else:
        raise TypeError("Tokenizer does not provide decode or batch_decode")
    return [normalize_text(value) for value in values]


def filter_by_tokens(pool: pd.DataFrame, tokenizer: Any, settings: dict[str, Any]) -> pd.DataFrame:
    """Create a deterministic token-window-eligible candidate pool.

    Short documents are rejected.  Overlong documents are either rejected or
    deterministically truncated according to ``overlong_document_policy``.
    Truncation is explicit in the output schema and preserves the original raw
    document identifiers and hashes for provenance.
    """
    data = deduplicate_pool(pool)
    batch_size = int(settings.get("token_batch_size", 64))
    add_special_tokens = bool(settings.get("add_special_tokens", True))
    min_tokens = int(settings.get("min_tokens", 150))
    max_tokens = int(settings.get("max_tokens", 850))
    overlong_policy = str(settings.get("overlong_document_policy", "truncate")).strip().lower()
    if overlong_policy not in {"truncate", "drop"}:
        raise ValueError(
            f"Unsupported overlong_document_policy={overlong_policy!r}; expected 'truncate' or 'drop'"
        )

    accepted: list[dict[str, Any]] = []
    summary = {
        "raw_unique_rows": len(data),
        "below_min_tokens": 0,
        "within_token_window": 0,
        "over_max_tokens": 0,
        "truncated_to_window": 0,
        "truncation_decode_failures": 0,
        "eligible_rows": 0,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "overlong_document_policy": overlong_policy,
    }

    for start in tqdm(range(0, len(data), batch_size), desc="token-window", leave=False):
        batch_frame = data.iloc[start : start + batch_size]
        texts = batch_frame["content"].astype(str).tolist()
        encoded = tokenizer(
            texts,
            add_special_tokens=add_special_tokens,
            truncation=False,
            padding=False,
            return_length=True,
            return_attention_mask=False,
        )
        input_ids = encoded.get("input_ids")
        if input_ids is None:
            raise ValueError("Tokenizer output does not contain input_ids")
        lengths = encoded.get("length")
        if lengths is None:
            lengths = [len(ids) for ids in input_ids]

        overlong_positions: list[int] = []
        overlong_windows: list[list[int]] = []
        rows = batch_frame.to_dict("records")
        for position, (row, ids, raw_length) in enumerate(zip(rows, input_ids, lengths)):
            original_length = int(raw_length)
            if original_length < min_tokens:
                summary["below_min_tokens"] += 1
                continue
            if original_length <= max_tokens:
                prepared = dict(row)
                prepared["source_global_id"] = str(row.get("global_id") or "")
                prepared["source_content_sha256"] = str(row.get("content_sha256") or "")
                prepared["original_token_count"] = original_length
                prepared["token_count"] = original_length
                prepared["was_truncated"] = False
                accepted.append(prepared)
                summary["within_token_window"] += 1
                continue

            summary["over_max_tokens"] += 1
            if overlong_policy == "truncate":
                overlong_positions.append(position)
                overlong_windows.append(list(ids[:max_tokens]))

        if overlong_windows:
            try:
                decoded_windows = _batch_decode_token_windows(tokenizer, overlong_windows)
            except Exception as exc:
                summary["truncation_decode_failures"] += len(overlong_windows)
                LOGGER.warning(
                    "Could not decode %d overlong token windows; dropping them: %s",
                    len(overlong_windows),
                    exc,
                )
                decoded_windows = []

            if decoded_windows:
                verification = tokenizer(
                    decoded_windows,
                    add_special_tokens=add_special_tokens,
                    truncation=False,
                    padding=False,
                    return_length=True,
                    return_attention_mask=False,
                )
                verified_lengths = verification.get("length")
                if verified_lengths is None:
                    verified_lengths = [len(ids) for ids in verification["input_ids"]]
                for position, prepared_text, verified_length in zip(
                    overlong_positions, decoded_windows, verified_lengths
                ):
                    final_length = int(verified_length)
                    if not prepared_text or not (min_tokens <= final_length <= max_tokens):
                        summary["truncation_decode_failures"] += 1
                        continue
                    row = rows[position]
                    source_global_id = str(row.get("global_id") or "")
                    source_content_hash = str(row.get("content_sha256") or sha256_text(str(row.get("content") or "")))
                    prepared_hash = sha256_text(prepared_text)
                    prepared = dict(row)
                    prepared["source_global_id"] = source_global_id
                    prepared["source_content_sha256"] = source_content_hash
                    prepared["content"] = prepared_text
                    prepared["content_sha256"] = prepared_hash
                    prepared["global_id"] = f"{row.get('language', 'doc')}_{sha256_text(source_global_id + chr(0) + 'token-window' + chr(0) + str(max_tokens) + chr(0) + prepared_hash)[:24]}"
                    prepared["original_token_count"] = int(lengths[position])
                    prepared["token_count"] = final_length
                    prepared["was_truncated"] = True
                    accepted.append(prepared)
                    summary["truncated_to_window"] += 1

    result = deduplicate_pool(pd.DataFrame(accepted)) if accepted else pd.DataFrame(columns=list(data.columns))
    summary["eligible_rows"] = len(result)
    result.attrs["token_filter_summary"] = summary
    LOGGER.info(
        "[TOKEN_WINDOW] raw_unique=%d eligible=%d in_range=%d truncated=%d below_min=%d over_max=%d policy=%s",
        summary["raw_unique_rows"],
        summary["eligible_rows"],
        summary["within_token_window"],
        summary["truncated_to_window"],
        summary["below_min_tokens"],
        summary["over_max_tokens"],
        overlong_policy,
    )
    return result.reset_index(drop=True)


def build_splits(
    eligible: pd.DataFrame,
    language: str,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    num_train = int(settings.get("num_train", 260))
    num_test = int(settings.get("num_test", 100))
    seed = int(settings.get("seed", 42))
    train_seed = int(settings.get("train_seed", seed))
    test_seed = int(settings.get("test_seed", seed + 1))
    required = num_train + num_test
    if len(eligible) < required:
        raise ValueError(
            f"{language}: only {len(eligible)} documents remain after token filtering; "
            f"need {required}. Increase settings.raw_max_rows/scan_limit or adjust token limits."
        )

    # Sorting by a stable ID makes selection independent of streaming order.
    data = eligible.sort_values("global_id", kind="mergesort").reset_index(drop=True)
    assignment_policy = str(settings.get("split_assignment_policy", "stable_hash_partition"))
    if assignment_policy == "stable_hash_partition":
        fraction = float(settings.get("calibration_partition_fraction", 0.5))
        if not 0.0 < fraction < 1.0:
            raise ValueError("calibration_partition_fraction must be between 0 and 1")

        def stable_unit(value: str, namespace: str, seed_value: int) -> float:
            payload = f"{namespace}:{seed_value}:{value}".encode("utf-8")
            integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
            return integer / float(2**64)

        def stable_rank(value: str, namespace: str, seed_value: int) -> str:
            payload = f"{namespace}:{seed_value}:{value}".encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

        partition = data["global_id"].astype(str).map(
            lambda value: stable_unit(value, "partition", seed)
        )
        train_pool = data.loc[partition < fraction].copy()
        test_pool = data.loc[partition >= fraction].copy()
        if len(train_pool) < num_train or len(test_pool) < num_test:
            raise ValueError(
                f"{language}: stable split pools are too small "
                f"(calibration={len(train_pool)}, test={len(test_pool)}; "
                f"need {num_train}/{num_test}). Increase raw_max_rows or adjust "
                "calibration_partition_fraction."
            )
        train_pool["split_selection_rank"] = train_pool["global_id"].astype(str).map(
            lambda value: stable_rank(value, "calibration", train_seed)
        )
        test_pool["split_selection_rank"] = test_pool["global_id"].astype(str).map(
            lambda value: stable_rank(value, "test", test_seed)
        )
        train = train_pool.sort_values(["split_selection_rank", "global_id"], kind="mergesort").head(num_train)
        test = test_pool.sort_values(["split_selection_rank", "global_id"], kind="mergesort").head(num_test)
    else:
        raise ValueError(
            f"Unsupported split_assignment_policy={assignment_policy!r}; "
            "expected stable_hash_partition"
        )

    overlap = set(train["global_id"]) & set(test["global_id"])
    if overlap:
        raise AssertionError(f"train/test overlap detected: {list(overlap)[:5]}")

    train_split_name = str(settings.get("train_split_name", "calibration"))
    train = train.sort_values(["split_selection_rank", "global_id"], kind="mergesort").reset_index(drop=True)
    test = test.sort_values(["split_selection_rank", "global_id"], kind="mergesort").reset_index(drop=True)
    train["pair_id"] = range(len(train))
    test["pair_id"] = range(len(test))
    train["language"] = language
    test["language"] = language
    train["split"] = train_split_name
    test["split"] = "test"

    metadata = {
        "language": language,
        "seed": seed,
        "train_seed": train_seed,
        "test_seed": test_seed,
        "num_eligible": len(eligible),
        "num_train": len(train),
        "num_test": len(test),
        "train_split_name": train_split_name,
        "split_assignment_policy": assignment_policy,
        "calibration_partition_fraction": float(settings.get("calibration_partition_fraction", 0.5)),
        "split_selection_rank_column": "split_selection_rank",
        "split_selection_rank_version": 1,
        "train_global_ids": train["global_id"].tolist(),
        "test_global_ids": test["global_id"].tolist(),
        "train_content_sha256": train["content_sha256"].tolist(),
        "test_content_sha256": test["content_sha256"].tolist(),
    }
    return train, test, metadata


def load_tokenizer(settings: dict[str, Any]) -> Any:
    from transformers import AutoTokenizer

    model_name = str(settings.get("tokenizer_model", "google/gemma-4-31B-it"))
    kwargs: dict[str, Any] = {
        "trust_remote_code": bool(settings.get("tokenizer_trust_remote_code", False)),
    }
    token = os.getenv("HF_TOKEN")
    if token:
        kwargs["token"] = token
    LOGGER.info("Loading tokenizer only: %s", model_name)
    return AutoTokenizer.from_pretrained(model_name, **kwargs)


def cache_language(
    language: str,
    dataset_cfg: dict[str, Any],
    settings: dict[str, Any],
    project_root: Path,
    config_path: Path,
    force_download: bool = False,
    streaming_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create, reuse, supplement, or safely migrate the raw human-text pool.

    Explicit ``settings.raw_max_rows`` values are exact production contracts.
    When an ad-hoc local source omits that setting, every unique non-empty row
    in the local file becomes the exact contract.  Remote sources without an
    explicit value retain the historical 10,000-row default.
    """
    paths = build_paths(settings, language, project_root)
    paths.raw_cache.parent.mkdir(parents=True, exist_ok=True)
    source_reports: list[dict[str, Any]] = []
    source_mode: str
    schema_repairs: list[str] = []
    partial_cache_rows = 0
    supplemented_rows = 0
    download_rounds_attempted = 0
    streaming_policy = dict(streaming_policy or {})
    max_rounds = max(1, int(streaming_policy.get("max_rounds", 1)))
    retry_backoff_seconds = max(0.0, float(streaming_policy.get("retry_backoff_seconds", 0)))
    seed_stride = max(1, int(streaming_policy.get("seed_stride", 1000003)))
    stop_after_no_progress_rounds = max(
        1, int(streaming_policy.get("stop_after_no_progress_rounds", 1))
    )

    discovered_local_path = find_local_source(
        paths.raw_cache.parent, language, dataset_cfg, paths.raw_cache
    )
    local_path = discovered_local_path if not force_download else None
    local_pool: pd.DataFrame | None = None
    local_schema_repairs: list[str] = []
    if local_path is not None and settings.get("raw_max_rows") is None:
        local_pool = normalize_local_pool(
            read_local_table(local_path), language, dataset_cfg, local_path
        )
        local_pool, local_schema_repairs = ensure_raw_pool_schema(local_pool, language)

    expected_rows, row_contract_mode = resolve_raw_row_contract(
        settings, local_pool=local_pool
    )
    raw_config_payload = raw_download_config_payload(
        language,
        dataset_cfg,
        settings,
        local_path,
        expected_rows=expected_rows,
        row_contract_mode=row_contract_mode,
    )
    raw_config_hash = raw_download_config_sha256(
        language,
        dataset_cfg,
        settings,
        local_path,
        expected_rows=expected_rows,
        row_contract_mode=row_contract_mode,
    )

    previous: dict[str, Any] = {}
    if paths.raw_metadata.is_file():
        try:
            previous = json.loads(paths.raw_metadata.read_text(encoding="utf-8"))
        except Exception as exc:
            LOGGER.warning("Ignoring invalid raw metadata for %s: %s", language, exc)
    previous_hash = previous.get("raw_download_config_sha256")
    raw_config_fingerprint_migrated = False
    raw_config_changed = bool(previous_hash and str(previous_hash) != raw_config_hash)
    if raw_config_changed and raw_download_configs_equivalent(
        previous.get("raw_download_config"), raw_config_payload
    ):
        raw_config_changed = False
        raw_config_fingerprint_migrated = True
        LOGGER.info(
            "[MIGRATE] %s raw-source fingerprint schema updated without invalidating cache",
            language,
        )

    previous_collection = (
        previous.get("collection_raw_download_config")
        or previous.get("raw_download_config")
        or {}
    )
    previous_dataset_cfg = (
        previous_collection.get("dataset")
        if isinstance(previous_collection, dict)
        else {}
    ) or {}
    current_compatibility_id = str(dataset_cfg.get("cache_compatibility_id") or "")
    previous_compatibility_id = str(
        previous_dataset_cfg.get("cache_compatibility_id") or ""
    )
    source_compatibility_changed = bool(
        current_compatibility_id
        and current_compatibility_id != previous_compatibility_id
    )
    if source_compatibility_changed and paths.raw_cache.is_file():
        LOGGER.warning(
            "[SOURCE_FAMILY_REBUILD] %s cache compatibility changed %r -> %r; "
            "existing raw rows will not be mixed with the new corpus family",
            language,
            previous_compatibility_id or None,
            current_compatibility_id,
        )

    # Remote-source configuration may gain a new fallback without invalidating
    # already collected rows.  Revalidate and preserve such cache contents,
    # then supplement only if the exact row contract is still incomplete.
    # Local-file changes remain strict because the local file itself is the
    # authoritative source for that mode.
    reusable_cache = (
        paths.raw_cache.is_file()
        and paths.raw_cache.stat().st_size > 0
        and not force_download
        and not source_compatibility_changed
        and (not raw_config_changed or local_path is None)
    )

    if reusable_cache:
        LOGGER.info("[CACHE] %s: %s", language, paths.raw_cache)
        try:
            pool, schema_repairs = ensure_raw_pool_schema(
                pd.read_parquet(paths.raw_cache), language
            )
        except Exception as exc:
            LOGGER.warning(
                "Existing raw cache for %s is not repairable; rebuilding it: %s",
                language,
                exc,
            )
            reusable_cache = False
        else:
            pool, trim_repair = trim_raw_pool_to_contract(pool, expected_rows)
            if trim_repair:
                schema_repairs.append(trim_repair)
            row_status, actual_rows, _ = raw_pool_row_status(pool, expected_rows)

            if row_status == "complete":
                source_mode = "raw_cache"
                source_reports = list(previous.get("sources") or [])
                if schema_repairs:
                    LOGGER.info(
                        "[MIGRATE] %s raw schema repairs: %s",
                        language,
                        ", ".join(schema_repairs),
                    )
                    atomic_to_parquet(pool, paths.raw_cache)
            else:
                partial_cache_rows = actual_rows
                if local_path is not None:
                    LOGGER.warning(
                        "[INCOMPLETE_LOCAL_CACHE] %s has %d/%d rows; rebuilding from %s",
                        language,
                        actual_rows,
                        expected_rows,
                        local_path,
                    )
                else:
                    LOGGER.warning(
                        "[PARTIAL_CACHE] %s has %d/%d rows; preserving it and "
                        "downloading only missing records",
                        language,
                        actual_rows,
                        expected_rows,
                    )
                reusable_cache = False

    if not reusable_cache:
        if raw_config_changed:
            LOGGER.info("[INVALIDATE] %s raw-source configuration changed", language)
        if local_path is not None:
            LOGGER.info("[LOCAL] %s: %s", language, local_path)
            if local_pool is None:
                local_pool = normalize_local_pool(
                    read_local_table(local_path), language, dataset_cfg, local_path
                )
                local_pool, local_schema_repairs = ensure_raw_pool_schema(
                    local_pool, language
                )
            pool = local_pool
            schema_repairs = list(
                dict.fromkeys([*schema_repairs, *local_schema_repairs])
            )
            pool, trim_repair = trim_raw_pool_to_contract(pool, expected_rows)
            if trim_repair:
                schema_repairs.append(trim_repair)
            source_mode = "local_file"
            source_reports = [{
                "status": "ok",
                "local_path": str(local_path),
                "sha256": sha256_file(local_path),
            }]
        else:
            initial_pool = pool if partial_cache_rows > 0 else None
            if partial_cache_rows:
                LOGGER.info(
                    "[SUPPLEMENT] %s: need %d additional rows",
                    language,
                    expected_rows - partial_cache_rows,
                )
            else:
                LOGGER.info("[DOWNLOAD] %s", language)

            current_pool = initial_pool
            all_source_reports: list[dict[str, Any]] = []
            no_progress_rounds = 0
            round_errors: list[str] = []
            base_seed = int(settings.get("seed", 42))
            excluded_source_keys: set[str] = set()

            for round_index in range(max_rounds):
                download_rounds_attempted = round_index + 1
                round_seed = base_seed + round_index * seed_stride
                before_rows = 0 if current_pool is None else len(current_pool)
                configured_sources = list(dataset_cfg.get("sources") or [])
                round_sources = [
                    source
                    for source in configured_sources
                    if bool(source.get("enabled", True))
                    and huggingface_source_key(source) not in excluded_source_keys
                ]
                if not round_sources:
                    LOGGER.warning(
                        "[STREAM_STOP] %s has no remaining retryable/non-exhausted sources",
                        language,
                    )
                    break
                round_dataset_cfg = dict(dataset_cfg)
                round_dataset_cfg["sources"] = round_sources
                LOGGER.info(
                    "[STREAM_ROUND] %s round=%d/%d seed=%d rows=%d/%d sources=%d",
                    language,
                    round_index + 1,
                    max_rounds,
                    round_seed,
                    before_rows,
                    expected_rows,
                    len(round_sources),
                )
                download_settings = dict(settings)
                download_settings["raw_max_rows"] = expected_rows
                download_settings["seed"] = round_seed
                try:
                    candidate_pool, round_reports = download_pool(
                        language,
                        round_dataset_cfg,
                        download_settings,
                        initial_pool=current_pool,
                    )
                except Exception as exc:
                    message = repr(exc)
                    round_errors.append(message)
                    round_reports = [{
                        "status": "error",
                        "error": message,
                        "round": round_index + 1,
                        "round_seed": round_seed,
                    }]
                    candidate_pool = current_pool
                    LOGGER.exception(
                        "Streaming round %d failed for %s", round_index + 1, language
                    )

                for report in round_reports:
                    report.setdefault("round", round_index + 1)
                    report.setdefault("round_seed", round_seed)
                    source_key = str(report.get("source_key") or huggingface_source_key(report))
                    if source_key.strip("\0") and (
                        bool(report.get("exhausted"))
                        or report.get("retryable") is False
                    ):
                        excluded_source_keys.add(source_key)
                        reason = (
                            "source_exhausted"
                            if bool(report.get("exhausted"))
                            else "permanent_error"
                        )
                        LOGGER.info(
                            "[SOURCE_RETIRE] %s source=%s reason=%s",
                            language,
                            report.get("dataset_id", source_key),
                            reason,
                        )
                all_source_reports.extend(round_reports)

                if candidate_pool is not None and not candidate_pool.empty:
                    candidate_pool, downloaded_repairs = ensure_raw_pool_schema(
                        candidate_pool, language
                    )
                    schema_repairs = list(
                        dict.fromkeys([*schema_repairs, *downloaded_repairs])
                    )
                    candidate_pool, trim_repair = trim_raw_pool_to_contract(
                        candidate_pool, expected_rows
                    )
                    if trim_repair:
                        schema_repairs.append(trim_repair)
                    current_pool = candidate_pool
                    # Persist after every round so interruption never loses
                    # progress already accepted in this invocation.
                    atomic_to_parquet(current_pool, paths.raw_cache)

                after_rows = 0 if current_pool is None else len(current_pool)
                LOGGER.info(
                    "[STREAM_ROUND_RESULT] %s round=%d added=%d rows=%d/%d",
                    language,
                    round_index + 1,
                    max(0, after_rows - before_rows),
                    after_rows,
                    expected_rows,
                )
                if after_rows >= expected_rows:
                    break

                if after_rows <= before_rows:
                    no_progress_rounds += 1
                else:
                    no_progress_rounds = 0
                if no_progress_rounds >= stop_after_no_progress_rounds:
                    LOGGER.warning(
                        "[STREAM_STOP] %s made no progress for %d consecutive rounds",
                        language,
                        no_progress_rounds,
                    )
                    break
                if round_index + 1 < max_rounds and retry_backoff_seconds > 0:
                    LOGGER.info(
                        "[STREAM_RETRY] %s sleeping %.1f seconds before next round",
                        language,
                        retry_backoff_seconds,
                    )
                    time.sleep(retry_backoff_seconds)

            if current_pool is None or current_pool.empty:
                details = "; ".join(round_errors) or "all configured sources yielded no usable rows"
                raise RuntimeError(
                    f"No usable records downloaded for {language} after "
                    f"{download_rounds_attempted} streaming round(s): {details}"
                )
            pool = current_pool
            source_reports = all_source_reports
            source_mode = "remote_stream"
            supplemented_rows = max(0, len(pool) - partial_cache_rows)
        atomic_to_parquet(pool, paths.raw_cache)

    row_status, actual_rows, expected_rows = raw_pool_row_status(pool, expected_rows)
    complete = row_status == "complete"

    status = "skipped_existing_raw_cache"
    if not complete:
        status = "incomplete"
    elif partial_cache_rows and source_mode == "remote_stream":
        status = "supplemented_incomplete_raw_cache"
    elif source_mode == "raw_cache" and raw_config_changed:
        status = "revalidated_existing_raw_cache_after_source_update"
    elif source_mode == "raw_cache" and schema_repairs:
        status = "migrated_existing_raw_cache"
    elif source_mode != "raw_cache":
        status = "cached"

    current_streaming_policy = {
        "max_rounds": max_rounds,
        "retry_backoff_seconds": retry_backoff_seconds,
        "seed_stride": seed_stride,
        "stop_after_no_progress_rounds": stop_after_no_progress_rounds,
    }
    if source_mode == "raw_cache":
        metadata_download_rounds = int(previous.get("download_rounds_attempted", 0) or 0)
        metadata_streaming_policy = dict(
            previous.get("streaming_policy") or current_streaming_policy
        )
        collection_config = dict(
            previous.get("collection_raw_download_config")
            or previous.get("raw_download_config")
            or raw_config_payload
        )
    else:
        metadata_download_rounds = download_rounds_attempted
        metadata_streaming_policy = current_streaming_policy
        collection_config = raw_config_payload

    verified_content_hashes = pool["content"].astype(str).map(sha256_text)
    recorded_content_hashes = pool["content_sha256"].astype(str)
    raw_integrity = {
        "rows": len(pool),
        "unique_global_ids": int(pool["global_id"].astype(str).nunique()),
        "unique_content_sha256": int(recorded_content_hashes.nunique()),
        "content_sha256_mismatches": int(recorded_content_hashes.ne(verified_content_hashes).sum()),
        "nonempty_content_rows": int(pool["content"].fillna("").astype(str).str.strip().ne("").sum()),
    }
    if (
        raw_integrity["unique_global_ids"] != len(pool)
        or raw_integrity["unique_content_sha256"] != len(pool)
        or raw_integrity["content_sha256_mismatches"] != 0
        or raw_integrity["nonempty_content_rows"] != len(pool)
    ):
        raise RuntimeError(
            f"Raw integrity validation failed for {language}: {raw_integrity}. "
            "The incomplete/invalid cache was not marked complete."
        )

    raw_metadata = {
        "created_at": utc_now(),
        "language": language,
        "source_mode": source_mode,
        "status": status,
        "complete": complete,
        "rows": actual_rows,
        "expected_rows": expected_rows,
        "row_contract_mode": row_contract_mode,
        "missing_rows": max(0, expected_rows - actual_rows),
        "partial_cache_rows": partial_cache_rows,
        "supplemented_rows": supplemented_rows,
        "download_rounds_attempted": metadata_download_rounds,
        "streaming_policy": metadata_streaming_policy,
        "columns": list(pool.columns),
        "raw_schema_version": 2,
        "schema_repairs": schema_repairs,
        "raw_integrity": raw_integrity,
        "raw_cache": str(paths.raw_cache),
        "raw_cache_sha256": sha256_file(paths.raw_cache),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "raw_download_config": raw_config_payload,
        "raw_download_config_sha256": raw_config_hash,
        "collection_raw_download_config": collection_config,
        "previous_raw_download_config_sha256": previous_hash,
        "raw_config_changed": raw_config_changed,
        "raw_config_fingerprint_migrated": raw_config_fingerprint_migrated,
        "source_compatibility_changed": source_compatibility_changed,
        "current_cache_compatibility_id": current_compatibility_id or None,
        "previous_cache_compatibility_id": previous_compatibility_id or None,
        "sources": source_reports,
        "download_profile": os.getenv("FDG_ACTIVE_DOWNLOAD_PROFILE"),
        "download_config": os.getenv("FDG_DOWNLOAD_CONFIG"),
        "download_environment": {
            key: os.getenv(key)
            for key in (
                "HF_HUB_DISABLE_XET",
                "HF_XET_HIGH_PERFORMANCE",
                "HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY",
                "HF_HUB_DOWNLOAD_TIMEOUT",
                "HF_HUB_ETAG_TIMEOUT",
                "HF_HUB_VERBOSITY",
            )
            if os.getenv(key) is not None
        },
    }
    atomic_write_json(raw_metadata, paths.raw_metadata)
    if not complete:
        failures = [
            f"{item.get('dataset_id', item.get('local_path', 'source'))}: "
            f"{item.get('error', item.get('status', 'unknown'))}"
            for item in source_reports
            if item.get("status") != "ok"
        ]
        failure_text = f" Source failures: {'; '.join(failures)}" if failures else ""
        raise RuntimeError(
            f"Raw pool for {language} is incomplete: expected exactly {expected_rows} unique rows, "
            f"found {actual_rows} (missing {expected_rows - actual_rows}). "
            f"The partial cache was preserved at {paths.raw_cache}; rerun the same stage to supplement it."
            f"{failure_text}"
        )
    return {
        "language": language,
        "status": status,
        "source_mode": source_mode,
        "row_contract_mode": row_contract_mode,
        "schema_repairs": schema_repairs,
        "raw_rows": actual_rows,
        "expected_rows": expected_rows,
        "partial_cache_rows": partial_cache_rows,
        "supplemented_rows": supplemented_rows,
        "download_rounds_attempted": download_rounds_attempted,
        "raw_cache": str(paths.raw_cache),
        "metadata": str(paths.raw_metadata),
    }

def ensure_split_metadata(
    paths: LanguagePaths,
    settings: dict[str, Any],
    config_path: Path,
) -> Path:
    """Create or repair split metadata without regenerating valid Parquet files."""
    train_split_name = str(settings.get("train_split_name", "calibration"))
    train = pd.read_parquet(paths.calibration)
    test = pd.read_parquet(paths.test)
    payload = {
        "created_at": utc_now(),
        "status": "recovered_existing_splits",
        "language": paths.language,
        "seed": int(settings.get("seed", 42)),
        "train_seed": int(settings.get("train_seed", settings.get("seed", 42))),
        "test_seed": int(settings.get("test_seed", int(settings.get("seed", 42)) + 1)),
        "num_train": len(train),
        "num_test": len(test),
        "train_split_name": train_split_name,
        "train_global_ids": train["global_id"].astype(str).tolist(),
        "test_global_ids": test["global_id"].astype(str).tolist(),
        "train_content_sha256": train.get("content_sha256", pd.Series(dtype=str)).astype(str).tolist(),
        "test_content_sha256": test.get("content_sha256", pd.Series(dtype=str)).astype(str).tolist(),
        "model_name": str(settings.get("tokenizer_model")),
        "add_special_tokens": bool(settings.get("add_special_tokens", True)),
        "min_tokens": int(settings.get("min_tokens", 150)),
        "max_tokens": int(settings.get("max_tokens", 850)),
        "overlong_document_policy": str(settings.get("overlong_document_policy", "truncate")),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "calibration_path": str(paths.calibration),
        "test_path": str(paths.test),
        "calibration_sha256": sha256_file(paths.calibration),
        "test_sha256": sha256_file(paths.test),
    }
    atomic_write_json(payload, paths.split_metadata)
    return paths.split_metadata


def prepare_cached_language(
    language: str,
    settings: dict[str, Any],
    project_root: Path,
    config_path: Path,
    tokenizer: Any,
    force_prepare: bool = False,
) -> dict[str, Any]:
    """Filter a cached raw pool and create deterministic train/test parquet files."""
    paths = build_paths(settings, language, project_root)
    paths.calibration.parent.mkdir(parents=True, exist_ok=True)
    if not force_prepare and outputs_ready(paths, settings):
        ensure_split_metadata(paths, settings, config_path)
        LOGGER.info("[SKIP] %s: train/test parquet already exist and are valid", language)
        return {
            "language": language,
            "status": "skipped_existing_splits",
            "calibration": str(paths.calibration),
            "train": str(paths.calibration),
            "test": str(paths.test),
        }
    if not paths.raw_cache.is_file() or paths.raw_cache.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing raw cache for {language}: {paths.raw_cache}. Run dataset download first."
        )
    pool, raw_schema_repairs = ensure_raw_pool_schema(pd.read_parquet(paths.raw_cache), language)
    if raw_schema_repairs:
        LOGGER.info("[MIGRATE] %s raw schema repairs before split preparation: %s", language, ", ".join(raw_schema_repairs))
        atomic_to_parquet(pool, paths.raw_cache)
    eligible = filter_by_tokens(pool, tokenizer, settings)
    token_filter_summary = dict(eligible.attrs.get("token_filter_summary") or {})
    required_rows = int(settings.get("num_train", 260)) + int(settings.get("num_test", 100))
    if len(eligible) < required_rows:
        raise ValueError(
            f"{language}: only {len(eligible)} documents satisfy the token-window contract; "
            f"need {required_rows}. raw_rows={len(pool)}, "
            f"raw_unique_content={pool['content'].map(sha256_text).nunique()}, "
            f"below_min={token_filter_summary.get('below_min_tokens', 'unknown')}, "
            f"over_max={token_filter_summary.get('over_max_tokens', 'unknown')}, "
            f"truncated={token_filter_summary.get('truncated_to_window', 'unknown')}. "
            "Rerun the full pipeline with the latest code so data.download can "
            "revalidate content hashes and supplement any collapsed raw cache."
        )
    train, test, split_metadata = build_splits(eligible, language, settings)
    atomic_to_parquet(train, paths.calibration)
    atomic_to_parquet(test, paths.test)

    split_metadata.update(
        {
            "created_at": utc_now(),
            "model_name": str(settings.get("tokenizer_model")),
            "add_special_tokens": bool(settings.get("add_special_tokens", True)),
            "min_tokens": int(settings.get("min_tokens", 150)),
            "max_tokens": int(settings.get("max_tokens", 850)),
            "overlong_document_policy": str(settings.get("overlong_document_policy", "truncate")),
            "token_filter_summary": token_filter_summary,
            "raw_rows": len(pool),
            "raw_schema_repairs": raw_schema_repairs,
            "config_path": str(config_path),
            "config_sha256": sha256_file(config_path),
            "raw_cache": str(paths.raw_cache),
            "raw_cache_sha256": sha256_file(paths.raw_cache),
            "calibration_path": str(paths.calibration),
                "test_path": str(paths.test),
            "calibration_sha256": sha256_file(paths.calibration),
            "test_sha256": sha256_file(paths.test),
        }
    )
    atomic_write_json(split_metadata, paths.split_metadata)
    LOGGER.info(
        "[DONE] %s: raw=%d eligible=%d train=%d test=%d",
        language, len(pool), len(eligible), len(train), len(test),
    )
    return {
        "language": language,
        "status": "prepared",
        "raw_rows": len(pool),
        "eligible_rows": len(eligible),
        "train_rows": len(train),
        "test_rows": len(test),
        "calibration": str(paths.calibration),
        "train": str(paths.calibration),
        "test": str(paths.test),
        "metadata": str(paths.split_metadata),
    }


def prepare_language(
    language: str,
    dataset_cfg: dict[str, Any],
    settings: dict[str, Any],
    project_root: Path,
    config_path: Path,
    tokenizer: Any,
    force_download: bool = False,
    force_prepare: bool = False,
) -> dict[str, Any]:
    cache_language(language, dataset_cfg, settings, project_root, config_path, force_download)
    return prepare_cached_language(language, settings, project_root, config_path, tokenizer, force_prepare)

def write_run_summary(results: list[dict[str, Any]], settings: dict[str, Any], project_root: Path) -> tuple[Path, Path]:
    normalized_dir = (project_root / str(settings.get("normalized_dir", "data/normalized"))).resolve()
    normalized_dir.mkdir(parents=True, exist_ok=True)
    json_path = normalized_dir / "multilingual_dataset_manifest.json"
    csv_path = normalized_dir / "multilingual_split_summary.csv"
    payload = {
        "created_at": utc_now(),
        "settings": settings,
        "results": results,
    }
    atomic_write_json(payload, json_path)
    pd.DataFrame(results).to_csv(csv_path, index=False)
    return json_path, csv_path
