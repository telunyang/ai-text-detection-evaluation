from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from ..config import load_yaml
from ..downloads import apply_download_profile, resolve_download_profile
from ..multilingual_datasets import (
    build_paths,
    cache_language,
    ensure_split_metadata,
    load_tokenizer,
    outputs_ready,
    prepare_cached_language,
    write_run_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download raw multilingual pools and/or create deterministic train/test parquet files.")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--download-config", default=os.getenv("FDG_DOWNLOAD_CONFIG", "configs/download.yaml"))
    parser.add_argument("--download-profile", default=os.getenv("FDG_DOWNLOAD_PROFILE"))
    parser.add_argument("--mode", choices=["download", "prepare", "all"], default="all")
    parser.add_argument("--languages", default=None, help="Comma-separated subset; default is every YAML language.")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--project-root", default=".")
    return parser.parse_args()


def main() -> bool:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    project_root = Path(args.project_root).resolve()
    download_config = Path(args.download_config)
    if not download_config.is_absolute():
        download_config = project_root / download_config
    profile = resolve_download_profile(download_config, args.download_profile)
    effective_environment = apply_download_profile(profile)
    logging.info(
        "[DOWNLOAD_PROFILE] %s max_workers=%d env=%s dataset_streaming=%s",
        profile.name,
        profile.max_workers,
        effective_environment,
        profile.dataset_streaming.public_dict(),
    )
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    settings = dict(config.get("settings") or {})
    datasets = dict(config.get("datasets") or {})
    selected = list(datasets)
    if args.languages:
        selected = [x.strip() for x in args.languages.split(",") if x.strip()]
        unknown = sorted(set(selected) - set(datasets))
        if unknown:
            raise ValueError(f"Unknown languages: {unknown}; available={list(datasets)}")

    results = []
    used_remote_streaming_download = False
    if args.mode in {"download", "all"}:
        for language in selected:
            result = cache_language(
                language, dict(datasets[language] or {}), settings,
                project_root, config_path, args.force_download,
                streaming_policy=profile.dataset_streaming.public_dict(),
            )
            results.append(result)
            used_remote_streaming_download = used_remote_streaming_download or result.get("source_mode") in {"huggingface", "remote_stream"}

    if args.mode in {"prepare", "all"}:
        tokenizer = None
        for language in selected:
            paths = build_paths(settings, language, project_root)
            if not args.force_prepare and outputs_ready(paths, settings):
                ensure_split_metadata(paths, settings, config_path)
                results.append({
                    "language": language,
                    "status": "skipped_existing_splits",
                    "calibration": str(paths.calibration),
                    "train": str(paths.calibration),
                    "test": str(paths.test),
                })
                continue
            if tokenizer is None:
                tokenizer = load_tokenizer(settings)
            results.append(prepare_cached_language(
                language, settings, project_root, config_path, tokenizer, args.force_prepare,
            ))

    manifest, summary = write_run_summary(results, settings, project_root)
    print(f"manifest={manifest}")
    print(f"summary={summary}")
    for result in results:
        print(result)
    return used_remote_streaming_download


def safe_native_exit_after_streaming(successful_streaming_mode: bool) -> None:
    """Bypass fragile third-party native teardown after a successful download.

    All project outputs use atomic writes and stdout/stderr are flushed first.
    Set FDG_DISABLE_HF_STREAMING_SAFE_EXIT=1 only for debugging/profiling tools
    that require normal Python atexit processing.
    """
    disabled = os.getenv("FDG_DISABLE_HF_STREAMING_SAFE_EXIT", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if not successful_streaming_mode or disabled:
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    used_streaming_download = main()
    safe_native_exit_after_streaming(used_streaming_download)
