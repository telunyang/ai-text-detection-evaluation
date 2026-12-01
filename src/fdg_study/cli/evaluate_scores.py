from __future__ import annotations

import argparse
from pathlib import Path
import glob
import json
import os
import warnings
import time

import pandas as pd

from ..artifacts import canonical_hash, utc_now
from ..checkpointing import atomic_parquet, atomic_text, checkpoint_fingerprint, checkpoint_policy
from ..config import evaluation_computation_config, load_yaml, resolve_evaluation_config
from ..evaluation import GROUP_COLUMNS, METADATA_COLUMNS, evaluate_group, source_bootstrap_ci


def parse_args():
    parser = argparse.ArgumentParser(description="Fit thresholds on calibration only, then evaluate the untouched test split.")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--resume-config", default=None)
    parser.add_argument("--scope", choices=["local", "cloud"], default="local")
    parser.add_argument("--inputs", nargs="+", required=True, help="Files or glob patterns")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=None)
    return parser.parse_args()


def expand_inputs(patterns):
    files = []
    for pattern in patterns:
        matches = glob.glob(pattern, recursive=True)
        files.extend(matches or ([pattern] if Path(pattern).exists() else []))
    return sorted(set(files))


def _group_id(values: dict) -> str:
    return canonical_hash(values)


def _atomic_state(path: Path, payload: dict) -> None:
    atomic_text(path, json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _load_internal(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def _replace_group(frame: pd.DataFrame, group_values: dict, additions: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return additions.reset_index(drop=True)
    mask = pd.Series(True, index=frame.index)
    for column, value in group_values.items():
        if column not in frame.columns:
            mask &= False
        elif pd.isna(value):
            mask &= frame[column].isna()
        else:
            mask &= frame[column].eq(value)
    kept = frame.loc[~mask]
    return pd.concat([kept, additions], ignore_index=True)


def _write_artifact(frame: pd.DataFrame, path: Path, enabled: bool) -> None:
    if enabled:
        if path.suffix == ".csv":
            temporary = path.with_suffix(path.suffix + ".tmp")
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(temporary, index=False)
            os.replace(temporary, path)
        else:
            atomic_parquet(frame, path)
    else:
        path.unlink(missing_ok=True)


class _LedgerCheckpoint:
    """Keep legacy ledger intact; commit new per-group shards before state JSON.

    Only shards referenced by the committed state are loaded on resume. Orphans
    from an interrupted write are overwritten when that group is recomputed.
    """
    def __init__(self, root, legacy_path, state, enabled):
        self.root = root / "ledger_groups"
        self.legacy_path = legacy_path
        self.enabled = enabled
        self.shards = set(state.get("ledger_shards", []))
        self.pending = {}
        self.use_legacy = bool(state.get("ledger_legacy", bool(state)))
        if self.use_legacy and not legacy_path.is_file():
            raise ValueError("Missing legacy evaluation ledger checkpoint")
        for gid in self.shards:
            if not (self.root / f"{gid}.parquet").is_file():
                raise ValueError(f"Missing evaluation ledger shard: {gid}")

    def add(self, gid, frame):
        self.pending[gid] = frame

    def flush(self):
        if self.enabled:
            for gid, frame in self.pending.items():
                atomic_parquet(frame, self.root / f"{gid}.parquet")
                self.shards.add(gid)
            self.pending.clear()

    def state_fields(self):
        return {"ledger_shards": sorted(self.shards), "ledger_legacy": self.use_legacy}

    def assemble(self, completed):
        parts = []
        if self.use_legacy:
            legacy = pd.read_parquet(self.legacy_path)
            # Old checkpoints can contain an uncommitted group if interrupted
            # between writing the tables and committing evaluation_state.json.
            valid = completed - self.shards - set(self.pending)
            for keys, frame in legacy.groupby(GROUP_COLUMNS, dropna=False, sort=False):
                if _group_id(dict(zip(GROUP_COLUMNS, keys))) in valid:
                    parts.append(frame)
        parts.extend(pd.read_parquet(self.root / f"{gid}.parquet") for gid in sorted(self.shards))
        parts.extend(self.pending.values())
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True).sort_values(
            GROUP_COLUMNS, kind="stable", na_position="last", ignore_index=True,
        )


def main():
    args = parse_args()
    experiment = load_yaml(args.experiment)["experiment"]
    eval_cfg = resolve_evaluation_config(experiment, args.scope)
    resume_cfg = load_yaml(args.resume_config) if args.resume_config else {"resume": {"enabled": True}}
    files = expand_inputs(args.inputs)
    if not files:
        raise FileNotFoundError("No score files matched")
    print(f"[EVALUATE] Reading {len(files)} score files on CPU...", flush=True)
    frames = [pd.read_parquet(path) for path in files]
    data = pd.concat(frames, ignore_index=True)
    del frames
    missing = set(GROUP_COLUMNS + ["split", "label", "fdg_discrepancy", "global_id"]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing score columns: {sorted(missing)}")

    threshold_q = float(eval_cfg.get("threshold_quantile", 0.99))
    target_fprs = list(eval_cfg.get("target_fprs", [1.0 - threshold_q]))
    threshold_strategy = str(eval_cfg.get("threshold_strategy", "empirical_fpr"))
    orientation_from_calibration = bool(eval_cfg.get("orientation_from_calibration", True))
    require_disjoint = bool(eval_cfg.get("require_disjoint_source_ids", True))
    metric_flags = {key: bool(value) for key, value in (eval_cfg.get("metrics") or {}).items()}
    artifacts = {key: bool(value) for key, value in (eval_cfg.get("artifacts") or {}).items()}
    reps = args.bootstrap_replicates
    if reps is None:
        reps = int(eval_cfg.get("bootstrap_replicates", 20000))
    if not metric_flags.get("bootstrap_ci", True):
        reps = 0
    bootstrap_seed = int(eval_cfg.get("bootstrap_seed", 42))
    build_ledger = bool(artifacts.get("error_ledger_parquet", True) or metric_flags.get("bootstrap_ci", True))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else output / ".checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_path = checkpoint_dir / "evaluation_state.json"
    internal_metrics = checkpoint_dir / "metrics.partial.parquet"
    internal_thresholds = checkpoint_dir / "thresholds.partial.parquet"
    internal_ledger = checkpoint_dir / "ledger.partial.parquet"
    cp_policy = checkpoint_policy(resume_cfg, "evaluation")
    computation_cfg = evaluation_computation_config(experiment, args.scope)
    computation_cfg["bootstrap_replicates"] = reps
    fingerprint, fingerprint_payload = checkpoint_fingerprint(
        stage=f"{args.scope}_evaluation",
        config_paths=[],
        input_paths=files,
        parameters={
            "checkpoint_schema": 3,
            "scope": args.scope,
            "evaluation_computation": computation_cfg,
        },
    )
    state = {}
    if cp_policy["enabled"] and state_path.is_file():
        try:
            candidate = json.loads(state_path.read_text(encoding="utf-8"))
            if candidate.get("fingerprint") == fingerprint:
                state = candidate
        except Exception:
            state = {}
    if state and not internal_metrics.is_file():
        # A checkpoint state without its internal metric table is not resumable.
        state = {}
    completed = set(state.get("completed_group_ids") or [])
    metrics_df = _load_internal(internal_metrics) if state else pd.DataFrame()
    thresholds_df = _load_internal(internal_thresholds) if state else pd.DataFrame()
    ledger_store = _LedgerCheckpoint(checkpoint_dir, internal_ledger, state, cp_policy["enabled"]) if build_ledger else None

    min_tail = float(eval_cfg.get("minimum_expected_tail_observations", 10.0))
    tail_policy = str(eval_cfg.get("insufficient_tail_policy", "warn"))
    groups_since_checkpoint = 0
    grouped = data.groupby(GROUP_COLUMNS, dropna=False, sort=True)
    total_groups = grouped.ngroups
    initial_completed = len(completed)
    started = time.monotonic()
    print(f"[RESUME] {initial_completed}/{total_groups} groups restored; "
          f"bootstrap={reps}, CPU NumPy backend", flush=True)
    try:
        for group_index, (keys, frame) in enumerate(grouped):
            group_values = dict(zip(GROUP_COLUMNS, keys))
            gid = _group_id(group_values)
            if gid in completed:
                continue
            calibration = frame[frame["split"] == "calibration"]
            test = frame[frame["split"] == "test"]
            if calibration.empty or test.empty:
                continue
            if metric_flags.get("operating_points", True):
                n_human_cal = int((calibration["label"] == 0).sum())
                insufficient = [target for target in target_fprs if n_human_cal * float(target) < min_tail]
                if insufficient:
                    message = (
                        f"Group {group_values} has {n_human_cal} calibration-human rows; "
                        f"target FPRs {insufficient} have fewer than {min_tail:g} expected tail observations."
                    )
                    if tail_policy == "error":
                        raise ValueError(message)
                    if tail_policy == "skip":
                        warnings.warn(message + " Skipping the group.")
                        completed.add(gid)
                        continue
                    warnings.warn(message)

            metrics, ledger = evaluate_group(
                calibration,
                test,
                threshold_q,
                target_fprs=target_fprs,
                threshold_strategy=threshold_strategy,
                orientation_from_calibration=orientation_from_calibration,
                require_disjoint_source_ids=require_disjoint,
                metric_flags=metric_flags,
                build_error_ledger=build_ledger,
            )
            fitted_thresholds = metrics.pop("_threshold_rows")
            metrics.update(group_values)
            for column in METADATA_COLUMNS:
                if column in frame.columns:
                    values = frame[column].dropna()
                    metrics[column] = values.iloc[0] if not values.empty else None
            if reps > 0:
                metrics.update(source_bootstrap_ci(ledger, reps, seed=bootstrap_seed + group_index))
            one_metrics = pd.DataFrame([metrics])
            one_thresholds = pd.DataFrame([
                {
                    **group_values,
                    "threshold_rank": rank,
                    "threshold_strategy": threshold_strategy,
                    "threshold_source_split": "calibration",
                    "orientation": metrics.get("orientation"),
                    "calibration_raw_auroc": metrics.get("calibration_raw_auroc"),
                    "calibration_human_rows": int((calibration["label"] == 0).sum()),
                    "calibration_ai_rows": int((calibration["label"] == 1).sum()),
                    **threshold,
                }
                for rank, threshold in enumerate(fitted_thresholds)
            ])
            metrics_df = _replace_group(metrics_df, group_values, one_metrics)
            thresholds_df = _replace_group(thresholds_df, group_values, one_thresholds)
            if build_ledger:
                ledger_store.add(gid, ledger)
            completed.add(gid)
            groups_since_checkpoint += 1
            if cp_policy["enabled"] and groups_since_checkpoint >= cp_policy["checkpoint_every"]:
                atomic_parquet(metrics_df, internal_metrics)
                atomic_parquet(thresholds_df, internal_thresholds)
                if build_ledger:
                    ledger_store.flush()
                _atomic_state(state_path, {
                    "status": "running",
                    "updated_at": utc_now(),
                    "fingerprint": fingerprint,
                    "fingerprint_payload": fingerprint_payload,
                    **(ledger_store.state_fields() if build_ledger else {}),
                    "completed_group_ids": sorted(completed),
                    "completed_groups": len(completed),
                    "scope": args.scope,
                })
                groups_since_checkpoint = 0
            elapsed = time.monotonic() - started
            done = len(completed) - initial_completed
            eta = elapsed / max(done, 1) * (total_groups - len(completed))
            print(f"[EVALUATE] {len(completed)}/{total_groups} groups; "
                  f"{elapsed / max(done, 1):.2f}s/group; ETA {eta / 3600:.2f}h", flush=True)
    except KeyboardInterrupt:
        if cp_policy["enabled"]:
            if not metrics_df.empty: atomic_parquet(metrics_df, internal_metrics)
            if not thresholds_df.empty: atomic_parquet(thresholds_df, internal_thresholds)
            if build_ledger: ledger_store.flush()
            _atomic_state(state_path, {
                "status": "interrupted", "updated_at": utc_now(), "fingerprint": fingerprint,
                "fingerprint_payload": fingerprint_payload,
                **(ledger_store.state_fields() if build_ledger else {}),
                "completed_group_ids": sorted(completed),
                "completed_groups": len(completed), "scope": args.scope,
            })
        raise
    except Exception:
        if cp_policy["enabled"]:
            if not metrics_df.empty: atomic_parquet(metrics_df, internal_metrics)
            if not thresholds_df.empty: atomic_parquet(thresholds_df, internal_thresholds)
            if build_ledger: ledger_store.flush()
            _atomic_state(state_path, {
                "status": "failed", "updated_at": utc_now(), "fingerprint": fingerprint,
                "fingerprint_payload": fingerprint_payload,
                **(ledger_store.state_fields() if build_ledger else {}),
                "completed_group_ids": sorted(completed),
                "completed_groups": len(completed), "scope": args.scope,
            })
        raise

    if build_ledger:
        print("[EVALUATE] Assembling final error ledger...", flush=True)
    ledger_df = ledger_store.assemble(completed) if build_ledger else pd.DataFrame()
    _write_artifact(metrics_df, output / "metrics.csv", artifacts.get("metrics_csv", True))
    _write_artifact(metrics_df, output / "metrics.parquet", artifacts.get("metrics_parquet", True))
    _write_artifact(thresholds_df, output / "thresholds.csv", artifacts.get("thresholds_csv", True))
    _write_artifact(thresholds_df, output / "thresholds.parquet", artifacts.get("thresholds_parquet", True))
    _write_artifact(ledger_df, output / "error_ledger.parquet", artifacts.get("error_ledger_parquet", True))
    summary = {
        "scope": args.scope,
        "input_files": files,
        "groups": len(metrics_df),
        "threshold_rows": len(thresholds_df),
        "ledger_rows": len(ledger_df),
        "threshold_strategy": threshold_strategy,
        "threshold_source_split": "calibration",
        "test_used_for_threshold_selection": False,
        "target_fprs": target_fprs,
        "metrics_enabled": metric_flags,
        "artifacts_enabled": artifacts,
        "bootstrap_replicates": reps,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_mode": "test_source_ids_with_fixed_calibration_threshold" if reps > 0 else "disabled",
        "minimum_expected_tail_observations": min_tail,
        "insufficient_tail_policy": tail_policy,
        "checkpoint_dir": str(checkpoint_dir),
        "resumed_groups": int(state.get("completed_groups", 0) or 0),
    }
    if artifacts.get("summary_json", True):
        atomic_text(output / "evaluation_summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        (output / "evaluation_summary.json").unlink(missing_ok=True)
    if cp_policy["enabled"]:
        if not metrics_df.empty: atomic_parquet(metrics_df, internal_metrics)
        if not thresholds_df.empty: atomic_parquet(thresholds_df, internal_thresholds)
        if build_ledger: ledger_store.flush()
        _atomic_state(state_path, {
            "status": "complete", "updated_at": utc_now(), "fingerprint": fingerprint,
            "fingerprint_payload": fingerprint_payload,
            **(ledger_store.state_fields() if build_ledger else {}),
            "completed_group_ids": sorted(completed),
            "completed_groups": len(completed), "scope": args.scope,
        })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
