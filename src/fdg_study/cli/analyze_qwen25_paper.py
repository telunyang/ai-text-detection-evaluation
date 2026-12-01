"""Build a complete FDG-only paper analysis from finalized Qwen2.5 results."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn

from ..artifacts import canonical_hash, file_descriptor, utc_now
from ..checkpointing import atomic_text
from .. import paper_analysis as pa

_BUNDLES = None


def _initialize_worker(bundles):
    global _BUNDLES
    _BUNDLES = bundles


def _worker(task):
    comparison, replicates, seed = task
    seed = int(canonical_hash({'seed': seed, 'comparison_id': comparison['comparison_id']})[:16], 16)
    result, draws = pa.paired_bootstrap(_BUNDLES[comparison['a_id']], _BUNDLES[comparison['b_id']], replicates, seed)
    keep_draws = 'size_14b_minus_05b' in comparison['family']
    return comparison['comparison_id'], result, draws if keep_draws else None


def _save_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _write_json(path, data):
    atomic_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def _save_comparison(cache, cid, result, draws):
    if draws is not None:
        temporary = cache / f'{cid}.npz.tmp'
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, draws=draws)
        os.replace(temporary, cache/f'{cid}.npz')
    _write_json(cache/f'{cid}.json', result)


def _load_comparison(cache, comparison):
    cid = comparison['comparison_id']
    path = cache/f'{cid}.json'
    if not path.exists():
        return None
    if 'size_14b_minus_05b' in comparison['family'] and not (cache/f'{cid}.npz').exists():
        return None
    return json.loads(path.read_text())


def run(args):
    run_dir, output = args.run_dir.resolve(), args.output_dir.resolve()
    protected = ['scores', 'evaluation', 'state', 'generations', 'cohorts', 'binoculars', 'telemetry', 'logs', 'experiment_configs', 'errors', 'analysis']
    if output == run_dir or any(output.is_relative_to(run_dir/name) for name in protected):
        raise ValueError('Use a separate paper output directory, not a pipeline artifact directory')
    output.mkdir(parents=True, exist_ok=True)
    lock = (output/'.analysis.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another paper analysis is already writing this output directory') from None
    try:
        _run_locked(args, run_dir, output)
    except BaseException as exc:
        path = output/'analysis_manifest.json'
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest.get('status') == 'running':
                manifest.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                                stopped_at=utc_now(), error_type=type(exc).__name__, error=str(exc))
                _write_json(path, manifest)
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _run_locked(args, run_dir, output):
    started = time.monotonic()
    print('[AUDIT] Checking finalized FDG stages; no model inference...', flush=True)
    for stage in ['local.cohort', 'local.evaluate', 'local.scaling_analysis', 'errors.analyze']:
        marker = run_dir/'state'/f'{stage}.json'
        if not marker.exists() or json.loads(marker.read_text()).get('status') != 'complete':
            raise ValueError(f'Required finalized stage missing: {stage}')
    markers = list((run_dir/'state').glob('local.score.*.json'))
    if len(markers) != 150 or any(json.loads(f.read_text()).get('status') != 'complete' for f in markers):
        raise ValueError('Expected 150 completed local.score markers')
    metrics_path, ledger_path = run_dir/'evaluation/metrics.parquet', run_dir/'evaluation/error_ledger.parquet'
    summary_path, cohort_path = run_dir/'evaluation/evaluation_summary.json', run_dir/'cohorts/local/cohort_summary.json'
    metrics = pd.read_parquet(metrics_path)
    audit = pa.audit_metrics(metrics, json.loads(summary_path.read_text()), json.loads(cohort_path.read_text()))
    transfer_paths = [run_dir/'scores'/f'qwen25_05b_base__base_raw_continuation__by__{scorer}.parquet'
                      for scorer in sorted(metrics.scorer_id.unique())]
    settings = {'version': pa.VERSION, 'bootstrap_replicates': args.bootstrap_replicates, 'seed': args.seed,
                'primary_mode': 'full_plain', 'endpoint_sizes_b': [.5, 14.], 'transfer_calibrator': 'qwen25_05b_base',
                'intervals': 'marginal percentile 95%; fixed calibration; source-paired within language',
                'multiplicity': 'Holm per comparison family and binary endpoint; exact McNemar tests',
                'selection': 'post-hoc design-defined comparisons, not preregistered', 'binoculars_included': False}
    inputs = [file_descriptor(p) for p in [metrics_path, ledger_path, summary_path, cohort_path, *transfer_paths]]
    code = [file_descriptor(Path(pa.__file__)), file_descriptor(Path(__file__))]
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scipy': scipy.__version__, 'sklearn': sklearn.__version__}
    fingerprint = canonical_hash({'inputs': inputs, 'settings': settings, 'code': code, 'versions': versions})
    cache = output/'checkpoints'/fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'running', 'started_at': utc_now(), 'input_run': str(run_dir),
                'fingerprint': fingerprint, 'inputs': inputs, 'settings': settings, 'code': code, 'versions': versions}
    _write_json(output/'analysis_manifest.json', manifest)
    tables = output/'tables'
    tables.mkdir(exist_ok=True)
    _write_json(output/'integrity_audit.json', audit)
    print('[DATA] Reading selected test-ledger columns...', flush=True)
    columns = list(dict.fromkeys(pa.GROUP_COLUMNS+[
        'global_id', 'label', 'prediction', 'calibrated_score', 'fdg_discrepancy',
        'source_generated_sequence_ratio', 'generated_source_length_ratio',
    ]))
    ledger = pd.read_parquet(ledger_path, columns=columns)
    if len(ledger) != 3_500_000:
        raise ValueError('Unexpected ledger row count')
    print('[AUDIT] Verifying source pairing and agreement with saved metrics...', flush=True)
    bundles, source_audit = pa.build_bundles(metrics, ledger)
    _save_csv(source_audit, tables/'source_pairing_audit.csv')
    _save_csv(metrics, tables/'all_group_metrics.csv')
    primary = metrics[metrics.scoring_mode == 'full_plain'].copy()
    _save_csv(primary.sort_values(['language', 'condition', 'scorer_id', 'generator_total_parameters_b']), tables/'generator_curves_fixed_scorer.csv')
    _save_csv(primary.sort_values(['language', 'generator_id', 'condition', 'scorer_total_parameters_b']), tables/'scorer_curves_fixed_generator.csv')
    _save_csv(pa.scale_trends(metrics), tables/'scale_trends_descriptive.csv')
    model_columns = ['id', 'name', 'family', 'tuning', 'total_parameters_b', 'scale_order', 'matched_pair_id']
    inventories = []
    for role in ['generator', 'scorer']:
        columns_role = [f'{role}_{c}' for c in model_columns]
        inv = metrics[columns_role].drop_duplicates().rename(columns={f'{role}_{c}': c for c in model_columns})
        inv['role'] = role
        inventories.append(inv)
    _save_csv(pd.concat(inventories, ignore_index=True), tables/'model_inventory.csv')
    risk = pa.risk_table(metrics)
    _save_csv(risk, tables/'operating_point_risk.csv')
    _save_csv(pa.prevalence_scenarios(risk), tables/'prevalence_scenarios.csv')
    orientation = metrics[pa.GROUP_COLUMNS+['orientation', 'calibration_raw_auroc', 'test_raw_auroc', 'test_calibrated_auroc']].copy()
    orientation['direction_flipped_on_calibration'] = orientation.orientation < 0
    _save_csv(orientation, tables/'orientation_diagnostics.csv')
    print('[ERRORS] Computing within-condition agreement and exploratory strata...', flush=True)
    agreement, persistence = pa.error_agreement(ledger)
    _save_csv(agreement, tables/'scorer_error_agreement.csv')
    _save_csv(persistence, tables/'source_error_persistence.csv')
    _save_csv(pa.similarity_strata(ledger), tables/'similarity_length_strata.csv')
    print('[TRANSFER] Freezing 0.5B Base calibration; evaluating held generators...', flush=True)
    _save_csv(pa.fixed_calibrator_transfer(metrics, ledger, run_dir), tables/'fixed_calibrator_transfer.csv')
    del ledger
    plan = pa.plan_comparisons(metrics)
    _save_csv(pd.DataFrame(plan), tables/'comparison_plan.csv')
    results, missing = {}, []
    for comparison in plan:
        saved = _load_comparison(cache, comparison)
        if saved is None:
            missing.append((comparison, args.bootstrap_replicates, args.seed))
        else:
            results[comparison['comparison_id']] = saved
    print(f'[RESUME] {len(results)}/{len(plan)} paired comparisons restored; workers={args.workers}; bootstrap={args.bootstrap_replicates}', flush=True)
    initial, bootstrap_started = len(results), time.monotonic()
    if missing:
        context = multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context, initializer=_initialize_worker, initargs=(bundles,)) as pool:
            futures = {pool.submit(_worker, task): task[0] for task in missing}
            try:
                for future in as_completed(futures):
                    cid, result, draws = future.result()
                    _save_comparison(cache, cid, result, draws)
                    results[cid] = result
                    done = len(results)-initial
                    if done == 1 or done % 25 == 0 or len(results) == len(plan):
                        elapsed = time.monotonic()-bootstrap_started
                        eta = elapsed/done*(len(plan)-len(results))
                        print(f'[PAIRED] {len(results)}/{len(plan)}; ETA {eta/60:.1f} min', flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    paired = pa.adjust_tests(pd.DataFrame([{**c, **results[c['comparison_id']]} for c in plan]))
    _save_csv(paired, tables/'paired_comparisons.csv')
    for family, frame in paired.groupby('family'):
        _save_csv(frame, tables/f'{family}.csv')
    _save_csv(pa.language_interactions(plan, results, cache), tables/'language_scale_interactions.csv')
    print('[FIGURES] Writing publication figure drafts (PNG and PDF)...', flush=True)
    from ..paper_figures import make_figures, write_report
    make_figures(metrics, paired, risk, tables, output/'figures')
    write_report(output, metrics, paired, audit, settings)
    manifest.update(status='complete', finished_at=utc_now(), wall_seconds=time.monotonic()-started,
                    comparisons=len(plan), restored_comparisons=initial,
                    tables=len(list(tables.glob('*.csv'))), figures=len(list((output/'figures').glob('*.pdf'))))
    _write_json(output/'analysis_manifest.json', manifest)
    print(f'[DONE] {manifest["tables"]} tables, {manifest["figures"]} figures; report: {output/"REPORT.md"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('outputs/study_qwen25_completed'))
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--bootstrap-replicates', type=int, default=5000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261023)
    args = parser.parse_args()
    if args.bootstrap_replicates < 2 or args.workers < 1:
        parser.error('At least two bootstrap replicates and one worker required')
    args.output_dir = args.output_dir or args.run_dir/'paper/fdg'
    run(args)


if __name__ == '__main__':
    main()
