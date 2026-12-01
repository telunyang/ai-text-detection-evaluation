"""Joint calibration/test source resampling of saved Fast-DetectGPT scores.

No model loading or inference. All execution choices come from the JSON config.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_revision import auc, ranks, weighted_auc, fit

ROOT = Path(__file__).resolve().parents[2]
KEYS = ['language', 'condition', 'generator_id', 'scorer_id']


def weights(rng, replicates, size):
    return np.array([np.bincount(rng.integers(size, size=size), minlength=size)
                     for _ in range(replicates)], dtype=np.int16)


def weighted_thresholds(human, source_weights, directions, target):
    """Tie-safe empirical tail, equivalent to refitting expanded source draws."""
    thresholds = np.empty(len(source_weights))
    rank_position = len(human) - int(np.floor(target*len(human) + 1e-12))
    for direction in [1., -1.]:
        mask = directions == direction
        if not mask.any():
            continue
        scores = direction*human
        order = np.argsort(scores)
        cumulative = source_weights[mask][:, order].cumsum(axis=1)
        indices = (cumulative >= rank_position).argmax(axis=1)
        thresholds[mask] = np.nextafter(scores[order][indices], np.inf)
    return thresholds


def predicted_rates(test, directions, thresholds, test_weights, batch, miss_counts=None):
    fpr, tpr = np.empty(len(directions)), np.empty(len(directions))
    for start in range(0, len(directions), batch):
        stop = min(start+batch, len(directions))
        direction = directions[start:stop, None]
        threshold = thresholds[start:stop, None]
        human = direction*test[:, 0][None, :] >= threshold
        ai = direction*test[:, 1][None, :] >= threshold
        w = test_weights[start:stop]
        fpr[start:stop] = (w*human).sum(axis=1)/w.sum(axis=1)
        tpr[start:stop] = (w*ai).sum(axis=1)/w.sum(axis=1)
        if miss_counts is not None:
            miss_counts[start:stop] += ~ai
    return fpr, tpr


def summarize(values, prefix):
    low, median, high = np.quantile(values, [.025, .5, .975])
    return {prefix+'_low': float(low), prefix+'_median': float(median), prefix+'_high': float(high)}


def main(config):
    run, out = ROOT/config['run_dir'], ROOT/config['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(run/'evaluation/metrics.csv')
    metrics = metrics[metrics.scoring_mode.eq('full_plain')].copy()
    by_key = {tuple(row[k] for k in KEYS): row for row in metrics.to_dict('records')}
    focus = set()
    for key, row in by_key.items():
        endpoints = (row['condition'] == 'base_raw_continuation' and
                     row['generator_id'] in ['qwen25_05b_base', 'qwen25_14b_base'] and
                     row['scorer_id'] in ['qwen25_05b_base', 'qwen25_14b_base'])
        diagnostic = (row['orientation'] < 0 or
            abs(row['calibration_raw_auroc']-.5) <= config['near_chance_calibration_band'] or
            row['test_calibrated_auroc'] <= config['near_chance_test_auroc_max'])
        if endpoints or diagnostic:
            focus.add(key)
    transfer_keys = [('ko', task, 'qwen25_05b_it', 'qwen25_7b_it')
                     for task in ['instruct_paraphrase', 'instruct_prompted_continuation']]
    transfer_reference = ('ko', 'base_raw_continuation', 'qwen25_05b_base', 'qwen25_7b_it')
    focus.update(transfer_keys + [transfer_reference])
    pd.DataFrame(sorted(focus), columns=KEYS).to_csv(out/'joint_focus_plan.csv', index=False)
    files, groups = {}, {}

    def group(key):
        if key in groups:
            return groups[key]
        language, task, generator, scorer = key
        filename = f'{generator}__{task}__by__{scorer}.parquet'
        if filename not in files:
            files[filename] = pd.read_parquet(run/'scores'/filename,
                columns=['language', 'split', 'global_id', 'label', 'fdg_discrepancy'],
                filters=[('scoring_mode', '=', 'full_plain')])
        frame = files[filename]
        data, ids = {}, {}
        for split in ['calibration', 'test']:
            part = frame[frame.language.eq(language) & frame.split.eq(split)]
            h = part[part.label.eq(0)].sort_values('global_id')
            g = part[part.label.eq(1)].sort_values('global_id')
            assert len(h) == len(g) == 1000 and h.global_id.to_list() == g.global_id.to_list()
            data[split] = np.column_stack([h.fdg_discrepancy, g.fdg_discrepancy])
            ids[split] = h.global_id.to_list()
        assert not set(ids['calibration']) & set(ids['test'])
        row = by_key[key]
        assert abs(auc(*data['calibration'].T)-row['calibration_raw_auroc']) < 1e-12
        assert abs(auc(*(row['orientation']*data['test']).T)-row['test_calibrated_auroc']) < 1e-12
        groups[key] = data, ids
        return groups[key]

    conditional, shared, transfer, shared_by_generator, draws_for_transfers = [], [], [], [], {}
    all_directions = []
    for li, language in enumerate(config['languages']):
        rng_cal, rng_test = [np.random.default_rng(s) for s in
                            np.random.SeedSequence(config['seed']+li).spawn(2)]
        wc = weights(rng_cal, config['bootstrap_replicates'], 1000)
        wt = weights(rng_test, config['bootstrap_replicates'], 1000)
        language_focus = {key for key in focus if key[0] == language}
        para_keys = {key for key in by_key if key[0] == language and key[1] == 'instruct_paraphrase'}
        selected = sorted(language_focus | para_keys)
        # One miss-count matrix per generator, updated by the ten recalibrated scorers.
        misses = {f'qwen25_{size}_it': np.zeros((len(wc), 1000), dtype=np.uint8) for size in config['sizes']}
        canonical_ids = None
        for gi, key in enumerate(selected):
            data, ids = group(key)
            if canonical_ids is None:
                canonical_ids = ids
            assert ids == canonical_ids
            row = by_key[key]
            calibration_ranks = ranks(data['calibration'])
            cal_auc = np.array([weighted_auc(w, calibration_ranks) for w in wc])
            direction = np.where(cal_auc < .5, -1., 1.)
            all_directions.append(dict(zip(KEYS, key)) | dict(
                legacy_orientation=row['orientation'], bootstrap_negative_fraction=float((direction < 0).mean()),
                orientation_change_fraction=float((direction != row['orientation']).mean())))
            is_focus = key in language_focus
            if is_focus:
                test_ranks = ranks(data['test'])
                test_raw = np.array([weighted_auc(w, test_ranks) for w in wt])
                joint_auc = np.where(direction > 0, test_raw, 1-test_raw)
                fixed_auc = test_raw if row['orientation'] > 0 else 1-test_raw
            for target in config['targets']:
                th = weighted_thresholds(data['calibration'][:, 0], wc, direction, target)
                update = misses[key[2]] if key[1] == 'instruct_paraphrase' and target == .01 else None
                jfpr, jtpr = predicted_rates(data['test'], direction, th, wt,
                                            config['prediction_batch_size'], update)
                if is_focus:
                    suffix = '1pct' if target == .01 else '5pct'
                    cfpr, ctpr = predicted_rates(data['test'], np.full(len(wt), row['orientation']),
                        np.full(len(wt), row[f'threshold_at_{suffix}_fpr']), wt, config['prediction_batch_size'])
                    summary = dict(zip(KEYS, key)) | dict(target_fpr=target, sources=1000,
                        point_auroc=row['test_calibrated_auroc'], point_tpr=row[f'ai_tpr_at_{suffix}_fpr'],
                        point_fpr=row[f'realized_human_fpr_at_{suffix}'], point_threshold=row[f'threshold_at_{suffix}_fpr'],
                        orientation_change_fraction=float((direction != row['orientation']).mean()))
                    for name, values in [('joint_auroc', joint_auc), ('conditional_auroc', fixed_auc),
                        ('joint_tpr', jtpr), ('joint_fpr', jfpr), ('conditional_tpr', ctpr),
                        ('conditional_fpr', cfpr), ('threshold', th)]:
                        summary.update(summarize(values, name))
                    conditional.append(summary)
                if language == 'ko' and (key in transfer_keys or key == transfer_reference):
                    draws_for_transfers[(key, target)] = dict(direction=direction.copy(), threshold=th.copy(),
                                                             joint_tpr=jtpr.copy(), data=data['test'])
            if (gi+1) % 10 == 0:
                print(f'Joint calibration {language}: {gi+1}/{len(selected)} groups', flush=True)
        all_miss, half_miss = [], []
        for generator, matrix in misses.items():
            all_rate = (wt*(matrix == 10)).sum(axis=1)/1000
            half_rate = (wt*(matrix >= 5)).sum(axis=1)/1000
            shared_by_generator.append(dict(language=language, generator_id=generator,
                **summarize(all_rate, 'all_ten'), **summarize(half_rate, 'at_least_five')))
            all_miss.append(all_rate); half_miss.append(half_rate)
        # Same test-source weight in all sizes preserves source clustering.
        shared.append(dict(language=language, sources=1000, repeated_records=5000,
            **summarize(np.mean(all_miss, axis=0), 'all_ten'),
            **summarize(np.mean(half_miss, axis=0), 'at_least_five')))
        pd.DataFrame(conditional).to_csv(out/'joint_operating_intervals.csv', index=False)
        pd.DataFrame(shared).to_csv(out/'joint_shared_misses.csv', index=False)
        if language == 'ko':
            for key in transfer_keys:
                for target in config['targets']:
                    fitted = draws_for_transfers[(key, target)]
                    fixed = draws_for_transfers[(transfer_reference, target)]
                    fpr, tpr = predicted_rates(fitted['data'], fixed['direction'], fixed['threshold'], wt,
                                               config['prediction_batch_size'])
                    transfer.append(dict(zip(KEYS, key)) | dict(target_fpr=target,
                        **summarize(tpr-fitted['joint_tpr'], 'joint_delta_tpr'),
                        **summarize(tpr, 'joint_fixed_tpr'), **summarize(fpr, 'joint_fixed_fpr')))
        print(f'Joint calibration completed for {language}', flush=True)
    pd.DataFrame(shared_by_generator).to_csv(out/'joint_shared_misses_by_generator.csv', index=False)
    pd.DataFrame(all_directions).to_csv(out/'joint_orientation_stability.csv', index=False)
    pd.DataFrame(transfer).to_csv(out/'joint_transfer_intervals.csv', index=False)

    # Genuine excluded-configuration rule fitting, within the existing corpus.
    leaveout = []
    for language in config['languages']:
        for scorer in sorted(metrics.scorer_id.unique()):
            keys = [key for key in by_key if key[0] == language and key[3] == scorer]
            human = group(keys[0])[0]['calibration'][:, 0]
            for key in keys:
                assert np.array_equal(group(key)[0]['calibration'][:, 0], human)
            for unit in config['leave_out_units']:
                index = KEYS.index(unit)
                for held in sorted({key[index] for key in keys}):
                    train = [key for key in keys if key[index] != held]
                    test = [key for key in keys if key[index] == held]
                    generated = np.concatenate([group(key)[0]['calibration'][:, 1] for key in train])
                    direction, thresholds = fit(human, generated, config['targets'])
                    for key in test:
                        data = group(key)[0]['test']*direction
                        row = by_key[key]
                        for target, threshold in thresholds.items():
                            suffix = '1pct' if target == .01 else '5pct'
                            tpr = float(np.mean(data[:, 1] >= threshold))
                            leaveout.append(dict(zip(KEYS, key)) | dict(exclusion_unit=unit, excluded_value=held,
                                training_configurations=len(train), calibration_human=1000,
                                calibration_generated=len(generated), orientation=direction, threshold=threshold,
                                target_fpr=target, test_auroc=auc(*data.T), test_tpr=tpr,
                                test_fpr=float(np.mean(data[:, 0] >= threshold)),
                                delta_tpr=tpr-row[f'ai_tpr_at_{suffix}_fpr']))
    pd.DataFrame(leaveout).to_csv(out/'leave_configuration_out.csv', index=False)
    produced = ['joint_focus_plan.csv', 'joint_operating_intervals.csv', 'joint_shared_misses.csv',
                'joint_shared_misses_by_generator.csv', 'joint_orientation_stability.csv',
                'joint_transfer_intervals.csv', 'leave_configuration_out.csv']
    manifest = dict(config=config, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selected_focus_groups=len(focus), score_groups_resampled=len(all_directions),
        calibration_test_source_ids_disjoint=True, within_language_ids_common=True,
        inference_performed=False, interval_scope='marginal empirical joint resampling; saved generations fixed',
        outputs={name: hashlib.sha256((out/name).read_bytes()).hexdigest() for name in produced})
    (out/'joint_calibration_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k != 'outputs'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('joint_calibration_config_v005.json'))
    args = parser.parse_args()
    main(json.loads(args.config.read_text(encoding='utf-8')))
