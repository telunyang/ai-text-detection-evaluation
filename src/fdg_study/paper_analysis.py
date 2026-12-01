"""Post-hoc, source-paired analyses of the finalized Qwen2.5 FDG experiment.

No model inference occurs here. Calibration thresholds remain fixed during all
bootstrap intervals. Primary and sensitivity comparisons are declared by code,
not selected by their test performance. They were not preregistered.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score

from .artifacts import canonical_hash
from .evaluation import GROUP_COLUMNS, fit_calibration_thresholds

SIZES = ('05b', '15b', '3b', '7b', '14b')
LANGUAGES = ('en', 'ja', 'ko', 'zh_cn', 'zh_tw')
CONDITIONS = ('base_raw_continuation', 'instruct_prompted_continuation', 'instruct_paraphrase')
DELTA_METRICS = ('auroc', 'human_fpr_1pct', 'ai_tpr_1pct', 'human_fpr_5pct', 'ai_tpr_5pct')
POINT_METRICS = ('test_raw_auroc', 'test_calibrated_auroc', 'test_auprc',
                 'realized_human_fpr_at_1pct', 'ai_tpr_at_1pct_fpr',
                 'realized_human_fpr_at_5pct', 'ai_tpr_at_5pct_fpr')
VERSION = 1


def group_id(row):
    return canonical_hash({k: row[k] for k in GROUP_COLUMNS})


def expected_groups():
    rows = []
    for language, size, scorer_size, tuning in itertools.product(LANGUAGES, SIZES, SIZES, ('base', 'instruct')):
        for condition in CONDITIONS:
            generator_tuning = 'base' if condition == CONDITIONS[0] else 'instruct'
            modes = ('full_plain',) if 'paraphrase' in condition else ('full_plain', 'suffix_plain', 'context_aligned')
            for mode in modes:
                rows.append(dict(language=language,
                                 generator_id=f'qwen25_{size}_{"base" if generator_tuning == "base" else "it"}',
                                 generator_tuning=generator_tuning, condition=condition,
                                 scorer_id=f'qwen25_{scorer_size}_{"base" if tuning == "base" else "it"}',
                                 scorer_tuning=tuning, scoring_mode=mode))
    return pd.DataFrame(rows)


def audit_metrics(metrics, summary, cohort):
    required = set(GROUP_COLUMNS + list(POINT_METRICS) + ['n_human', 'n_ai', 'threshold_at_5pct_fpr'])
    if not required.issubset(metrics):
        raise ValueError(f'Missing metric columns: {sorted(required - set(metrics))}')
    actual = set(map(tuple, metrics[GROUP_COLUMNS].itertuples(index=False, name=None)))
    expected = set(map(tuple, expected_groups()[GROUP_COLUMNS].itertuples(index=False, name=None)))
    if len(actual) != len(metrics) or actual != expected:
        raise ValueError(f'Incomplete Qwen2.5 matrix: {len(expected-actual)} missing, {len(actual-expected)} extra groups')
    if not np.isfinite(metrics[list(POINT_METRICS)].to_numpy(float)).all():
        raise ValueError('Non-finite primary metrics')
    if not metrics[['n_human', 'n_ai']].eq(1000).all().all():
        raise ValueError('Expected 1,000 test sources per class and language/group')
    if summary.get('groups') != len(expected) or summary.get('ledger_rows') != 3_500_000:
        raise ValueError('Evaluation summary counts disagree with the required design')
    if cohort.get('status') != 'ok' or cohort.get('selected_rows') != 10000:
        raise ValueError('Common cohort is not complete')
    return {'status': 'ok', 'metric_groups': len(metrics), 'expected_groups': len(expected),
            'test_sources_per_language': 1000, 'test_ledger_rows': summary['ledger_rows'],
            'independent_sample_unit': 'source ID within language; score rows are repeated measurements',
            'binoculars_included': False}


def build_bundles(metrics, ledger, *, required_sources=1000):
    """Each group is an aligned source x [human/AI score, predictions] array."""
    lookup = {tuple(row[c] for c in GROUP_COLUMNS): row for row in metrics.to_dict('records')}
    bundles, source_ids, audits = {}, {}, []
    for keys, frame in ledger.groupby(GROUP_COLUMNS, sort=True, dropna=False):
        row = lookup.get(keys)
        if row is None:
            raise ValueError(f'Unexpected ledger group: {keys}')
        if frame[['global_id', 'label']].isna().any().any() or frame.duplicated(['global_id', 'label']).any():
            raise ValueError(f'Missing or duplicate source/label keys: {keys}')
        human = frame[frame.label == 0].sort_values('global_id')
        ai = frame[frame.label == 1].sort_values('global_id')
        ids = human.global_id.to_numpy()
        if len(ids) != required_sources or not np.array_equal(ids, ai.global_id.to_numpy()):
            raise ValueError(f'Unpaired or unexpected test source count: {keys}')
        language = row['language']
        if language in source_ids and not np.array_equal(source_ids[language], ids):
            raise ValueError(f'Different source cohorts within language: {language}')
        source_ids[language] = ids
        scores = np.column_stack([human.calibrated_score, ai.calibrated_score]).astype(float)
        if not np.isfinite(scores).all():
            raise ValueError(f'Non-finite test scores: {keys}')
        predictions = np.column_stack([human.prediction, ai.prediction]).astype(float)
        threshold = float(row['threshold_at_5pct_fpr'])
        array = np.column_stack([scores, predictions, scores >= threshold])
        observed = [roc_auc_score(np.r_[np.zeros(len(ids)), np.ones(len(ids))], scores.T.ravel()),
                    *array[:, 2:].mean(axis=0)]
        stored = [row['test_calibrated_auroc'], row['realized_human_fpr_at_1pct'], row['ai_tpr_at_1pct_fpr'],
                  row['realized_human_fpr_at_5pct'], row['ai_tpr_at_5pct_fpr']]
        if not np.allclose(observed, stored, atol=1e-12, rtol=0):
            raise ValueError(f'Ledger and saved metrics disagree: {keys}')
        gid = group_id(row)
        bundles[gid] = array
        audits.append({**{c: row[c] for c in GROUP_COLUMNS}, 'group_id': gid,
                       'sources': len(ids), 'human_rows': len(human), 'ai_rows': len(ai),
                       'source_ids_sha256': canonical_hash(ids.tolist())})
    if len(bundles) != len(metrics):
        raise ValueError('Ledger is missing metric groups')
    return bundles, pd.DataFrame(audits)


def plan_comparisons(metrics):
    """Endpoint scale contrasts, all matched tuning/tasks, and mode sensitivities."""
    primary = metrics[metrics.scoring_mode == 'full_plain']
    comparisons = []

    def add_pairs(data, fixed, varying, left, right, family, scope='primary'):
        for _, frame in data.groupby(fixed, dropna=False, sort=True):
            a, b = frame[frame[varying] == left], frame[frame[varying] == right]
            if len(a) != 1 or len(b) != 1:
                raise ValueError(f'Expected unique paired configurations for {family}')
            a, b = a.iloc[0].to_dict(), b.iloc[0].to_dict()
            entry = {'family': family, 'scope': scope, 'language': a['language'],
                     'a_id': group_id(a), 'b_id': group_id(b),
                     **{f'a_{c}': a[c] for c in GROUP_COLUMNS if c != 'language'},
                     **{f'b_{c}': b[c] for c in GROUP_COLUMNS if c != 'language'}}
            entry['comparison_id'] = canonical_hash(entry)
            comparisons.append(entry)

    add_pairs(primary, ['language', 'condition', 'scorer_id'], 'generator_total_parameters_b',
              .5, 14., 'generator_size_14b_minus_05b')
    add_pairs(primary, ['language', 'generator_id', 'condition', 'scorer_tuning'], 'scorer_total_parameters_b',
              .5, 14., 'scorer_size_14b_minus_05b')
    add_pairs(primary, ['language', 'generator_id', 'condition', 'scorer_matched_pair_id'], 'scorer_tuning',
              'base', 'instruct', 'scorer_instruct_minus_base')
    continuation = primary[primary.condition != 'instruct_paraphrase']
    add_pairs(continuation, ['language', 'generator_matched_pair_id', 'scorer_id'], 'condition',
              CONDITIONS[0], CONDITIONS[1], 'instruct_prompted_minus_base_raw_continuation')
    instruct = primary[primary.generator_tuning == 'instruct']
    add_pairs(instruct, ['language', 'generator_id', 'scorer_id'], 'condition',
              CONDITIONS[1], CONDITIONS[2], 'paraphrase_minus_prompted_continuation')
    for mode in ('suffix_plain', 'context_aligned'):
        data = metrics[(metrics.condition != 'instruct_paraphrase') & metrics.scoring_mode.isin(['full_plain', mode])]
        add_pairs(data, ['language', 'generator_id', 'condition', 'scorer_id'], 'scoring_mode',
                  'full_plain', mode, f'{mode}_minus_full_plain', 'sensitivity')
    return comparisons


def _ranked(array):
    _, ranks = np.unique(array[:, :2], return_inverse=True)
    ranks = ranks.reshape(len(array), 2)
    return ranks[:, 0], ranks[:, 1], int(ranks.max()) + 1


def _weighted_auc(weights, ranks):
    human, ai, bins = ranks
    negative = np.bincount(human, weights=weights, minlength=bins)
    positive = np.bincount(ai, weights=weights, minlength=bins)
    return np.dot(positive, np.cumsum(negative) - .5 * negative) / float(weights.sum()) ** 2


def paired_bootstrap(a, b, replicates, seed):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 6:
        raise ValueError('Paired arrays must have the same source x 6 shape')
    if len(a) < 2 or replicates < 2:
        raise ValueError('At least two sources and two bootstrap replicates required')
    rng = np.random.default_rng(seed)
    ra, rb = _ranked(a), _ranked(b)
    prediction_difference = b[:, 2:] - a[:, 2:]
    draws = np.empty((replicates, 5))
    for i in range(replicates):
        weights = np.bincount(rng.choice(len(a), size=len(a), replace=True), minlength=len(a))
        draws[i, 0] = _weighted_auc(weights, rb) - _weighted_auc(weights, ra)
        draws[i, 1:] = weights @ prediction_difference / len(a)
    ones = np.ones(len(a))
    point = np.r_[_weighted_auc(ones, rb) - _weighted_auc(ones, ra), prediction_difference.mean(axis=0)]
    result = {'paired_sources': len(a)}
    for j, metric in enumerate(DELTA_METRICS):
        lo, hi = np.quantile(draws[:, j], [.025, .975])
        result.update({f'delta_{metric}': float(point[j]), f'delta_{metric}_ci_low': float(lo),
                       f'delta_{metric}_ci_high': float(hi)})
    # Exact paired binary tests, separately for each class and operating point.
    for j, metric in enumerate(DELTA_METRICS[1:]):
        ap, bp = a[:, j+2], b[:, j+2]
        up, down = int(((ap == 0) & (bp == 1)).sum()), int(((ap == 1) & (bp == 0)).sum())
        result[f'{metric}_discordant_up'] = up
        result[f'{metric}_discordant_down'] = down
        result[f'{metric}_mcnemar_p'] = float(binomtest(up, up+down, .5).pvalue) if up+down else 1.
    return result, draws


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid p-values')
    order = np.argsort(p)
    adjusted = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def adjust_tests(frame):
    frame = frame.copy()
    for metric in DELTA_METRICS[1:]:
        frame[f'{metric}_mcnemar_p_holm'] = np.nan
        for _, indices in frame.groupby('family').groups.items():
            frame.loc[indices, f'{metric}_mcnemar_p_holm'] = holm(frame.loc[indices, f'{metric}_mcnemar_p'])
    return frame


def language_interactions(plan, results, cache_dir):
    """Difference of paired size effects; languages resampled independently."""
    rows = []
    sizes = [c for c in plan if 'size_14b_minus_05b' in c['family']]
    by_signature = {}
    for c in sizes:
        signature = canonical_hash({k: v for k, v in c.items()
                                    if k not in ('language', 'a_id', 'b_id', 'comparison_id')})
        by_signature.setdefault(signature, {})[c['language']] = c
    for entries in by_signature.values():
        ref = entries['en']
        with np.load(cache_dir / f"{ref['comparison_id']}.npz") as saved:
            ref_draws = saved['draws']
        for language, c in entries.items():
            if language == 'en':
                continue
            with np.load(cache_dir / f"{c['comparison_id']}.npz") as saved:
                draws = saved['draws'] - ref_draws
            for i, metric in enumerate(DELTA_METRICS):
                lo, hi = np.quantile(draws[:, i], [.025, .975])
                rows.append({'family': c['family'], 'language': language, 'reference_language': 'en',
                             'comparison_id': c['comparison_id'], 'reference_comparison_id': ref['comparison_id'],
                             'metric': metric,
                             'difference_of_deltas': results[c['comparison_id']][f'delta_{metric}'] - results[ref['comparison_id']][f'delta_{metric}'],
                             'ci_low': lo, 'ci_high': hi,
                             'resampling': 'independent language cohorts; paired sources within each language'})
    return pd.DataFrame(rows)


def wilson(successes, n):
    successes, n = np.asarray(successes, float), np.asarray(n, float)
    z = 1.959963984540054
    p = successes/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    width = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return center-width, center+width


def risk_table(metrics):
    parts = []
    for target, suffix in [(.01, '1pct'), (.05, '5pct')]:
        out = metrics[GROUP_COLUMNS].copy()
        out['target_calibration_fpr'] = target
        out['test_fpr'] = metrics[f'realized_human_fpr_at_{suffix}']
        out['test_tpr'] = metrics[f'ai_tpr_at_{suffix}_fpr']
        out['false_positive_count'] = np.rint(out.test_fpr * metrics.n_human).astype(int)
        out['true_positive_count'] = np.rint(out.test_tpr * metrics.n_ai).astype(int)
        out['fpr_wilson_low'], out['fpr_wilson_high'] = wilson(out.false_positive_count, metrics.n_human)
        out['tpr_wilson_low'], out['tpr_wilson_high'] = wilson(out.true_positive_count, metrics.n_ai)
        out['test_minus_target_fpr'] = out.test_fpr - target
        out['target_below_test_fpr_interval'] = out.fpr_wilson_low > target
        out['interval_conditioning'] = 'fixed fitted calibration direction and threshold'
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def prevalence_scenarios(risk):
    parts = []
    for prevalence in [.01, .05, .10, .50]:
        out = risk[risk.scoring_mode == 'full_plain'].copy()
        positive = prevalence*out.test_tpr+(1-prevalence)*out.test_fpr
        negative = (1-prevalence)*(1-out.test_fpr)+prevalence*(1-out.test_tpr)
        out['assumed_ai_prevalence'] = prevalence
        out['projected_precision'] = np.divide(prevalence*out.test_tpr, positive, out=np.full(len(out), np.nan), where=positive.to_numpy() > 0)
        out['projected_npv'] = np.divide((1-prevalence)*(1-out.test_fpr), negative, out=np.full(len(out), np.nan), where=negative.to_numpy() > 0)
        out['expected_false_positives_per_10000'] = (1-prevalence)*out.test_fpr*10000
        out['scenario_only'] = True
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def scale_trends(metrics):
    rows = []
    primary = metrics[metrics.scoring_mode == 'full_plain']
    for role, fixed in [('generator', ['language', 'condition', 'scorer_id']),
                        ('scorer', ['language', 'generator_id', 'condition', 'scorer_tuning'])]:
        for keys, frame in primary.groupby(fixed, sort=True):
            frame = frame.sort_values(f'{role}_total_parameters_b')
            for metric in POINT_METRICS:
                values = frame[metric].to_numpy()
                rho = float(spearmanr(frame[f'{role}_total_parameters_b'], values).statistic) if np.ptp(values) else np.nan
                delta = np.diff(values)
                rows.append({**dict(zip(fixed, keys)), 'role': role, 'metric': metric,
                             'spearman_rho_descriptive': rho, 'nondecreasing': bool((delta >= -1e-12).all()),
                             'nonincreasing': bool((delta <= 1e-12).all()), 'scale_points': len(frame),
                             'endpoint_delta': values[-1]-values[0], 'smallest_adjacent_delta': delta.min(),
                             'largest_adjacent_delta': delta.max()})
    return pd.DataFrame(rows)


def error_agreement(ledger):
    """Within each generated text condition: no mixing tasks or modes."""
    rows, persistent = [], []
    data = ledger[ledger.scoring_mode == 'full_plain']
    for keys, frame in data.groupby(['language', 'generator_id', 'condition', 'label'], sort=True):
        matrix = frame.pivot(index='global_id', columns='scorer_id', values='prediction')
        label = keys[-1]
        errors = matrix.ne(label).astype(int)
        rates = errors.mean(axis=1)
        persistent.append(pd.DataFrame({'language': keys[0], 'generator_id': keys[1], 'condition': keys[2],
                                        'label': label, 'global_id': rates.index, 'error_fraction': rates.values,
                                        'scorers': len(matrix.columns), 'persistent_at_half': rates.values >= .5}))
        for a, b in itertools.combinations(matrix.columns, 2):
            ea, eb = errors[a].to_numpy(bool), errors[b].to_numpy(bool)
            union = (ea | eb).sum()
            rows.append({'language': keys[0], 'generator_id': keys[1], 'condition': keys[2], 'label': label,
                         'scorer_a': a, 'scorer_b': b, 'both_error': int((ea & eb).sum()),
                         'either_error': int(union), 'error_jaccard': float((ea & eb).sum()/union) if union else np.nan,
                         'prediction_agreement': float((ea == eb).mean()), 'sources': len(matrix)})
    return pd.DataFrame(rows), pd.concat(persistent, ignore_index=True)


def similarity_strata(ledger):
    ai = ledger[(ledger.label == 1) & (ledger.scoring_mode == 'full_plain')].copy()
    parts = []
    for feature, edges in [('source_generated_sequence_ratio', [-np.inf, .25, .5, .75, np.inf]),
                           ('generated_source_length_ratio', [-np.inf, .8, 1., 1.2, np.inf])]:
        ai['stratum'] = pd.cut(ai[feature], edges, include_lowest=True).astype(str)
        table = ai.groupby(['language', 'generator_id', 'condition', 'scorer_id', 'stratum']).agg(
            ai_rows=('prediction', 'size'), ai_tpr=('prediction', 'mean'), feature_mean=(feature, 'mean')).reset_index()
        table['feature'] = feature
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def fixed_calibrator_transfer(metrics, ledger, run_dir):
    """Freeze 0.5B Base calibration per scorer/language; evaluate held generators."""
    primary = metrics[metrics.scoring_mode == 'full_plain']
    out = []
    for scorer in sorted(primary.scorer_id.unique()):
        path = run_dir/'scores'/f'qwen25_05b_base__base_raw_continuation__by__{scorer}.parquet'
        data = pd.read_parquet(path, columns=['global_id', 'language', 'split', 'label', 'scoring_mode', 'fdg_discrepancy'])
        for language in LANGUAGES:
            cal = data[(data.language == language) & (data.split == 'calibration') & (data.scoring_mode == 'full_plain')]
            if len(cal) != 2000 or cal.duplicated(['global_id', 'label']).any():
                raise ValueError('Incomplete transfer calibration source')
            fit = fit_calibration_thresholds(cal, .99, [.01, .05])
            selected = ledger[(ledger.language == language) & (ledger.scorer_id == scorer) & (ledger.scoring_mode == 'full_plain')]
            if set(cal.global_id) & set(selected.global_id):
                raise ValueError('Calibration/test leakage in transfer analysis')
            for keys, frame in selected.groupby(['generator_id', 'condition']):
                scores = fit['orientation'] * frame.fdg_discrepancy.to_numpy(float)
                labels = frame.label.to_numpy(int)
                for threshold in fit['thresholds']:
                    pred = scores >= threshold['threshold']
                    human, ai = labels == 0, labels == 1
                    base = primary[(primary.language == language) & (primary.scorer_id == scorer) &
                                   (primary.generator_id == keys[0]) & (primary.condition == keys[1])].iloc[0]
                    suffix = '1pct' if threshold['target_fpr'] == .01 else '5pct'
                    out.append({'language': language, 'scorer_id': scorer, 'generator_id': keys[0], 'condition': keys[1],
                                'calibration_generator': 'qwen25_05b_base', 'calibration_condition': CONDITIONS[0],
                                'held_generator': keys[0] != 'qwen25_05b_base',
                                'direction': fit['orientation'], 'threshold': threshold['threshold'],
                                'target_fpr': threshold['target_fpr'], 'test_fixed_direction_auroc': roc_auc_score(labels, scores),
                                'test_fpr': float(pred[human].mean()), 'test_tpr': float(pred[ai].mean()),
                                'source_calibrated_test_tpr': base[f'ai_tpr_at_{suffix}_fpr'],
                                'delta_tpr_vs_source_calibrated': float(pred[ai].mean())-base[f'ai_tpr_at_{suffix}_fpr'],
                                'threshold_source': '0.5B Base calibration only; test not used for selection'})
    return pd.DataFrame(out)
