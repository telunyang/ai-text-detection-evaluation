"""Post hoc diagnostics of saved scores only; no model loading or inference.

Run with --config revision_analysis_config.json. Requires numpy, pandas,
pyarrow and matplotlib in the active Python environment. Calibration and test
source IDs are checked for disjointness; every bootstrap resamples sources.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def ranks(scores):
    _, index = np.unique(scores, return_inverse=True)
    index = index.reshape(scores.shape)
    return index[:, 0], index[:, 1], int(index.max()) + 1


def weighted_auc(weights, ranked):
    human, ai, bins = ranked
    neg = np.bincount(human, weights=weights, minlength=bins)
    pos = np.bincount(ai, weights=weights, minlength=bins)
    return float(pos @ (np.cumsum(neg) - neg / 2) / weights.sum() ** 2)


def auc(human, ai):
    human = np.sort(np.asarray(human))
    return float(np.mean((np.searchsorted(human, ai, side='left') +
                          np.searchsorted(human, ai, side='right')) / 2) / len(human))


def fit(human, generated, targets):
    direction = -1 if auc(human, generated) < .5 else 1
    values = np.sort(direction * human)
    thresholds = {target: float(np.nextafter(values[len(values) - int(np.floor(target * len(values))) - 1], np.inf))
                  for target in targets}
    assert all(np.mean(direction * human >= t) <= p + 1e-12 for p, t in thresholds.items())
    return direction, thresholds


def save(frame, out, name):
    frame.to_csv(out / f'{name}.csv', index=False)


def main(config):
    run, out = ROOT / config['run_dir'], ROOT / config['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    cols = ['global_id', 'language', 'generator_id', 'condition', 'scorer_id', 'label',
            'fdg_discrepancy', 'calibrated_score', 'prediction', 'orientation', 'threshold',
            'fdg_raw_gap', 'fdg_denom', 'token_count_used', 'source_generated_sequence_ratio',
            'source_generated_char4_jaccard', 'generated_source_length_ratio', 'generated_char_count']
    ledger_path = run / 'evaluation/error_ledger.parquet'
    ledger = pd.read_parquet(ledger_path, columns=cols,
                             filters=[('scoring_mode', '=', 'full_plain')])
    metrics = pd.read_csv(run / 'evaluation/metrics.csv')
    metrics = metrics[metrics.scoring_mode == 'full_plain']
    assert len(ledger) == 1_500_000
    assert np.allclose(ledger.fdg_discrepancy, ledger.fdg_raw_gap / ledger.fdg_denom, rtol=2e-6, atol=1e-7)
    groups = {}
    for key, frame in ledger.groupby(['language', 'condition', 'generator_id', 'scorer_id'], sort=True):
        human = frame[frame.label == 0].sort_values('global_id')
        ai = frame[frame.label == 1].sort_values('global_id')
        assert len(human) == 1000 and np.array_equal(human.global_id.values, ai.global_id.values)
        scores = np.column_stack([human.calibrated_score, ai.calibrated_score])
        m = metrics[(metrics.language == key[0]) & (metrics.condition == key[1]) &
                    (metrics.generator_id == key[2]) & (metrics.scorer_id == key[3])].iloc[0]
        assert abs(auc(scores[:, 0], scores[:, 1]) - m.test_calibrated_auroc) < 1e-12
        groups[key] = (human, ai, scores)
    print('Verified all 750 full-text groups against saved AUROCs.', flush=True)

    # One set of source weights per language is shared by every contrast.
    rows = []
    for li, language in enumerate(config['languages']):
        rng = np.random.default_rng(config['seed'] + li)
        weights = np.array([np.bincount(rng.integers(1000, size=1000), minlength=1000)
                            for _ in range(config['bootstrap_replicates'])], dtype=np.int16)
        for condition, tuning in itertools.product(config['conditions'], ['base', 'it']):
            gen_type = 'base' if condition == config['conditions'][0] else 'it'
            keys = [(language, condition, f'qwen25_{g}_{gen_type}', f'qwen25_{s}_{tuning}')
                    for s in ['05b', '14b'] for g in ['05b', '14b']]
            arrays = [groups[key][2] for key in keys]
            ids = [groups[key][0].global_id.to_list() for key in keys]
            assert all(x == ids[0] for x in ids)
            ranked = [ranks(a) for a in arrays]
            points = np.array([weighted_auc(np.ones(1000), r) for r in ranked])
            draws = np.array([[weighted_auc(w, r) for r in ranked] for w in weights])
            effects = np.column_stack([draws[:, 1]-draws[:, 0], draws[:, 3]-draws[:, 2],
                                       draws[:, 3]-draws[:, 2]-draws[:, 1]+draws[:, 0]])
            point = [points[1]-points[0], points[3]-points[2], points[3]-points[2]-points[1]+points[0]]
            row = dict(language=language, condition=condition, scorer_tuning=tuning, sources=1000)
            for j, name in enumerate(['delta_small', 'delta_large', 'interaction']):
                low, high = np.quantile(effects[:, j], [.025, .975])
                row.update({name: point[j], name+'_low': low, name+'_high': high})
            rows.append(row)
        print(f'Interaction bootstrap completed: {language}', flush=True)
    interactions = pd.DataFrame(rows)
    save(interactions, out, 'interaction_estimates')

    # All endpoint cells and both classes, using raw as well as oriented values.
    diagnostics, correlations = [], []
    for language in config['languages']:
        for generator in ['qwen25_05b_base', 'qwen25_14b_base']:
            for scorer in ['qwen25_05b_base', 'qwen25_14b_base']:
                human, ai, scores = groups[(language, config['conditions'][0], generator, scorer)]
                for label, frame in [('human', human), ('AI', ai)]:
                    row = dict(language=language, generator_id=generator, scorer_id=scorer, label=label)
                    for col in ['fdg_discrepancy', 'calibrated_score', 'fdg_raw_gap', 'fdg_denom', 'token_count_used']:
                        q = frame[col].quantile([.25, .5, .75])
                        for suffix, val in zip(['q25', 'median', 'q75'], q):
                            row[col+'_'+suffix] = val
                    row['orientation'] = frame.orientation.iloc[0]
                    row['median_separation'] = float(np.median(scores[:, 1])-np.median(scores[:, 0]))
                    row['rank_biserial'] = 2*auc(scores[:, 0], scores[:, 1])-1
                    diagnostics.append(row)
            for label in [0, 1]:
                small = groups[(language, config['conditions'][0], generator, 'qwen25_05b_base')][label]
                large = groups[(language, config['conditions'][0], generator, 'qwen25_14b_base')][label]
                correlations.append(dict(language=language, generator_id=generator, label=label,
                    spearman=float(np.corrcoef(small.calibrated_score.rank().to_numpy(),
                                               large.calibrated_score.rank().to_numpy())[0, 1])))
    save(pd.DataFrame(diagnostics), out, 'score_components')
    save(pd.DataFrame(correlations), out, 'scorer_rank_correlations')

    # Common observed feature vector per generated text, independent of scorer.
    ai = ledger[ledger.label == 1]
    features = ['source_generated_sequence_ratio', 'source_generated_char4_jaccard',
                'generated_source_length_ratio', 'generated_char_count']
    text_keys = ['language', 'condition', 'generator_id', 'global_id']
    assert ai.groupby(text_keys)[features].nunique().max().max() == 1
    texts = ai.groupby(text_keys).agg(
        misses=('prediction', lambda v: int((v == 0).sum())),
        **{col: (col, 'first') for col in features}).reset_index()
    para = texts[texts.condition == 'instruct_paraphrase'].copy()
    character = []
    for language, frame in para.groupby('language'):
        for definition, select in [('all_ten_miss', frame.misses == 10),
                                   ('at_least_one_flags', frame.misses < 10)]:
            part = frame[select]
            character.append(dict(language=language, error_group=definition, records=len(part),
                                   **{col+'_median': part[col].median() for col in features}))
    save(pd.DataFrame(character), out, 'paraphrase_error_features')
    strata = []
    for feature, edges in [('source_generated_sequence_ratio', config['lexical_edges']),
                           ('generated_source_length_ratio', config['length_edges'])]:
        para['stratum'] = pd.cut(para[feature], edges, include_lowest=True, right=False).astype(str)
        for keys, frame in para.groupby(['language', 'generator_id', 'stratum'], sort=True):
            strata.append(dict(language=keys[0], generator_id=keys[1], feature=feature, stratum=keys[2],
                records=len(frame), all_ten_miss_rate=float((frame.misses == 10).mean()),
                half_miss_rate=float((frame.misses >= 5).mean())))
    save(pd.DataFrame(strata), out, 'paraphrase_error_strata')
    associations = []
    for keys, frame in para.groupby(['language', 'generator_id']):
        for feature in features:
            associations.append(dict(language=keys[0], generator_id=keys[1], feature=feature,
                spearman=float(np.corrcoef(frame[feature].rank().to_numpy(), frame.misses.rank().to_numpy())[0, 1])))
    save(pd.DataFrame(associations), out, 'paraphrase_feature_associations')
    dependence = []
    for key, frame in ai.groupby(['language', 'condition', 'generator_id']):
        matrix = frame.pivot(index='global_id', columns='scorer_id', values='prediction').eq(0).astype(float)
        for a, b in itertools.combinations(matrix.columns, 2):
            pa, pb = matrix[a].mean(), matrix[b].mean()
            joint = float((matrix[a]*matrix[b]).mean())
            variance = pa*(1-pa)*pb*(1-pb)
            dependence.append(dict(language=key[0], condition=key[1], generator_id=key[2],
                scorer_a=a, scorer_b=b, error_a=pa, error_b=pb, joint_error=joint,
                expected_independent=pa*pb, excess_joint=joint-pa*pb,
                phi=(joint-pa*pb)/np.sqrt(variance) if variance > 0 else np.nan))
    save(pd.DataFrame(dependence), out, 'error_dependence')
    print('Score components and shared-error diagnostics completed.', flush=True)

    # Mixed calibration: human source once, each of the 15 AI configurations once.
    # Unequal class counts do not change AUROC or the human empirical tail rule.
    pooled = []
    cal_cols = ['global_id', 'language', 'split', 'label', 'fdg_discrepancy']
    for scorer in sorted(metrics.scorer_id.unique()):
        parts = [pd.read_parquet(path, columns=cal_cols,
                    filters=[('scoring_mode', '=', 'full_plain'), ('split', '=', 'calibration')])
                 for path in sorted((run/'scores').glob(f'*__by__{scorer}.parquet'))]
        assert len(parts) == 15
        cal = pd.concat(parts, ignore_index=True)
        for language in config['languages']:
            source = cal[cal.language == language]
            h = source[source.label == 0].copy()
            assert h.groupby('global_id').fdg_discrepancy.nunique().max() == 1
            h = h.drop_duplicates('global_id')
            g = source[source.label == 1]
            assert len(h) == 1000 and len(g) == 15000
            direction, thresholds = fit(h.fdg_discrepancy.values, g.fdg_discrepancy.values, config['targets'])
            for key, (human, generated, _) in groups.items():
                if key[0] != language or key[3] != scorer:
                    continue
                assert not set(source.global_id) & set(human.global_id)
                hs, gs = direction*human.fdg_discrepancy.values, direction*generated.fdg_discrepancy.values
                m = metrics[(metrics.language == language) & (metrics.scorer_id == scorer) &
                            (metrics.generator_id == key[2]) & (metrics.condition == key[1])].iloc[0]
                for target, threshold in thresholds.items():
                    suffix = '1pct' if target == .01 else '5pct'
                    tpr = float(np.mean(gs >= threshold))
                    pooled.append(dict(language=language, scorer_id=scorer, generator_id=key[2], condition=key[1],
                        calibration_human=1000, calibration_ai=15000, orientation=direction,
                        threshold=threshold, target_fpr=target, test_auroc=auc(hs, gs),
                        test_fpr=float(np.mean(hs >= threshold)), test_tpr=tpr,
                        delta_auroc=auc(hs, gs)-m.test_calibrated_auroc,
                        delta_tpr=tpr-m[f'ai_tpr_at_{suffix}_fpr']))
        print(f'Pooled calibration completed: {scorer}', flush=True)
    save(pd.DataFrame(pooled), out, 'pooled_calibration')
    transfer = pd.read_csv(run/'paper/fdg/tables/fixed_calibrator_transfer.csv')
    summary = []
    for language in config['languages']:
        for kind, frame in [('fixed', transfer[transfer.held_generator]), ('pooled', pd.DataFrame(pooled))]:
            frame = frame[(frame.language == language) & (frame.target_fpr == .01)].copy()
            delta = 'delta_tpr' if kind == 'pooled' else 'delta_tpr_vs_source_calibrated'
            au = 'test_auroc' if kind == 'pooled' else 'test_fixed_direction_auroc'
            worst = frame.loc[frame[delta].idxmin()]
            summary.append(dict(language=language, calibrator=kind, configurations=len(frame),
                mean_auroc=frame[au].mean(), mean_tpr=frame.test_tpr.mean(),
                fpr_min=frame.test_fpr.min(), fpr_max=frame.test_fpr.max(),
                mean_delta_tpr=frame[delta].mean(), worst_delta_tpr=worst[delta],
                worst_scorer=worst.scorer_id, worst_generator=worst.generator_id, worst_condition=worst.condition))
    save(pd.DataFrame(summary), out, 'calibration_summary')

    cohort = pd.read_parquet(run/'cohorts/local/cohort_manifest.parquet')
    cohort_rows = []
    cohort['selection_group'] = np.where(cohort.selected, 'selected',
        np.where(cohort.complete_required_matrix, 'eligible_reserve', 'incomplete_generation'))
    for keys, frame in cohort.groupby(['language', 'split', 'selection_group']):
        cohort_rows.append(dict(language=keys[0], split=keys[1], selection_group=keys[2], records=len(frame),
            original_tokens_median=frame.original_token_count.median(),
            passage_tokens_median=frame.token_count.median(), truncated_fraction=frame.was_truncated.mean(),
            quality_score_median=frame.source_quality_score.median(),
            distinct_source_urls=frame.source_url.nunique()))
    save(pd.DataFrame(cohort_rows), out, 'cohort_selection_audit')

    # Reproducible diagnostic plots and the plotted points as editable CSVs.
    plt.rcParams.update({'font.family': config['font'], 'font.size': 10, 'svg.fonttype': 'none'})
    labels = dict(zip(config['languages'], ['English', 'Japanese', 'Korean', 'Simplified Chinese', 'Traditional Chinese']))
    ecdf_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(5.82, 3.05))
    for ax, scorer in zip(axes, ['qwen25_05b_base', 'qwen25_14b_base']):
        human = groups[('en', config['conditions'][0], 'qwen25_05b_base', scorer)][0]
        for values, title, color, line in [(human.calibrated_score, 'Source passages', 'black', ':'),
            (groups[('en', config['conditions'][0], 'qwen25_05b_base', scorer)][1].calibrated_score, '0.5B generator', '#0072B2', '-'),
            (groups[('en', config['conditions'][0], 'qwen25_14b_base', scorer)][1].calibrated_score, '14B generator', '#D55E00', '--')]:
            ax.plot(np.sort(values), np.arange(1, 1001)/1000, label=title, color=color, linestyle=line)
            ecdf_rows.extend(dict(scorer_id=scorer, text_group=title, oriented_score=x, cumulative=p)
                             for x, p in zip(np.sort(values), np.arange(1, 1001)/1000))
        ax.set(xlabel='Oriented discrepancy', ylabel='Cumulative proportion', title=scorer.replace('qwen25_', '').replace('_base', ' Base scorer').replace('05b', '0.5B').replace('14b', '14B'))
        ax.spines[['top', 'right']].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, .12, 1, 1])
    for ext in ['png', 'svg']:
        fig.savefig(out/f'score_ecdf.{ext}', dpi=config['figure_dpi'])
    plt.close(fig)
    save(pd.DataFrame(ecdf_rows), out, 'score_ecdf_data')
    roc_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(5.82, 3.05))
    for language, color in [('ja', '#0072B2'), ('zh_tw', '#D55E00')]:
        human, generated, scores = groups[(language, config['conditions'][0], config['roc_generator'], config['roc_scorer'])]
        thresholds = np.r_[np.inf, np.unique(scores)[::-1], -np.inf]
        fpr = np.array([(scores[:, 0] >= t).mean() for t in thresholds])
        tpr = np.array([(scores[:, 1] >= t).mean() for t in thresholds])
        for ax in axes:
            ax.step(fpr, tpr, where='post', color=color, label=labels[language])
        th = float(human.threshold.iloc[0])
        for ax in axes:
            ax.plot((scores[:, 0] >= th).mean(), (scores[:, 1] >= th).mean(), 'o', color=color, markersize=5)
        roc_rows.extend(dict(language=language, threshold=t, test_fpr=f, test_tpr=r)
                        for t, f, r in zip(thresholds, fpr, tpr))
    for ax, limit in zip(axes, [1, .05]):
        ax.set(xlim=(0, limit), ylim=(0, 1.02), xlabel='Test false positive rate', ylabel='Test true positive rate')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_title('Full ROC'); axes[1].set_title('Low false positive region')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, .10, 1, 1])
    for ext in ['png', 'svg']:
        fig.savefig(out/f'low_fpr_roc.{ext}', dpi=config['figure_dpi'])
    plt.close(fig)
    save(pd.DataFrame(roc_rows), out, 'low_fpr_roc_data')
    manifest = dict(config=config, score_groups_verified=len(groups), ledger_sha256=hashlib.sha256(ledger_path.read_bytes()).hexdigest(),
                    calibration_test_disjoint=True, score_component_identity_verified=True,
                    inference_performed=False, analysis_status='post hoc exploratory additions',
                    outputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.csv'))})
    (out/'analysis_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('revision_analysis_config.json'))
    args = parser.parse_args()
    main(json.loads(args.config.read_text(encoding='utf-8')))
