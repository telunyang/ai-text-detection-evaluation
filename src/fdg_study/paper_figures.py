"""Publication figure drafts and a data-linked Chinese paper-analysis report."""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paper_analysis import CONDITIONS, LANGUAGES
from .artifacts import file_descriptor

COLORS = ['#2563a6', '#d27426', '#40865d']


def _save(fig, root, name):
    fig.savefig(root/f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(root/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)


def make_figures(metrics, paired, risk, tables, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    primary = metrics[metrics.scoring_mode == 'full_plain']
    fig, axes = plt.subplots(3, 5, figsize=(20, 10), constrained_layout=True)
    for i, condition in enumerate(CONDITIONS):
        for j, language in enumerate(LANGUAGES):
            ax = axes[i, j]
            data = primary[(primary.condition == condition) & (primary.language == language)]
            wide = data.pivot(index='generator_total_parameters_b', columns='scorer_id', values='test_calibrated_auroc')
            order = data[['scorer_id', 'scorer_total_parameters_b', 'scorer_tuning']].drop_duplicates().sort_values(['scorer_total_parameters_b', 'scorer_tuning']).scorer_id
            wide = wide.reindex(columns=order).sort_index()
            im = ax.imshow(wide, vmin=0, vmax=1, aspect='auto', cmap='viridis')
            ax.set_xticks(range(len(wide.columns)), [s.replace('qwen25_', '') for s in wide.columns], rotation=90)
            ax.set_yticks(range(len(wide.index)), wide.index)
            ax.set_title(f'{language} | {condition.replace("instruct_", "")}')
            if j == 0:
                ax.set_ylabel('Generator parameters (B)')
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Calibrated test AUROC', shrink=.7)
    _save(fig, output, '01_generator_scorer_heatmaps')

    fig, axes = plt.subplots(3, 5, figsize=(19, 10), sharex=True, sharey=True, constrained_layout=True)
    selected = ['qwen25_05b_base', 'qwen25_14b_base', 'qwen25_05b_it', 'qwen25_14b_it']
    for i, condition in enumerate(CONDITIONS):
        for j, language in enumerate(LANGUAGES):
            ax = axes[i, j]
            for scorer in selected:
                frame = primary[(primary.condition == condition) & (primary.language == language) & (primary.scorer_id == scorer)].sort_values('generator_total_parameters_b')
                ax.plot(frame.generator_total_parameters_b, frame.test_calibrated_auroc, marker='o', label=scorer.replace('qwen25_', ''))
            ax.set_xscale('log'); ax.set_ylim(0, 1.02); ax.set_title(f'{language} | {condition.replace("instruct_", "")}')
            if j == 0: ax.set_ylabel('Test AUROC')
            if i == 2: ax.set_xlabel('Generator parameters (B)')
    axes[0, 0].legend(fontsize=7)
    _save(fig, output, '02_generator_curves_fixed_scorer')

    fig, axes = plt.subplots(1, 5, figsize=(19, 4), sharey=True, constrained_layout=True)
    for ax, language in zip(axes, LANGUAGES):
        for c, condition in enumerate(CONDITIONS):
            for tuning, style in [('base', '-'), ('instruct', '--')]:
                frame = primary[(primary.language == language) & (primary.condition == condition) & (primary.scorer_tuning == tuning)]
                mean = frame.groupby('scorer_total_parameters_b').ai_tpr_at_1pct_fpr.mean()
                ax.plot(mean.index, mean.values, style, color=COLORS[c], marker='o', label=f'{condition}: {tuning}')
        ax.set_xscale('log'); ax.set_ylim(0, 1.02); ax.set_title(language); ax.set_xlabel('Scorer parameters (B)')
    axes[0].set_ylabel('Macro test TPR, calibration target FPR=1%')
    axes[-1].legend(bbox_to_anchor=(1.05, 1), fontsize=6)
    _save(fig, output, '03_scorer_curves_macro_generator_sizes')

    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True, constrained_layout=True)
    for ax, language in zip(axes, LANGUAGES):
        for c, condition in enumerate(CONDITIONS):
            f = risk[(risk.language == language) & (risk.condition == condition) & (risk.scoring_mode == 'full_plain') & (risk.target_calibration_fpr == .01)]
            ax.scatter(f.test_fpr, f.test_tpr, s=12, alpha=.5, color=COLORS[c], label=condition)
        ax.axvline(.01, color='black', linestyle=':'); ax.set_title(language); ax.set_xlabel('Realized test FPR'); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel('Test TPR'); axes[-1].legend(bbox_to_anchor=(1.02, 1), fontsize=7)
    _save(fig, output, '04_low_fpr_operating_points')

    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    orientation = primary.assign(flipped=primary.orientation < 0).groupby(['language', 'condition']).flipped.mean().unstack()
    orientation.plot.bar(ax=ax, color=COLORS, rot=0)
    ax.set_ylabel('Fraction of groups flipped on calibration'); ax.set_ylim(0, 1); ax.legend(fontsize=7)
    _save(fig, output, '05_orientation_flips')

    selection = paired[(paired.family == 'generator_size_14b_minus_05b') & (paired.a_scorer_id == 'qwen25_14b_base')]
    selection = selection.sort_values(['a_condition', 'language'])
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    y = np.arange(len(selection))
    center = selection.delta_auroc.to_numpy()
    # Percentile intervals need not contain the point estimate; draw segments directly.
    ax.hlines(y, selection.delta_auroc_ci_low, selection.delta_auroc_ci_high, color='#2563a6')
    ax.plot(center, y, 'o', color='#2563a6'); ax.axvline(0, color='black', linestyle=':')
    ax.set_yticks(y, selection.language+' | '+selection.a_condition)
    ax.set_xlabel('AUROC difference: 14B minus 0.5B generator; fixed 14B Base scorer')
    ax.set_title('Source-paired marginal 95% bootstrap intervals')
    _save(fig, output, '06_generator_endpoint_paired_intervals')

    agreement = pd.read_csv(tables/'scorer_error_agreement.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for label, ax in enumerate(axes):
        avg = agreement[agreement.label == label].groupby(['scorer_a', 'scorer_b']).error_jaccard.mean().unstack()
        models = sorted(set(agreement.scorer_a) | set(agreement.scorer_b), key=lambda s: (float(s.split('_')[1].replace('05b', '.5').replace('15b', '1.5').replace('b', '')), s))
        matrix = avg.reindex(index=models, columns=models)
        matrix = matrix.combine_first(matrix.T)
        np.fill_diagonal(matrix.values, 1.)
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap='magma')
        ax.set_xticks(range(len(models)), [s.replace('qwen25_', '') for s in models], rotation=90)
        ax.set_yticks(range(len(models)), [s.replace('qwen25_', '') for s in models])
        ax.set_title('Human FP' if label == 0 else 'AI FN')
    fig.colorbar(im, ax=axes.tolist(), label='Macro error Jaccard; empty unions excluded', shrink=.8)
    _save(fig, output, '07_error_overlap_macro')

    scenarios = pd.read_csv(tables/'prevalence_scenarios.csv')
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True, constrained_layout=True)
    for ax, language in zip(axes, LANGUAGES):
        for c, condition in enumerate(CONDITIONS):
            f = scenarios[(scenarios.language == language) & (scenarios.condition == condition) & (scenarios.target_calibration_fpr == .01)]
            mean = f.groupby('assumed_ai_prevalence').projected_precision.mean()
            ax.plot(mean.index, mean, marker='o', color=COLORS[c], label=condition)
        ax.set_title(language); ax.set_xlabel('Assumed AI prevalence'); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel('Macro projected precision (scenario only)')
    axes[-1].legend(bbox_to_anchor=(1.02, 1), fontsize=7)
    _save(fig, output, '08_prevalence_scenarios')

    transfer = pd.read_csv(tables/'fixed_calibrator_transfer.csv')
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True, constrained_layout=True)
    for ax, language in zip(axes, LANGUAGES):
        f = transfer[(transfer.language == language) & (transfer.target_fpr == .01) & transfer.held_generator]
        for c, condition in enumerate(CONDITIONS):
            selected = f[f.condition == condition]
            x = selected.source_calibrated_test_tpr
            ax.scatter(x, selected.test_tpr, color=COLORS[c], s=12, alpha=.5, label=condition)
        ax.plot([0, 1], [0, 1], ':', color='black'); ax.set_title(language); ax.set_xlabel('Source-calibrated test TPR')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel('Fixed 0.5B Base calibrator test TPR')
    axes[-1].legend(bbox_to_anchor=(1.02, 1), fontsize=7)
    _save(fig, output, '09_fixed_calibrator_transfer')
    (output/'figure_manifest.json').write_text(json.dumps({
        'code': file_descriptor(Path(__file__)),
        'figures': [file_descriptor(f) for f in sorted(output.glob('*.pdf'))],
        'auroc_color_scale': [0, 1],
        'note': 'Calibration-selected orientation may yield test AUROC below 0.5; full scale retained',
    }, indent=2), encoding='utf-8')


def _markdown_table(frame):
    columns = list(frame.columns)
    rows = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    for row in frame.itertuples(index=False, name=None):
        rows.append('| '+' | '.join(f'{v:.4f}' if isinstance(v, (float, np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(rows)


def write_report(output, metrics, paired, audit, settings):
    primary = metrics[metrics.scoring_mode == 'full_plain']
    summary = primary.groupby(['language', 'condition'])[['test_calibrated_auroc', 'ai_tpr_at_1pct_fpr', 'realized_human_fpr_at_1pct']].mean().reset_index()
    families = paired.groupby(['family', 'scope']).size().rename('comparisons').reset_index()
    text = f'''# Qwen2.5 多語 Fast-DetectGPT 論文分析結果

本報告使用既有 finalized 評分與 calibration/test 結果，不包含 Binoculars。
10 個 checkpoints、15 份生成條件、150 個評分工作、{audit['metric_groups']} 個評估分組。
語言／書寫系統：英文、日文、韓文、簡中、繁中；規模：0.5B、1.5B、3B、7B、14B。
原評估每組保留 5,000 次 bootstrap；新增配對差值使用 {settings['bootstrap_replicates']} 次。
本分析方案是在既有評分完成後制定，未預註冊；primary 是本次分析的主要模式，並非預註冊主假設。

## 1. 完整性與方法

- 完整性：`integrity_audit.json`；逐組來源配對：`tables/source_pairing_audit.csv`。
- 同語言所有配置使用相同 test sources；每組 1,000 個 sources，每個 source 有人類／AI 各一列。
- 350 萬個 test 評分列是重複測量，不能視為 350 萬個獨立樣本。
- 主要模式為 full_plain。其他模式僅在續寫下比較；context_aligned 需要已知上下文。
- 指標差值固定採 B−A；區間同步抽樣兩個配置的 source IDs，並固定 calibration 方向與門檻。
- 95% percentile 區間是逐項（marginal）區間，未經多重比較校正，不等於整族顯著性判定。
- 二元結果另提供 exact McNemar p，按比較 family 及 endpoint 做 Holm 校正。
- 不提供以 bootstrap 符號比例冒充虛無假設 p 的檢定；AUROC 差值以估計值及區間呈現。
- 區間不含重新校準的不確定性；跨語言沒有翻譯配對，語言間分別抽樣。

## 2. 描述性總覽（不能代替分組或配對推論）

下表每列是該語言與生成條件下，五個 generator 規模 × 十個 scorers 的等權平均。
平均值有共同來源及模型依賴，不附上把配置當獨立樣本算出的 CI。

{_markdown_table(summary)}

## 3. 論文研究問題與產物

| 面向 | 主要資料／圖 | 可回答的問題與限制 |
|---|---|---|
| Generator 規模 | generator_curves_fixed_scorer.csv；圖 01、02、06 | 固定 scorer 的規模關聯；不以 self 曲線歸因生成端 |
| Scorer 規模 | scorer_curves_fixed_generator.csv；圖 03 | 相同生成資料的評分端效益；圖 03 是跨 generator 規模描述性平均 |
| 規模非單調性 | scale_trends_descriptive.csv | 五個規模點的 rho、相鄰變化；不把五個 checkpoints 當大量獨立樣本 |
| Base/Instruct scorer | scorer_instruct_minus_base.csv | 同規模同文本的調校配置差值 |
| Base/Instruct 生成 | instruct_prompted_minus_base_raw_continuation.csv | 同規模配置差異，同時含提示／生成程序差異，不能解釋為純 tuning 因果效果 |
| 改寫／續寫 | paraphrase_minus_prompted_continuation.csv | 同 Instruct generator／scorer 的生成方式差異 |
| 語言與規模交互 | language_scale_interactions.csv | 每個語言相對英文的規模差值之差，語言內配對、語言間獨立抽樣 |
| 評分資訊與文本範圍 | suffix_plain_minus_full_plain.csv、context_aligned_minus_full_plain.csv | 配對的評分模式敏感度；不得視作相同資訊條件 |
| 低 FPR 與誤判 | operating_point_risk.csv；圖 04 | calibration 目標與 test 實際 FPR/TPR；Wilson 區間條件於固定門檻 |
| 分數方向穩定性 | orientation_diagnostics.csv；圖 05 | 方向翻轉比例與 raw/calibrated AUROC，不事後用 test 選方向 |
| 模型共同盲點 | scorer_error_agreement.csv、source_error_persistence.csv；圖 07 | 同語言／生成條件內的 FP/FN 重疊，不將跨條件重複文本當獨立案例 |
| 相似度與長度 | similarity_length_strata.csv | 預先固定區間的探索性分層，非原因證明 |
| 實務盛行率情境 | prevalence_scenarios.csv；圖 08 | 假設 1%、5%、10%、50% AI 比例時的 precision；非實測部署效果 |
| 固定校準來源轉移 | fixed_calibrator_transfer.csv；圖 09 | 僅用 0.5B Base calibration 決定方向及 1%/5% 門檻，套用其餘 generator test |

固定校準來源轉移是探索性補充。不得使用 test 表現改選校準來源；它仍然限於同家族與本批來源分布，
不是跨家族或所有未知來源泛化的證明。該表呈現點估計，不含轉移差值的 bootstrap CI。

## 4. 配對比較計畫

{_markdown_table(families)}

完整計畫：`tables/comparison_plan.csv`；所有差值、區間、discordance 及校正檢定：`tables/paired_comparisons.csv`。
跨語言差值之差屬探索性，區間也未做多重校正；不得只比較「某語言顯著／另一語言不顯著」。
規模主對照固定為 14B−0.5B；其他規模點的曲線及單調性保留描述性資料，避免全面兩兩檢定。

## 5. 可撰寫的貢獻與限制

結果章可按「生成端／評分端規模→語言及生成方式→低誤判率限制→共同錯誤與轉移」展開。
是否支持規模改善、平臺、反轉或方法失效，應以實際表格為準；不能預設效應方向。
期刊素材的價值來自相互連貫的研究問題，而非比較數量。建議將評分模式、盛行率與部分分層放補充資料。

範圍限定於 Qwen2.5 0.5B–14B、HPLT 網頁來源及目前生成程序；AI 偵測不等於內容真假或學術不端判定。
共同成功 cohort 反映能滿足生成與長度條件的來源，應說明可能的選擇限制。
1.5% 生成失敗率政策是後來採用的調整，與偵測人類 FPR 不同，方法章需揭露。
沒有 Base 改寫，設計不是 tuning × task 的完整交叉；Base/Instruct 生成比較也含提示差異。
不宣稱小模型等效、不把規模關聯當純因果、不把多語差異直接解釋成族群公平性。
本報告不提供端到端生成成本或真實部署成本效益結論。

## 6. 寫作與重現

- 圖表為可用於論文整理的初稿，PNG 與向量 PDF 位於 `figures/`；先確認主比較再精簡排版。
- `analysis_manifest.json` 保存輸入 SHA-256、程式指紋、版本與抽樣參數；只有 status=complete 代表本次完整完成。
- 同參數重跑可沿用逐比較 checkpoints；改輸入、程式或 bootstrap 次數會建立新的 checkpoint namespace。
- 原 pipeline 的 scores、evaluation、state、Binoculars 檔案不由本入口寫入。
- 期刊投稿前仍需文獻更新、語料品質說明及有規則的錯誤案例人工檢視。
'''
    (output/'REPORT.md').write_text(text, encoding='utf-8')
