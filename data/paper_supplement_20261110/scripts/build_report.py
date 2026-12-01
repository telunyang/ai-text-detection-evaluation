"""Build human-readable reports from the generated CSVs, without inference."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def read(p):return pd.read_csv(ROOT/'tables'/p)
def write(p,s): (ROOT/p).write_text(s.strip()+'\n',encoding='utf-8')
def md(df):
    def cell(x):
        if pd.isna(x):return '—'
        if isinstance(x,float):return f'{x:.4f}'
        return str(x).replace('|','/')
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(cell(x) for x in r)+' |' for r in df.itertuples(index=False,name=None))

def main():
    shared=read('02_shared_misses/shared_error_summary.csv');s=shared[shared.target_fpr.eq(.01)]
    rows=[]
    for lang,g in s.groupby('language',sort=False):
        g=g.set_index('metric');a=g.loc['all_ten_miss_rate']
        rows.append({'語言':lang,'十個共同漏判 %':100*a.estimate,'95% CI %':f'{100*a.ci_low:.2f}–{100*a.ci_high:.2f}',
                     '成對 excess pp':100*g.loc['mean_pairwise_excess','estimate'],'平均 phi':g.loc['mean_pairwise_phi','estimate'],
                     '十個獨立假設基準 %':100*g.loc['all_ten_independence_baseline','estimate']})
    dep=read('02_shared_misses/conditional_dependence_diagnostics.csv');dep=dep[dep.target_fpr.eq(.01)].copy()
    dep['分層前 excess pp']=dep.unconditional_mean_pairwise_excess*100;dep['難度分層後 excess pp']=dep.difficulty_stratified_mean_pairwise_excess*100
    reg=read('02_shared_misses/lexical_association_adjustment.csv');reg=reg[reg.model.eq('plus_observed_source_difficulty')]
    fe=read('02_shared_misses/within_source_lexical_association.csv')
    q=read('03_quality/paraphrase_quality_proxies.csv');qt=q[q.split.eq('test')]
    qs=[]
    for name in ['exact_copy','normalized_copy','similarity_ge_090','similarity_ge_095','similarity_ge_098','truncated_to_target','generated_terminal_boundary','source_terminal_boundary','script_shift_candidate','repetitive_text_candidate']:
        qs.append({'指標':name,'TEST 件數':int(qt[name].sum()),'TEST 比例 %':qt[name].mean()*100})
    tr=read('04_transfer/transfer_effect_distribution.csv');tr=tr[tr.scope.eq('overall')]
    trshow=tr[['regime','target_fpr','n','mean','median','min','negative','zero','positive','loss_at_least_20pp','max_test_fpr']].rename(columns={'mean':'mean ΔTPR pp','median':'median ΔTPR pp','min':'worst ΔTPR pp'})
    cont=read('01_continuation/paired_change_distribution.csv')
    cp=cont[cont.metric.isin(['auroc','ai_tpr_1pct'])].pivot(index=['condition','alternative_mode','language'],columns='metric',values='mean').reset_index().rename(columns={'auroc':'mean ΔAUROC','ai_tpr_1pct':'mean ΔTPR pp'})
    inter=read('01_continuation/interaction_mode_sensitivity.csv');inter=inter[inter.scoring_mode.ne('full_plain')]
    flips=inter.groupby(['condition','scoring_mode','contrast']).sign_changed_vs_full_plain.agg(['sum','count']).reset_index()
    filt=read('03_quality/shared_misses_after_quality_proxy_filters.csv');filt=filt[filt['filter'].eq('exclude_similarity_ge_095')].copy();filt['all_ten_miss_percent']=filt.all_ten_miss_rate*100
    write('REPORT_zh.md',f'''
# IEEE Access 現有資料補充分析（2026-11-10）

這份補充使用既有生成文本與分數，沒有重新呼叫生成模型、scorer 或付費 API，也沒有修改論文。結果是對既有固定 cohort 的事後分析，不是預註冊的新實驗。所有 CSV 保留未四捨五入數值；文中的 pp 是百分點。

## 資料範圍與可完成程度

完成資料來自 `outputs/study_qwen25_completed`：5 語言、每語言 1,000 calibration + 1,000 TEST 來源；5 種 Qwen2.5 大小（0.5、1.5、3、7、14B），Base/IT 共 10 個 scorers；每大小含 Base continuation、IT prompted continuation、IT paraphrase 共 15 generation configurations。整理了 7,000,000 筆 score rows。TEST paraphrase 為 25,000 件，但只有 5,000 個來源 cluster；不可當成 25,000 個完全獨立來源。

continuation、shared misses 和 calibration transfer 的主要補充均可由現有資料完成。paraphrase 可完成複製、截斷、字元系統等檢查，但**不能據此確認語意完整或全部語言正確**。已附 375 件不重複、尚未評分的人工審查樣本。可攜式數值輸入與程式可重現本補充；不宣稱涵蓋整篇稿件的所有附錄分析。

## 1. Continuation scoring sensitivity

[全部 1,500 個 continuation mode 指標](tables/01_continuation/all_modes_metrics.csv)與[1,000 組配對比較及 CI](tables/01_continuation/paired_mode_comparisons.csv)已列出。比較固定同一來源、generator、scorer；各 mode 使用自身 calibration orientation/threshold。以下每列平均 5 generators × 10 scorers，共 50 個 cells；平均只是此設計的描述統計。

{md(cp)}

Base continuation 的 context-aligned 平均 ΔAUROC 在五語言皆小幅為正；prompted continuation 的方向依語言而變。例如中文簡體 context-aligned 平均 TPR@1% 下降 18.788 pp、英文下降 8.464 pp，韓文則增加 1.702 pp。不能用「改用 suffix/context 不影響結論」概括全部結果。

[交互作用敏感度](tables/01_continuation/interaction_mode_sensitivity.csv)以論文 endpoint、OD1、OD2 定義重算。以下為相對 full-text 的符號改變次數；每列 5 語言 × 2 scorer tunings = 10 次。這是點估計符號檢查，不是顯著性判定。

{md(flips)}

**解釋界線：** `context_aligned` 使用已知生成上下文，prompted continuation 更包括指令/chat template；850-token 的總長度上限也可能改變被評分的 suffix 長度。因此這是已實作評分協定的敏感度，並非資訊量、token span 完全固定的純 conditioning 因果比較。[各模式實際評分 token 數](tables/01_continuation/scored_token_count_distribution.csv)已附。若要嚴格固定相同 target tokens 再只改 context，現有分數不足，需另做推論，這次沒有強行補值。

![Continuation](figures/01_continuation_mode_means.png)

## 2. Shared misses：頻率與依賴性分開呈現

1% nominal FPR 下，十個 scorers 全部漏判 **13,384 / 25,000 = 53.536%**。這是共同漏判的觀察頻率，不是成對相關係數。分語言結果如下，CI 以來源為 cluster（保留該來源的五種生成與十個 scorer 結果），5,000 次 bootstrap；校準規則固定。

{md(pd.DataFrame(rows))}

成對 excess = P(Ea=1,Eb=1) − P(Ea=1)P(Eb=1)，phi 為兩個二元漏判指標的相關係數。先在同語言、同 generator 算 45 scorer pairs，再平均五個 generators。十個獨立假設基準則為各 generator 的十個邊際漏判率乘積之平均，僅為描述性參照。高共同漏判率部分來自各 scorer 本身漏判率高；正 excess / phi 顯示還有超出該邊際基準的成對依賴，不能把 53.536% 直接稱為 error correlation。

[全部 scorer pairs](tables/02_shared_misses/all_scorer_pairs.csv)、[逐件十個漏判指標](tables/02_shared_misses/paraphrase_miss_indicators.csv)以及 5% FPR 結果亦已提供。

### 來源難度的影響

使用原文的十個 scorer NLL，先依 calibration 的平均/標準差標準化，再平均為 source-NLL proxy；以 calibration 四分位切點分層 TEST。較高 NLL 是模型不熟悉程度的代理，不能等同客觀文本難度。分層後的成對 excess：

{md(dep[['language','分層前 excess pp','難度分層後 excess pp']])}

日文下降較明顯（約 12.26%），其他語言約 0.33%–1.99%；依賴並未在此粗分層下消失。這無法排除尚未量測的來源因素，也不是因果識別。

另以 generator、文字長度比、native output 長度、來源 host，以及 NLL、來源品質、來源長度、crawl 時間、截斷旗標做 logistic 調整。相似度每增加 0.1 的 all-ten-miss odds ratio：

{md(reg[['language','odds_ratio','ci_low','ci_high','dropped_constant_terms']])}

再用來源固定效果的線性機率模型，直接比較同一來源五個生成輸出；控制 generator 與長度比。相似度增加 0.1 對應的機率變化（pp）：

{md(fe[['language','change_per_0_1_similarity_pp','ci_low_pp','ci_high_pp']])}

以上皆為相關性。native 長度在同來源內沒有變化，因此固定效果模型刪除此項；多數語言的來源品質分數恆為 10，不能假裝品質 covariate 在所有語言提供了調整資訊。稿件所列調整 OR 與本次 manuscript-style 重新估計略有差異；本次明確使用標準化 hostname/top-five host 定義，沒有找到能完全重現稿件後期迴歸的原始腳本，所以這些數字應當作**新且可稽核的重新估計**，不可宣稱逐位重現原稿迴歸。

![Shared misses](figures/02_shared_miss_frequency_vs_dependence.png)
![Source difficulty](figures/03_shared_misses_source_difficulty.png)

## 3. Paraphrase 品質：有資料支持的檢查與尚未完成的驗證

全部 calibration + TEST 共 50,000 件已檢查；以下只呈現 TEST 25,000 件，避免把 calibration 當成獨立測試證據。

{md(pd.DataFrame(qs))}

在指定 lexical 門檻下，沒有看到「大多數都是近乎複製原文」：SequenceMatcher ratio ≥ 0.95 為 3.504%，≥ 0.90 為 5.192%。但這不等於高品質 paraphrase：詞面差異大也可能是偏題、資訊遺失或語言改變；SequenceMatcher 也不是語意相似度模型。

**截斷是重要限制。** 99.988% 的 TEST 輸出曾被裁到指定 native-token 長度，只有 4.592% 以指定句末標點結束；來源本身也多為固定長度片段（5.040% 有該句末邊界）。因此不能把沒有句末標點直接當作語意不完整率，也不能聲稱輸出語意完整。要驗證這一點，需要雙語人工閱讀來源片段與輸出。

字元系統轉移候選為 613 件（2.452%）：英文 10、日文 137、韓文 257、簡體中文 88、繁體中文 121。這些是**待審查候選而非已確認語言錯誤率**。規則可能錯判專有名詞/混語，也漏掉同字母系統的語言轉換、簡繁轉換。未使用語言辨識模型或 embedding 模型；相關本地模型權重不可用，沒有為此重新下載大型模型。

排除 ratio ≥ 0.95 的輸出後，十個共同漏判率仍約 39.75%–61.29%，顯示共同漏判並非只存在於此門檻定義的近複製文本。但這只是事後子集敏感度，不能稱為「通過品質驗證後仍成立」。

{md(filt[['language','retained_paraphrases','all_ten_misses','all_ten_miss_percent']])}

[逐件品質代理指標](tables/03_quality/paraphrase_quality_proxies.csv)、[語言/模型/切分摘要](tables/03_quality/quality_by_language_generator_split.csv)、[source-cluster CI](tables/03_quality/quality_rates_cluster_intervals.csv)皆附於資料夾。人工評分請用[盲化審查檔](tables/03_quality/manual_review_blinded.csv)，依[評分指南](MANUAL_REVIEW_GUIDE.md)；250 件分層隨機樣本與 125 件風險樣本不能混在一起估計品質盛行率。

![Lexical retention](figures/05_paraphrase_lexical_retention.png)

## 4. Calibration transfer 的完整分布

以 configuration-specific calibration 為基準，列出 750 個 full-text cells（5 語言 × 15 generation configurations × 10 scorers）、兩個 nominal FPR（1%、5%）、五種校準規則，共 7,500 列。mixed-all 包含被評估 configuration 的 calibration 輸出，是 pooled calibration，**不屬於真正的 held-out transfer**；fixed-base 的 50 個 reference cells 也不是 held-out。[只保留 held-out cells 的分布](tables/04_transfer/held_out_only_distribution.csv)另外提供。

{md(trshow)}

1% 下 leave-task-out 的 750 cells 中，715（95.33%）完全不變、35（4.67%）下降、0 上升；中位數為 0、平均下降 0.6484 pp。-80.6 pp 是最差個案，不是典型結果；下降至少 20 pp 的只有 6 cells。5% 結果亦完整列在上表。跨 cells 分位數只描述此實驗設計，cells 共用來源與規則，不能當成獨立部署事件的抽樣分布。

**為何大量結果完全不變？** 此 full-text 設計，同語言/scorer 的 human calibration 分數在所有 generation configurations 完全相同（逐值最大差異 = 0）。FPR threshold 只依賴這些 human scores，因此改用別的 AI calibration mixture，只有 orientation 翻轉時才會改變 threshold/predictions。觀察到的 TPR 變動 cells 正好對應 orientation 變動；這揭示的是此校準架構的脆弱點，不應推廣為所有校準移轉都穩健或都崩潰。

[全部 cells](tables/04_transfer/all_transfer_cells.csv)、[去重後規則](tables/04_transfer/learned_rules.csv)、[orientation 變動 cells](tables/04_transfer/orientation_changed_cells.csv)都可檢查。宏觀平均變化的 CI 按來源重抽 TEST、固定 calibration；**沒有將其冒充重新估計 calibration 的 joint bootstrap CI**。

![Transfer distribution](figures/04_transfer_complete_ecdf.png)

## 5. 可重現性與驗證結果

- 從 raw score 重算 1,750 組 orientation、AUROC、TPR、realized FPR、threshold，對原始表的最大指標差異 4.44e-16。
- 從可攜數值輸入搭配 2026-10-23 封存程式，獨立重算 1,000 組 mode comparisons 的 5,000 次 paired bootstrap；最大數值差異 1.11e-16。
- 全部 50,000 件 paraphrase 的來源與生成文字雜湊均與 scorer 記錄一致；分層抽取 100 件重新計算 lexical diagnostics，差異為零。
- 9 個測試通過，覆蓋 AUC ties、threshold ties、source-cluster weights、constant-error phi、logistic MLE 與 source fixed effects；有一個 sklearn API deprecation warning，不影響數值。
- 本次追加的 bootstrap 為 5,000 次、seed 20261110；原始 mode CI 使用原始 manifest 的 seed 20261023。
- 資料夾含 raw FDG、LL、FDG numerator/denominator、token counts、來源與 paraphrase 全文、ID 與設定、原始檔雜湊及程式；不需要 GPU 即可重跑本補充。

[重現說明](REPRODUCIBILITY.md)、[統計方法](METHODS.md)、[資料字典與表格索引](DATA_DICTIONARY.md)列出詳細範圍。沒有重新生成文本、重新對模型打分、重建整篇論文的所有 LL/消融/聯合校準附錄；例如原稿後期 69 個 diagnostic configurations 的 joint bootstrap 不在本次驗證範圍。未找到對應原始腳本的部分已保留為限制，沒有製造替代結果來冒充重現。
''')
    manifest=json.loads((ROOT/'reproducibility/analysis_manifest.json').read_text())
    entries=[]
    for name,info in sorted(manifest['tables'].items()): entries.append({'table':name,'rows':info['rows'],'columns':'; '.join(info['columns'])})
    pd.DataFrame(entries).to_csv(ROOT/'reproducibility/table_catalog.csv',index=False,encoding='utf-8-sig')
    sections=[]
    for x in entries:sections.append(f"### [{x['table']}](tables/{x['table']})\n\n{ x['rows']} 列。欄位：`"+'`, `'.join(x['columns'].split('; '))+'`。\n')
    write('DATA_DICTIONARY.md','''
# 資料字典與索引

CSV 為 UTF-8（大部分有 BOM），布林值為 True/False，缺值留白。NaN phi 表示至少一個 scorer 的漏判指標為常數，相關係數無定義，不能填成零。`language`：en/ja/ko/zh_cn/zh_tw；`05b`=0.5B，`15b`=1.5B；`it`=instruction-tuned。`global_id` 代表來源，`global_id + generator_id` 唯一識別一件 paraphrase。`target_fpr` 是 nominal calibration FPR，不是 realized TEST FPR。`rate`/`estimate`/AUROC 通常 0–1，`*_pp` 為百分點，CI 0.95；其他單位請看 `units`/`metric` 欄。

`inputs/design.json` 是 NPZ 軸順序的唯一依據。`scores_<lang>.npz` 中 `raw_scores`、`ll_scores`、`raw_gap`、`denom`、`token_counts` shape = (10,15,3,2,2,1000)，依序為 scorer、generation configuration、scoring mode、split、label、source。label 0 是人類來源，1 是生成文本；split calibration 在前、TEST 在後。來源以各 split 的 global_id 排序，對應 `calibration_ids` / `test_ids`。paraphrase 未有的 suffix/context scores 填 NaN，token counts 填 -1，不能視為零分。`source_ll` shape=(10,2,1000)，供難度 proxy 使用。raw_scores 尚未乘 calibration orientation；ll_scores 是原始 LL，raw_gap/denom 是 FDG 分子/分母（原始浮點精度）。

`inputs/sources.parquet` 含 10,000 來源全文、ID、URL、品質、時間與長度；`inputs/paraphrases.parquet` 含 50,000 件生成全文、相似度、長度、隨機種子、generation_parameters_json。逐字比對以 inputs 中的文字為準。原始完整來源網址在 sources，source_covariates 表僅保留 normalized host。本文檔不將網頁來源品質分數當成語意正確性標記。

`all_modes_metrics` 的 n_human/n_ai 各 1,000；`paired_mode_comparisons` delta 是 b − a（alternative − full_plain），CI 原欄位以比例呈現，並未乘 100。`paired_change_distribution` 已依 units 轉為 pp 或 AUROC。`interaction` 是 AUROC difference-in-differences，沒有加上本次未計算的 interaction CI。

`source_nll_proxy` 使用 calibration 標準化；迴歸欄位後綴 `_sd` 在當語言 TEST regression sample 再標準化。`source_difficulty_quartile` 切點只由 calibration 估計。`all_scorer_pairs` 每語言/target 有 225 列（5 generators × 45 pairs）。`learned_rules` 去重後一列代表一個 calibration rule；`all_transfer_cells` 一列代表該 rule 的一個 TEST configuration/target，不能把多列誤認為多個獨立規則。

`verification/mode_ci_recalculation.csv` 是獨立重算的 1,000 組原始 CI 及誤差。`reproducibility/table_catalog.csv` 提供機器可讀索引。以下 33 張主表以外，manual_review_sample.jsonl 是方便閱讀完整文字的另一格式，並非額外樣本。

'''+ '\n'.join(sections))

if __name__=='__main__':main()
