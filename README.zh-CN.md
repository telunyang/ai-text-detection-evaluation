# AI Text Detection Across Local Scoring Models and Calibration Settings

![圆形代表原文，菱形代表生成文本。更换评分模型可能改变两篇文本的得分顺序。校准数据用于确定分数方向和阈值，再将规则应用于独立测试文本，比较误报、漏检和多个模型共同漏检的情况。](assets/scoring-and-calibration.png)

[![DOI: 10.5281/zenodo.24862359](https://zenodo.org/badge/DOI/10.5281/zenodo.24862359.svg)](https://doi.org/10.5281/zenodo.24862359)

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

[Replication data · v1.0.0](https://github.com/telunyang/ai-text-detection-evaluation/releases/tag/v1.0.0)

圆形代表原文，菱形代表生成文本。更换评分模型可能改变两篇文本的得分顺序。校准数据用于确定分数方向和阈值，再将规则应用于独立测试文本，比较误报、漏检和多个模型共同漏检的情况。

Te-Lun Yang, Ping Yang, Meng-Tsung Tsai, Yuen-Hsien Tseng

同一篇文章换一个本地模型评分，或换一批数据设置阈值，检测结果会改变多少？本研究使用 HPLT 的五组语言数据、15 种生成设置与十个评分模型来检验这个问题。以下指令皆从项目根目录执行。

## 1. 在 CPU 上重建论文图表

建议使用 Python 3.12。以下为 Linux／WSL 指令。Windows PowerShell 请改用 `.\.venv\Scripts\Activate.ps1` 启用环境。只需要图表或既有盲评统计时，仓库内的 CSV 就已足够。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[analysis,test]"
python -m pytest -q tests
python publication/build_workflow.py --config publication/workflow_config.json
python publication/build_publication_assets.py --config publication/assets_config.json
python publication/build_appendix_tables.py --config publication/appendices_config.json
python judge/review.py --config judge/config.json replay
```

结果图 2–4 会输出到 `publication/generated/`，包含 600 dpi PNG、PDF 与 SVG。输出表 I、II 对应主文表 1、2。表 3 是 LaTeX 内的报告建议。输出表 III 和附录输出 IV–XI 对应主文表 4–12；表 13、14 使用第 2 节的数据，表 15 使用第 3 节的评分。

## 2. 从封存分数重算统计

将随论文提供的 `supplementary_materials.zip` 放在根目录。先用 `sha256sum supplementary_materials.zip` 或 PowerShell 的 `Get-FileHash supplementary_materials.zip` 核对下列 SHA-256，再解压缩。

```text
f5dbf23e2ac0a5945378d3308025ea11436fdd83488fc6b2d62fcd0264495c8c
```

```bash
python -m zipfile -e supplementary_materials.zip data
cd data/replication_data
python -m pip install -r requirements-analysis.txt
python scripts/verify_bundle.py
bash run_analysis.sh
python scripts/verify_text_diagnostics.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/recompute_mode_cis.py --workers 2
cd ../..
```

请在 Linux／WSL 执行 shell 脚本，并在重算前验证文件。分析依来源段落进行 5,000 次重采样。`tables/00_audit/` 收录 1,750 组指标；其後四个目录依序是续写比较、共同漏检、品质与校准转移。1% 校准目标下，25,000 篇测试改写中有 13,384 篇被全部评分模型漏检。排除一类任务後，750 组设置中有 715 组的真阳性率维持不变。另有 69 组联合重校准分析需要完整分数档。

## 3. 重算或重新进行盲评

`judge/ratings.csv` 可直接重算两位评审的结果。若要重新评分，请先解压数值附件，再用新文件名输出 375 题。

```bash
python judge/review.py --config judge/config.json prepare --output outputs/judge/requests.jsonl
```

每位评审独立阅读同一批题目，只看原文、改写、目标语言和评分规则。原研究使用 `gpt-6.2-sol` 与 `gpt-6-astra`，推理设置均为 medium。请保存模型识别、设置、提示、日期与原始回覆。

```bash
python judge/review.py --config judge/config.json compare --responses outputs/judge/first.jsonl outputs/judge/second.jsonl
```

每个 JSONL 应含 375 个唯一且相符的 `case_id`。`ratings` 中的 `meaning`、`completeness`、`facts`、`language`、`readability` 各需填整数 0–2 或 `"NA"`，以及文字证据 `evidence`。三种筛选条件下，随机样本的共同漏检数为 132/250、8/10、1/1，定向样本为 76/125、4/4、1/1。线性加权 κ 仅使用随机样本，每一构面个别排除无法评分的配对。

## 4. 从语料开始执行完整实验

需要 Linux／WSL、相容的 CUDA 与 PyTorch、有足够记忆体的 GPU，以及下载 HPLT 3.0、分词器与模型权重的权限。先产生执行计画。

```bash
python -m pip install -e ".[inference,analysis,test]"
python scripts/grid.py --config configs/grid.json --stage all > grid-plan.jsonl
```

检查 `configs/grid.json`、`datasets.yaml`、`hardware.yaml`、`experiment.yaml`、`prompts.yaml` 及 `configs/local_models/` 下的十组设置。各 YAML 均位於 `configs/`。新实验使用空的输出目录。依序执行；中断时保留输入与设置，从中断阶段继续。

```bash
python scripts/grid.py --config configs/grid.json --stage data --execute
python scripts/grid.py --config configs/grid.json --stage generate --execute
python scripts/grid.py --config configs/grid.json --stage cohort --execute
python scripts/grid.py --config configs/grid.json --stage score --execute
python scripts/grid.py --config configs/grid.json --stage evaluate --execute
```

每组语言各选 1,000 笔校准与 1,000 笔测试来源。五个 Base 模型直接续写，五个 Instruct 模型各进行提示续写与改写，共 10,000 笔来源与 150,000 笔输出。十个模型交叉评分後，用校准集拟定规则，在测试集估计错误。请核对 cohort 摘要及 `evaluation/evaluation_summary.json`，再执行下列分析。

```bash
python run_study.py --config workflow.json --stage primary-analysis --execute
python run_study.py --config workflow.json --stage score-diagnostics --execute
python run_study.py --config workflow.json --stage interactions --execute
python run_study.py --config workflow.json --stage recalibration --execute
python run_study.py --config workflow.json --stage lexical --execute
python run_study.py --config workflow.json --stage dependence --execute
```

先运行 `score-diagnostics`，再运行 `dependence`。后者使用同一次分析生成的 `error_dependence.csv` 核对点估计。如果更改诊断结果的输出目录，请同步更新依赖性分析配置中的 `baseline_estimates`。

更改输出路径时，同步更新 `analysis/configs/` 与 `workflow.json`。主要分析使用 Linux 文件锁。新下载的数据、模型修订或 GPU 环境都可能改变结果。若要核对论文数值，请使用第 2 节。

方法与数据来源：[Fast-DetectGPT（ICLR 2024）](https://openreview.net/forum?id=Bpcgcr8E8Z) · [HPLT 3.0](https://hplt-project.org/datasets/v3.0)。评分实作位於 `src/fdg_study/fdg.py`。
