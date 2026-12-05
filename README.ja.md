# AI Text Detection Across Local Scoring Models and Calibration Settings

![丸は原文、ひし形は生成文を表します。採点モデルを替えると順位が逆転する場合があります。校正データで判定の向きとしきい値を決め、別のテスト文で誤検出、見逃し、複数モデルに共通する見逃しを比較します。](assets/scoring-and-calibration.png)

[![DOI: 10.5281/zenodo.24862359](https://zenodo.org/badge/DOI/10.5281/zenodo.24862359.svg)](https://doi.org/10.5281/zenodo.24862359)

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

[Replication data · v1.0.0](https://github.com/telunyang/ai-text-detection-evaluation/releases/tag/v1.0.0)

丸は原文、ひし形は生成文を表します。採点モデルを替えると順位が逆転する場合があります。校正データで判定の向きとしきい値を決め、別のテスト文で誤検出、見逃し、複数モデルに共通する見逃しを比較します。

Te-Lun Yang, Ping Yang, Meng-Tsung Tsai, Yuen-Hsien Tseng

同じ文章でも、採点するローカルモデルや判定しきい値を決めるデータが変わると、検出結果はどの程度変わるのでしょうか。本研究では、HPLT の五つの言語コレクション、15 種類の生成条件、十の採点モデルを比較しました。以下のコマンドはリポジトリのルートで実行します。

## 1. CPU で論文の図表を再作成する

Python 3.12 を推奨します。以下は Linux／WSL 用です。Windows PowerShell では `.\.venv\Scripts\Activate.ps1` で環境を有効にします。収録済みの CSV から図表と評価者別の集計を再現できます。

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

結果を示す図 2–4 は `publication/generated/` に 600 dpi の PNG、PDF、SVG として保存されます。出力表 I・II は本文の表 1・2、出力表 III と付録用の IV–XI は表 4–12 に対応します。本文の表 3 は LaTeX に記載した報告項目の提案です。表 13・14 は第 2 節、表 15 は第 3 節のデータを使います。

## 2. 保存済みのスコアから統計量を再計算する

論文に付属する `supplementary_materials.zip` をルートに置きます。展開前に `sha256sum supplementary_materials.zip` または PowerShell の `Get-FileHash supplementary_materials.zip` で以下の SHA-256 と照合してください。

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

シェルスクリプトは Linux／WSL で実行します。再計算の前にファイルを検証してください。分析では元の文章を単位に 5,000 回再標本化します。`tables/00_audit/` に 1,750 組の指標があり、後続のフォルダーに続きの生成、共通の見逃し、品質、校正条件の移行に関する結果があります。校正時の偽陽性率の目標が 1% のとき、25,000 件の言い換えのうち 13,384 件を全モデルが見逃しました。校正から一種類のタスクを除くと、750 条件中 715 条件で真陽性率が変わりませんでした。69 条件の同時再校正にはスコア一式が必要です。

## 3. 既存の評価を集計する、または新たに盲検評価する

`judge/ratings.csv` から元の評価結果を集計できます。新たに評価する場合は数値アーカイブを展開し、新規ファイルに 375 件の入力を書き出します。

```bash
python judge/review.py --config judge/config.json prepare --output outputs/judge/requests.jsonl
```

二者が同じ各事例を独立に評価します。評価者に渡すのは原文、言い換え、対象言語、採点基準です。元の評価モデルは `gpt-6.2-sol` と `gpt-6-astra` で、推論設定はいずれも medium でした。新しい評価ではモデル名、設定、日付、指示文、元の応答を保存してください。

```bash
python judge/review.py --config judge/config.json compare --responses outputs/judge/first.jsonl outputs/judge/second.jsonl
```

各 JSONL には同一の 375 個の一意な `case_id` が必要です。`ratings` の `meaning`、`completeness`、`facts`、`language`、`readability` ごとに、整数 0–2 または `"NA"` と根拠 `evidence` を記録します。三つの選別条件で全モデルが見逃した割合は、無作為標本で 132/250、8/10、1/1、目的抽出標本で 76/125、4/4、1/1 です。線形重み付き κ は無作為標本で算出し、採点できない組を項目ごとに除きます。

## 4. コーパスから全条件を実行する

Linux／WSL、互換性のある CUDA と PyTorch、最大モデルを読み込める GPU、HPLT 3.0・トークナイザー・重みへのアクセスが必要です。まず実行計画を出力します。

```bash
python -m pip install -e ".[inference,analysis,test]"
python scripts/grid.py --config configs/grid.json --stage all > grid-plan.jsonl
```

`configs/` にある `grid.json`、`datasets.yaml`、`hardware.yaml`、`experiment.yaml`、`prompts.yaml` と `local_models/` の十の設定を確認します。新規実験には空の出力先を使い、以下の順で実行します。再開時は入力と設定を維持してください。

```bash
python scripts/grid.py --config configs/grid.json --stage data --execute
python scripts/grid.py --config configs/grid.json --stage generate --execute
python scripts/grid.py --config configs/grid.json --stage cohort --execute
python scripts/grid.py --config configs/grid.json --stage score --execute
python scripts/grid.py --config configs/grid.json --stage evaluate --execute
```

各言語から校正用とテスト用に各 1,000 件を選びます。五つの Base モデルで続きの生成、五つの Instruct モデルで指示付きの続きの生成と言い換えを行います。原文 10,000 件から得た 150,000 件を十のモデルで採点し、校正用データで決めた規則をテスト用データで評価します。対象標本の概要と `evaluation/evaluation_summary.json` を確認してから次の分析を実行してください。

```bash
python run_study.py --config workflow.json --stage primary-analysis --execute
python run_study.py --config workflow.json --stage score-diagnostics --execute
python run_study.py --config workflow.json --stage interactions --execute
python run_study.py --config workflow.json --stage recalibration --execute
python run_study.py --config workflow.json --stage lexical --execute
python run_study.py --config workflow.json --stage dependence --execute
```

先に `score-diagnostics` を実行してください。続く `dependence` では、同じ実行で生成した `error_dependence.csv` を使って点推定値を照合します。診断結果の出力先を変更する場合は、依存性分析の設定で `baseline_estimates` も更新してください。

出力先を移すときは `analysis/configs/` と `workflow.json` を併せて変更します。主要分析は Linux のファイルロックを使用します。新規ダウンロードやモデルと実行環境の更新は生成結果に影響します。掲載値との照合には第 2 節のデータを使ってください。

採点実装は `src/fdg_study/fdg.py` にあります。[Fast-DetectGPT（ICLR 2024）](https://openreview.net/forum?id=Bpcgcr8E8Z) · [HPLT 3.0](https://hplt-project.org/datasets/v3.0)
