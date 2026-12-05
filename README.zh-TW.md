# AI Text Detection Across Local Scoring Models and Calibration Settings

![圓形代表原文，菱形代表生成文本。更換評分模型後，兩篇文本的分數排序可能對調。校準資料用來決定分數往哪一側代表生成文本，以及門檻設在哪裡。將規則套用到另一批測試文本，就能比較原文被誤標、生成文本被漏判及多個模型共同漏判的情形。](assets/scoring-and-calibration.png)

[![DOI: 10.5281/zenodo.24862359](https://zenodo.org/badge/DOI/10.5281/zenodo.24862359.svg)](https://doi.org/10.5281/zenodo.24862359)

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

[Replication data · v1.0.0](https://github.com/telunyang/ai-text-detection-evaluation/releases/tag/v1.0.0)

圓形代表原文，菱形代表生成文本。更換評分模型後，兩篇文本的分數排序可能對調。校準資料用來決定分數往哪一側代表生成文本，以及門檻設在哪裡。將規則套用到另一批測試文本，就能比較原文被誤標、生成文本被漏判及多個模型共同漏判的情形。

Te-Lun Yang, Ping Yang, Meng-Tsung Tsai, Yuen-Hsien Tseng

同一篇文章換一個本地模型評分，或換一批資料設定門檻，偵測結果會改變多少？本研究使用 HPLT 的五組語言資料、15 種生成設定與十個評分模型來檢驗這個問題。以下指令皆從專案根目錄執行。

## 1. 在 CPU 上重建論文圖表

建議使用 Python 3.12。以下為 Linux／WSL 指令。Windows PowerShell 請改用 `.\.venv\Scripts\Activate.ps1` 啟用環境。只需要圖表或既有盲評統計時，儲存庫內的 CSV 就已足夠。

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

結果圖 2–4 會輸出到 `publication/generated/`，包含 600 dpi PNG、PDF 與 SVG。輸出表 I、II 對應主文表 1、2。表 3 是 LaTeX 內的報告建議。輸出表 III 和附錄輸出 IV–XI 對應主文表 4–12；表 13、14 使用第 2 節的資料，表 15 使用第 3 節的評分。

## 2. 從封存分數重算統計

將隨論文提供的 `supplementary_materials.zip` 放在根目錄。先用 `sha256sum supplementary_materials.zip` 或 PowerShell 的 `Get-FileHash supplementary_materials.zip` 核對下列 SHA-256，再解壓縮。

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

請在 Linux／WSL 執行 shell 腳本，並在重算前驗證檔案。分析依來源段落進行 5,000 次重抽樣。`tables/00_audit/` 收錄 1,750 組指標；其後四個目錄依序是續寫比較、共同漏判、品質與校準轉移。1% 校準目標下，25,000 篇測試改寫中有 13,384 篇被全部評分模型漏判。排除一類任務後，750 組設定中有 715 組的真陽性率維持不變。另有 69 組聯合重校準分析需要完整分數檔。

## 3. 重算或重新進行盲評

`judge/ratings.csv` 可直接重算兩位評審的結果。若要重新評分，請先解壓數值附件，再用新檔名輸出 375 題。

```bash
python judge/review.py --config judge/config.json prepare --output outputs/judge/requests.jsonl
```

每位評審獨立閱讀同一批題目，只看原文、改寫、目標語言和評分規則。原研究使用 `gpt-6.2-sol` 與 `gpt-6-astra`，推理設定均為 medium。請保存模型識別、設定、提示、日期與原始回覆。

```bash
python judge/review.py --config judge/config.json compare --responses outputs/judge/first.jsonl outputs/judge/second.jsonl
```

每個 JSONL 應含 375 個唯一且相符的 `case_id`。`ratings` 中的 `meaning`、`completeness`、`facts`、`language`、`readability` 各需填整數 0–2 或 `"NA"`，以及文字證據 `evidence`。三種篩選條件下，隨機樣本的共同漏判數為 132/250、8/10、1/1，定向樣本為 76/125、4/4、1/1。線性加權 κ 僅使用隨機樣本，每一構面個別排除無法評分的配對。

## 4. 從語料開始執行完整實驗

需要 Linux／WSL、相容的 CUDA 與 PyTorch、有足夠記憶體的 GPU，以及下載 HPLT 3.0、斷詞器與模型權重的權限。先產生執行計畫。

```bash
python -m pip install -e ".[inference,analysis,test]"
python scripts/grid.py --config configs/grid.json --stage all > grid-plan.jsonl
```

檢查 `configs/grid.json`、`datasets.yaml`、`hardware.yaml`、`experiment.yaml`、`prompts.yaml` 及 `configs/local_models/` 下的十組設定。各 YAML 均位於 `configs/`。新實驗使用空的輸出目錄。依序執行；中斷時保留輸入與設定，從中斷階段繼續。

```bash
python scripts/grid.py --config configs/grid.json --stage data --execute
python scripts/grid.py --config configs/grid.json --stage generate --execute
python scripts/grid.py --config configs/grid.json --stage cohort --execute
python scripts/grid.py --config configs/grid.json --stage score --execute
python scripts/grid.py --config configs/grid.json --stage evaluate --execute
```

每組語言各選 1,000 筆校準與 1,000 筆測試來源。五個 Base 模型直接續寫，五個 Instruct 模型各進行提示續寫與改寫，共 10,000 筆來源與 150,000 筆輸出。十個模型交叉評分後，用校準集擬定規則，在測試集估計錯誤。請核對 cohort 摘要及 `evaluation/evaluation_summary.json`，再執行下列分析。

```bash
python run_study.py --config workflow.json --stage primary-analysis --execute
python run_study.py --config workflow.json --stage score-diagnostics --execute
python run_study.py --config workflow.json --stage interactions --execute
python run_study.py --config workflow.json --stage recalibration --execute
python run_study.py --config workflow.json --stage lexical --execute
python run_study.py --config workflow.json --stage dependence --execute
```

先執行 `score-diagnostics`，再執行 `dependence`。後者會用同一次分析產生的 `error_dependence.csv` 核對點估計。若更改診斷結果的輸出目錄，請同步修改相依性分析設定中的 `baseline_estimates`。

更改輸出路徑時，同步更新 `analysis/configs/` 與 `workflow.json`。主要分析使用 Linux 檔案鎖。新下載的資料、模型修訂或 GPU 環境都可能改變結果。若要核對論文數值，請使用第 2 節。

方法與資料來源：[Fast-DetectGPT（ICLR 2024）](https://openreview.net/forum?id=Bpcgcr8E8Z) · [HPLT 3.0](https://hplt-project.org/datasets/v3.0)。評分實作位於 `src/fdg_study/fdg.py`。
