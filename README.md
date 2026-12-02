# AI Text Detection Across Local Scoring Models and Calibration Settings

![The circle marks a source passage and the diamond its generated counterpart. Changing the scorer can reverse their order. Calibration learns which direction indicates generated text and sets a threshold. Applying that rule to separate test passages reveals false alarms, misses, and errors shared by scorers.](assets/scoring-and-calibration.png)

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

The circle marks a source passage and the diamond its generated counterpart. Changing the scorer can reverse their order. Calibration learns which direction indicates generated text and sets a threshold. Applying that rule to separate test passages reveals false alarms, misses, and errors shared by scorers.

Te-Lun Yang, Ping Yang, Meng-Tsung Tsai, and Yuen-Hsien Tseng

How much does a detection result change when a different local model scores the passage or a different sample sets the threshold? We study this question using five HPLT language collections, 15 generation configurations, and ten scorers.

This repository contains the study-specific Fast-DetectGPT scoring implementation, corpus preparation, local generation, calibration, statistical analyses, figure builders, and blinded review workflow. Run commands from the repository root. Choose the entry point that matches the question:

| Goal | Inputs | Entry point |
|---|---|---|
| Draw the published figures and format the tables | Included publication CSVs | Section 1 |
| Recover shared misses, transfer estimates and bootstrap intervals | Companion numerical archive | Section 2 |
| Reproduce the two judges' reported summaries | Included case-level ratings | Section 3 |
| Collect new blinded ratings | Companion sample and two independent judges | Section 3 |
| Build a new corpus and run the full local model grid | HPLT, tokenizer, ten model checkpoints, GPU resources | Section 4 |

## 1. Rebuild the publication exhibits on CPU

Create a clean environment (Python 3.12 recommended). On Windows PowerShell activate it with `.\.venv\Scripts\Activate.ps1`; on Linux or WSL use the activation command below.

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

Result plots (Figs. 2–4) appear in `publication/generated/` as 600-dpi PNGs with PDF and SVG versions. Tables I and II in that directory correspond to main Tables 1 and 2. The next numbered main table is a reporting recommendation written in LaTeX. The CSV named III and the appendix CSVs IV–XI correspond to main Tables 4–12. Main Tables 13 and 14 use the transfer and source-adjustment tables from Section 2. Main Table 15 uses the quality screens in Section 3. Rendering starts with archived estimates; it does not refit them. Font availability can affect image appearance.

## 2. Recompute from frozen scores on CPU

Place the `supplementary_materials.zip` distributed with the paper in the repository root. The large archive is distributed separately from the source tree. SHA-256 of the companion used for this release:

```text
6b6120b43c6ea10f18da5c5266445fb166791115e2439a5422deb3dbe962a61e
```

Use `sha256sum supplementary_materials.zip` on Linux or `Get-FileHash supplementary_materials.zip` on Windows. Extract a copy for analysis. The archive contains the same analysis entry points provided in `data/paper_supplement_20261110/scripts/` and supplies their input arrays, manifests and reference outputs.

```bash
python -m zipfile -e supplementary_materials.zip data
cd data/paper_supplement_20261110
python -m pip install -r requirements-analysis.txt
python scripts/verify_bundle.py
bash run_analysis.sh
python scripts/verify_text_diagnostics.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/recompute_mode_cis.py --workers 2
cd ../..
```

Use Linux/WSL for the shell recipe. Verify checksums **before** regeneration because reports, timestamps, and manifests change on rerun. Keep the ZIP as the reference. The workflow uses frozen scores with the original source pairing and 5,000 resamples, without loading model weights. Inspect `tables/00_audit/` for 1,750 metric groups, `01_continuation/` for paired mode differences, `02_shared_misses/` for dependence and lexical associations, `03_quality/` for quality proxies, and `04_transfer/` for calibration transfer. All five directories are under `tables/`. At the 1% calibration target the published analysis gives 13,384 joint misses among 25,000 test paraphrases. Task exclusion leaves 715 of 750 settings unchanged. See the archive's `READ_CURRENT_RELEASE.md` for tolerances, tied-host handling, and the distinction between portable analyses and the 69 joint-recalibration cases requiring the full score tree.

## 3. Replay the model-assisted quality review or conduct a new one

`judge/ratings.csv` holds the two archived scores for each dimension, case ID, language collection, sampling stratum, and joint-miss indicator. The replay command above produces the three quality screens and dimension-wise linearly weighted Cohen's kappa. In the random stratum the joint-miss numerators and denominators are 132/250, 8/10 and 1/1. In the targeted stratum they are 76/125, 4/4 and 1/1. Agreement uses only the random stratum and drops ungradable pairs separately for each dimension.

After extracting the numerical archive, prepare the blinded inputs:

```bash
python judge/review.py --config judge/config.json prepare --output outputs/judge/requests.jsonl
```

Use a fresh output filename. Each JSON line carries the editorial role, scoring criteria and a single case with source text, rewrite and target language. Give only these requests to each judge in a separate session. Keep the archived ratings, selection strata and detector predictions hidden. Ask each judge for one JSON object per case with the original ID and a score plus concrete evidence for each of the five dimensions. The historical models were `gpt-6.2-sol` and `gpt-6-astra`, both at medium reasoning. Record the model label, reasoning setting, date, prompt, and raw responses for each new run. New model judgments may differ even with identical input.

Save each judge's answers as one JSONL file (one response per line) and compare:

```bash
python judge/review.py --config judge/config.json compare --responses outputs/judge/first.jsonl outputs/judge/second.jsonl
```

The comparison requires both files to contain the full set of 375 unique case IDs. Each response must include `ratings.meaning`, `completeness`, `facts`, `language`, and `readability`, each with `score` (integer 0, 1, 2 or string `"NA"`) and a nonempty `evidence` string. Code aligns responses and calculates agreement. The judge supplies the judgments.

## 4. Build the dataset and run a fresh experiment

Use Linux or WSL, a CUDA/PyTorch installation compatible with your hardware, network access for HPLT and checkpoints, and disk space for generated passages and scores. The tokenizer may require access to the model repository. Install the inference dependencies in a separate environment from the pinned frozen analysis if necessary:

```bash
python -m pip install -e ".[inference,analysis,test]"
python scripts/grid.py --config configs/grid.json --stage all > grid-plan.jsonl
```

The default prints one command per job. Review `configs/grid.json`, `configs/datasets.yaml`, the ten checkpoint files under `configs/local_models/`, and `configs/hardware.yaml`. Select a GPU configuration that can load the largest checkpoint. `configs/experiment.yaml` controls task conditions, token budgets, generation and cohort eligibility. Language-specific templates are in `configs/prompts.yaml`. The historical source release was HPLT 3.0. Check the recorded dataset manifest before interpreting a newly downloaded sample, particularly if you enable alternate sources. The release IDs and seeds constrain the procedure; new downloads, model revisions and inference environments can change the outputs.

```bash
python scripts/grid.py --config configs/grid.json --stage data --execute
python scripts/grid.py --config configs/grid.json --stage generate --execute
python scripts/grid.py --config configs/grid.json --stage cohort --execute
python scripts/grid.py --config configs/grid.json --stage score --execute
python scripts/grid.py --config configs/grid.json --stage evaluate --execute
```

Use an empty output tree for a new study. To continue an interrupted run, keep its inputs and configuration intact and rerun the interrupted stage. Run stages in order, one writer per output tree.

1. **Data.** Download and normalize each HPLT collection, filter and truncate by tokenizer length, assign calibration and test partitions, then combine the candidate window from each partition. The candidate buffer permits replacement of sources with incomplete outputs.
2. **Generate.** Five Base models produce direct continuations. Five Instruct models each produce prompted continuations and paraphrases. The runner writes one generation Parquet per configuration.
3. **Cohort.** Select sources with eligible outputs across all 15 configurations. The target is 1,000 calibration and 1,000 test sources in each of five collections. This yields 10,000 sources and 150,000 generated passages.
4. **Score.** Ten local scorers evaluate every eligible configuration, producing 150 scorer/configuration files in `outputs/study_qwen25_completed/scores/`. Continuation protocols include full-text, suffix-only and context-aligned scoring.
5. **Evaluate.** Fit orientations and thresholds on calibration sources, evaluate on test sources, and write metrics, paired error records and summaries. Check the cohort summary and `evaluation/evaluation_summary.json` before interpreting scores.

On a completed score tree, use the manuscript's original analysis entry points (primary analysis uses Linux file locking):

```bash
python run_study.py --config workflow.json --stage primary-analysis --execute
python run_study.py --config workflow.json --stage score-diagnostics --execute
python run_study.py --config workflow.json --stage interactions --execute
python run_study.py --config workflow.json --stage recalibration --execute
python run_study.py --config workflow.json --stage lexical --execute
python run_study.py --config workflow.json --stage dependence --execute
```

The default diagnostics expect the run directory specified in `analysis/configs/`. If you relocate the run, update these paths and `workflow.json` together. Run `score-diagnostics` before `dependence`. The latter checks its point estimates against `error_dependence.csv` from the same run. If you change the diagnostics output directory, update `baseline_estimates` in the dependence configuration. Use the frozen-score route to check the published numbers. Publication CSVs are fixed inputs for redrawing the manuscript and are not overwritten by a fresh experiment.

## Attribution and distribution

The scoring implementation is in `src/fdg_study/fdg.py`. Its underlying method is Bao et al., *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature*, ICLR 2024 ([paper](https://openreview.net/forum?id=Bpcgcr8E8Z)). See the [HPLT data release](https://hplt-project.org/datasets/v3.0) for corpus provenance. Model weights, raw text, local caches and generated study outputs are external to the Git checkout.
