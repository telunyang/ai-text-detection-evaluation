# AI Text Detection Across Local Scoring Models and Calibration Settings

![원은 원문, 마름모는 생성문을 뜻합니다. 채점 모델을 바꾸면 두 글의 점수 순서가 바뀔 수 있습니다. 보정 자료로 판정 방향과 임곗값을 정한 뒤 별도의 테스트 자료에서 오탐, 미탐, 여러 모델이 함께 놓친 사례를 비교합니다.](assets/scoring-and-calibration.png)

[![DOI: 10.5281/zenodo.24862359](https://zenodo.org/badge/DOI/10.5281/zenodo.24862359.svg)](https://doi.org/10.5281/zenodo.24862359)

[English](README.md) · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

[Replication data · v1.0.0](https://github.com/telunyang/ai-text-detection-evaluation/releases/tag/v1.0.0)

원은 원문, 마름모는 생성문을 뜻합니다. 채점 모델을 바꾸면 두 글의 점수 순서가 바뀔 수 있습니다. 보정 자료로 판정 방향과 임곗값을 정한 뒤 별도의 테스트 자료에서 오탐, 미탐, 여러 모델이 함께 놓친 사례를 비교합니다.

Te-Lun Yang, Ping Yang, Meng-Tsung Tsai, Yuen-Hsien Tseng

같은 글이라도 점수를 매기는 로컬 모델이나 판정 임곗값을 정하는 자료가 달라지면 탐지 결과가 얼마나 바뀔까요? 이 연구에서는 HPLT의 다섯 언어 자료, 15가지 생성 조건, 열 개의 채점 모델을 비교했습니다. 아래 명령은 저장소의 최상위 디렉터리에서 실행합니다.

## 1. CPU에서 논문 그림과 표 재현하기

Python 3.12를 권장합니다. 다음은 Linux 또는 WSL용 명령입니다. Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`로 환경을 활성화하세요. 그림과 표를 만들거나 기존 평가를 집계하려면 저장소에 포함된 CSV만 있으면 됩니다.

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

결과 그림 2–4은 `publication/generated/`에 600 dpi PNG, PDF, SVG로 저장됩니다. 출력 표 I과 II는 본문의 표 1과 2에 해당합니다. 본문 표 3은 LaTeX에 작성된 보고 항목 제안입니다. 출력 표 III과 부록용 IV–XI는 본문 표 4–12에 해당합니다. 표 13과 14는 2절의 자료를, 표 15는 3절의 평가 점수를 사용합니다.

## 2. 보관된 점수에서 통계 다시 계산하기

논문과 함께 제공되는 `supplementary_materials.zip`을 저장소 최상위에 놓으세요. 압축을 풀기 전에 `sha256sum supplementary_materials.zip` 또는 PowerShell의 `Get-FileHash supplementary_materials.zip`을 실행하여 아래 SHA-256과 대조하세요.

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

셸 스크립트는 Linux 또는 WSL에서 실행하세요. 파일 검증은 재계산 전에 수행합니다. 분석에서는 원문을 단위로 5,000회 재표집합니다. `tables/00_audit/`에는 1,750개 조건의 지표가 있고, 이어지는 폴더에는 이어쓰기 비교, 공통 탐지 실패, 품질, 보정 조건 변경 결과가 있습니다. 보정 단계의 목표 거짓양성률이 1%일 때 바꿔 쓴 글 25,000건 중 13,384건을 모든 모델이 놓쳤습니다. 보정에서 한 작업 유형을 제외해도 750개 조건 중 715개에서 참양성률이 같았습니다. 69개 조건의 공동 재보정 분석에는 전체 점수 파일이 필요합니다.

## 3. 기존 평가 집계 및 독립 평가 수행하기

`judge/ratings.csv`로 두 평가자의 결과를 다시 집계할 수 있습니다. 새로 평가하려면 수치 자료의 압축을 푼 다음, 사용하지 않은 파일 이름으로 375개 문항을 내보내세요.

```bash
python judge/review.py --config judge/config.json prepare --output outputs/judge/requests.jsonl
```

두 평가자에게 같은 문항을 개별적으로 제공합니다. 평가자는 원문, 바꿔 쓴 글, 대상 언어, 평가 기준만 봅니다. 기존 평가 모델은 `gpt-6.2-sol`과 `gpt-6-astra`이며 추론 설정은 모두 medium이었습니다. 새 평가에서는 모델 식별자, 설정, 날짜, 지시문, 원래 응답을 기록하세요.

```bash
python judge/review.py --config judge/config.json compare --responses outputs/judge/first.jsonl outputs/judge/second.jsonl
```

각 JSONL 파일에는 동일한 375개의 고유 `case_id`가 있어야 합니다. `ratings`의 `meaning`, `completeness`, `facts`, `language`, `readability`마다 정수 0–2 또는 `"NA"`와 판단 근거 `evidence`를 기록합니다. 세 가지 선별 기준에서 모든 모델이 놓친 건수는 무작위 표본에서 132/250, 8/10, 1/1이고, 특정 위험 사례를 고른 표본에서는 76/125, 4/4, 1/1입니다. 선형 가중 κ는 무작위 표본만 사용하며 평가할 수 없는 쌍은 항목별로 제외합니다.

## 4. 원자료로 전체 실험 실행하기

Linux 또는 WSL, 호환되는 CUDA와 PyTorch, 가장 큰 모델을 올릴 수 있는 GPU, HPLT 3.0과 토크나이저 및 모델 가중치에 대한 접근 권한이 필요합니다. 먼저 실행 계획을 출력합니다.

```bash
python -m pip install -e ".[inference,analysis,test]"
python scripts/grid.py --config configs/grid.json --stage all > grid-plan.jsonl
```

`configs/`에서 `grid.json`, `datasets.yaml`, `hardware.yaml`, `experiment.yaml`, `prompts.yaml`과 `local_models/`의 열 개 설정을 확인하세요. 새 실험은 빈 출력 디렉터리에서 시작하고 다음 순서로 실행합니다. 중단된 단계를 다시 시작할 때는 입력과 설정을 유지하세요.

```bash
python scripts/grid.py --config configs/grid.json --stage data --execute
python scripts/grid.py --config configs/grid.json --stage generate --execute
python scripts/grid.py --config configs/grid.json --stage cohort --execute
python scripts/grid.py --config configs/grid.json --stage score --execute
python scripts/grid.py --config configs/grid.json --stage evaluate --execute
```

각 언어에서 보정용과 테스트용 원문을 각각 1,000개씩 선정합니다. 다섯 Base 모델은 이어쓰기를 수행하고 다섯 Instruct 모델은 지시문에 따른 이어쓰기와 바꿔쓰기를 수행합니다. 원문 10,000개에서 얻은 생성문 150,000개를 열 모델로 채점한 뒤 보정 자료로 정한 판정 규칙을 테스트 자료에서 평가합니다. 표본 요약과 `evaluation/evaluation_summary.json`을 확인한 다음 아래 분석을 실행하세요.

```bash
python run_study.py --config workflow.json --stage primary-analysis --execute
python run_study.py --config workflow.json --stage score-diagnostics --execute
python run_study.py --config workflow.json --stage interactions --execute
python run_study.py --config workflow.json --stage recalibration --execute
python run_study.py --config workflow.json --stage lexical --execute
python run_study.py --config workflow.json --stage dependence --execute
```

먼저 `score-diagnostics`를 실행하세요. 이어서 `dependence`는 같은 실행에서 생성한 `error_dependence.csv`로 점추정치를 검증합니다. 진단 결과의 출력 경로를 바꾸면 의존성 분석 설정의 `baseline_estimates`도 수정하세요.

출력 경로를 바꾸면 `analysis/configs/`와 `workflow.json`도 함께 수정하세요. 주요 분석은 Linux 파일 잠금을 사용합니다. 자료나 모델 버전, 실행 환경이 달라지면 새로 생성한 글도 달라질 수 있습니다. 논문 수치를 확인하려면 2절의 보관 점수를 사용하세요.

채점 구현은 `src/fdg_study/fdg.py`에 있습니다. [Fast-DetectGPT (ICLR 2024)](https://openreview.net/forum?id=Bpcgcr8E8Z) · [HPLT 3.0](https://hplt-project.org/datasets/v3.0)
