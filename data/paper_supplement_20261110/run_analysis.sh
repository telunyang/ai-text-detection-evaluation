#!/usr/bin/env bash
set -euo pipefail
SUPPLEMENT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python "$SUPPLEMENT_DIR/scripts/analyze.py" --replicates 5000 --seed 20261110
python "$SUPPLEMENT_DIR/scripts/build_report.py"
python -m pytest -q -p no:cacheprovider "$SUPPLEMENT_DIR/tests"
