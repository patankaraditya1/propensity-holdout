#!/usr/bin/env bash
# Run the full pipeline in order. Stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for s in 01_download 02_validate 03_eda 04_split 05_train 06_evaluate 07_holdout 08_stats_power 09_uplift; do
  echo "=== $s ==="
  $PY scripts/$s.py
done
$PY -m pytest -q
