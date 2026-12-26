#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${DSG_PYTHON:-$HOME/ACL2027/DSG/DSG_FULL_STUDY/.venv/bin/python}"
OUT="${DSG_P1_OUT:-$HOME/Downloads/DSG_P1_DISTILROBERTA_RESULTS}"
mkdir -p "$OUT"
export HF_HUB_DOWNLOAD_TIMEOUT=300 HF_HUB_ETAG_TIMEOUT=120
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
"$PY" -u "$HERE/run.py" --out "$OUT" --pilot --threads 4 --device cpu 2>&1 | tee -a "$OUT/pilot.log"
"$PY" -u "$HERE/run.py" --out "$OUT" --offline --threads 4 --device cpu 2>&1 | tee -a "$OUT/run.log"
"$PY" -u "$HERE/analyze.py" --out "$OUT" | tee -a "$OUT/analysis.log"
"$PY" "$HERE/export.py" --out "$OUT"
