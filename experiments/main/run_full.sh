#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-local}"
if [[ "$MODE" != local && "$MODE" != gateway ]]; then echo 'Usage: bash run_full.sh [local|gateway] [output directory]'; exit 2; fi
OUT="${2:-$PWD/results_full_$MODE}"
PY="${DSG_PYTHON:-python3}"
if [[ ! -x .venv/bin/python ]]; then "$PY" -m venv .venv; fi
. .venv/bin/activate
# Dependencies are frozen in the run manifest on first use. Do not upgrade them on resume.
if [[ ! -f .venv/.dsg_ready ]]; then
  python -m pip install -r requirements.txt
  touch .venv/.dsg_ready
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
python -u experiment.py --mode "$MODE" --out "$OUT"
# Minimal shareable archive excludes source documents and response texts, gateway credentials, and raw DB.
python - "$OUT" <<'PY'
import sys,zipfile
from pathlib import Path
p=Path(sys.argv[1]);z=p/'DSG_FULL_STUDY_RESULTS.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for q in [p/'dataset_manifest.json',p/'model_manifest.json',p/'run_manifest.json',p/'generation_resources.jsonl',*sorted((p/'analysis').glob('*'))]:
  if q.is_file():f.write(q,str(q.relative_to(p)))
print('Results archive:',z)
PY
