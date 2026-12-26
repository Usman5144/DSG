#!/usr/bin/env bash
# Run from any directory; the original study environment is used only for a stdlib audit.
set -u
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="${DSG_PROJECT:-$HOME/ACL2027/DSG/DSG_FULL_STUDY}"
RAW="${DSG_RAW:-$HOME/Downloads/DSG_RAW_INPUTS_10_GENERATORS.zip}"
CANON="${DSG_CANONICAL:-$PROJECT/results_api_full_queue_v1/DSG_CONSOLIDATED_10_GENERATORS.zip}"
WORK="${DSG_BASELINES_WORK:-$PROJECT/results_published_baselines_v1}"
BOOT="$PROJECT/.venv/bin/python"
mkdir -p "$WORK/logs" || exit 1
if ! mkdir "$WORK/.runlock" 2>/dev/null; then
  echo "Another launcher or stale lock exists: $WORK/.runlock. Check owner before removing."; exit 1
fi
echo "$$" > "$WORK/.runlock/pid"
trap 'rm -f "$WORK/.runlock/pid"; rmdir "$WORK/.runlock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > >(tee -a "$WORK/logs/launcher.log") 2>&1
echo "=== DSG published baseline supplement: $(date) ==="
[[ -x "$BOOT" && -f "$RAW" && -f "$CANON" ]] || { echo "Missing original interpreter or frozen archives. See README.";exit 1; }
"$BOOT" "$HERE/prepare.py" --raw "$RAW" --canonical "$CANON" --out "$WORK/inputs" || exit 1
# Keep all downloads and environments separate. No model inference service is used.
export HF_HOME="$WORK/hf-home" HF_HUB_CACHE="$WORK/hf" HUGGINGFACE_HUB_CACHE="$WORK/hf" TRANSFORMERS_CACHE="$WORK/hf"
export NLTK_DATA="$WORK/nltk_data" HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PIP_DISABLE_PIP_VERSION_CHECK=1 UV_PYTHON_INSTALL_DIR="$WORK/python" UV_CACHE_DIR="$WORK/uv-cache"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
unset OPENAI_API_KEY ANTHROPIC_API_KEY GOOGLE_API_KEY GEMINI_API_KEY HF_TOKEN
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
if [[ ! -x "$WORK/bootstrap/bin/uv" ]]; then
  "$BOOT" -m venv "$WORK/bootstrap" && "$WORK/bootstrap/bin/python" -m pip install 'uv==0.7.13' || exit 1
fi
UV="$WORK/bootstrap/bin/uv"
MODERN="$WORK/modern/bin/python"
LEGACY="$WORK/legacy/bin/python"
setup_modern() {
  if [[ ! -f "$WORK/modern_pip_freeze.txt" ]]; then
    [[ -x "$MODERN" ]] || "$UV" venv --python 3.11 --seed "$WORK/modern" || return 1
    "$MODERN" -m pip install -r "$HERE/requirements-modern.txt" || return 1
    "$MODERN" -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab || return 1
    "$MODERN" -m pip check || return 1
    "$MODERN" -m pip freeze > "$WORK/modern_pip_freeze.txt.tmp" && mv "$WORK/modern_pip_freeze.txt.tmp" "$WORK/modern_pip_freeze.txt" || return 1
  else
    "$MODERN" -m pip freeze > "$WORK/modern_current.txt" && cmp -s "$WORK/modern_pip_freeze.txt" "$WORK/modern_current.txt" || { echo "Modern environment changed"; return 1; }
  fi
}
setup_legacy() {
  if [[ ! -f "$WORK/legacy_pip_freeze.txt" ]]; then
    [[ -x "$LEGACY" ]] || "$UV" venv --python 3.10 --seed "$WORK/legacy" || return 1
    "$LEGACY" -m pip install -c "$HERE/constraints-align.txt" "$WORK/code/align" || return 1
    "$LEGACY" -m pip install 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl' || return 1
    "$LEGACY" -m pip check || return 1
    "$LEGACY" -m pip freeze > "$WORK/legacy_pip_freeze.txt.tmp" && mv "$WORK/legacy_pip_freeze.txt.tmp" "$WORK/legacy_pip_freeze.txt" || return 1
  else
    "$LEGACY" -m pip freeze > "$WORK/legacy_current.txt" && cmp -s "$WORK/legacy_pip_freeze.txt" "$WORK/legacy_current.txt" || { echo "Legacy environment changed";return 1; }
  fi
}
run_method() {
  local name="$1" py="$2"
  echo "=== $name: stage + checkpointed local scoring ==="
  "$MODERN" "$HERE/stage.py" "$name" "$WORK" || return 1
  if [[ "$name" == align ]]; then setup_legacy || return 1; fi
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 "$py" -u "$HERE/score.py" "$name" "$WORK" --device cpu || return 1
  # The official BARTScore implementation can exit without an error on RuntimeError.
  # Never interpret the shell code alone as completion.
  "$BOOT" - "$WORK/$name.sqlite3" <<'PY'
import sqlite3,sys
with sqlite3.connect(sys.argv[1]) as c:
    n=c.execute("select count(*) from scores").fetchone()[0]
    if n!=6513: raise SystemExit(f"INCOMPLETE: {n}/6513")
    print(f"PASS: ledger has {n} rows")
PY
}
# All methods isolated in sequence for the 24GB Mac. Failed methods are reported;
# remaining methods continue. All scores are committed in groups of four.
setup_modern || { echo "BLOCKED: modern setup failed; no scoring started. Preserve logs.";exit 1; }
fails=0
run_method mini "$MODERN" || { echo "INCOMPLETE: mini";fails=$((fails+1)); }
run_method bart "$MODERN" || { echo "INCOMPLETE: bart";fails=$((fails+1)); }
run_method align "$LEGACY" || { echo "INCOMPLETE: align";fails=$((fails+1)); }
echo "=== supplementary analysis ==="
"$MODERN" "$HERE/analyze.py" "$WORK" || { echo "Analysis failed; preserve scores.";exit 1; }
"$BOOT" "$HERE/export_results.py" "$WORK" --out "$HOME/Downloads/DSG_PUBLISHED_BASELINES_RESULTS.zip" || exit 1
if [[ "$fails" -ne 0 ]]; then
  echo "PARTIAL: $fails methods not complete. Upload results ZIP; no primary changes."
  exit 1
fi
echo "PASS: all 3 published baselines and matched supplement."
