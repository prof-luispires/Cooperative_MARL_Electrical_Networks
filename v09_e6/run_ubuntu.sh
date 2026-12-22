#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Install isolated Python 3.12 without modifying Ubuntu system Python; no sudo/nvcc.
if ! command -v uv >/dev/null; then
  command -v curl >/dev/null || { echo "curl is required to install uv."; exit 1; }
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.12
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
baseline=0; cpu=0; dry=0; smoke=0
for arg in "$@"; do
  case "$arg" in --baseline-only) baseline=1;; --cpu) cpu=1;; --dry-run) dry=1;; --smoke) smoke=1;; esac
done
if [[ "$dry" == 1 ]]; then
  .venv/bin/python run_v09.py --workers "${WORKERS:-20}" "$@"
  exit 0
fi
{ lscpu; free -h; cat /etc/os-release; nvidia-smi || true; df -h .; } > hardware_info.txt 2>&1
if [[ "$baseline" == 0 ]]; then
  if [[ "$cpu" == 1 ]]; then
    uv pip install --python .venv/bin/python 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
  else
    uv pip install --python .venv/bin/python 'torch==2.7.1+cu128' --index-url https://download.pytorch.org/whl/cu128
    .venv/bin/python gpu_probe.py
    .venv/bin/python - <<'PY'
import json
p=json.load(open("gpu_probe.json"))
assert p["devices"] and all(d["ok"] for d in p["devices"]), "CUDA probe failed. Check NVIDIA driver; --cpu is explicit fallback."
PY
  fi
fi
uv pip freeze --python .venv/bin/python > environment.txt
.venv/bin/python run_v09.py --workers "${WORKERS:-20}" "$@" 2>&1 | tee execution.log
archive=RESULTS_FOR_ANALYSIS.zip
if [[ "$smoke" == 1 ]]; then archive=RESULTS_SMOKE.zip; elif [[ "$baseline" == 1 ]]; then archive=RESULTS_BASELINE_ONLY.zip; fi
# Include complete final log, after successful execution.
.venv/bin/python - "$archive" <<'PY'
import sys,zipfile
with zipfile.ZipFile(sys.argv[1],"a",zipfile.ZIP_DEFLATED) as z:
 z.write("execution.log","execution_final.log")
with zipfile.ZipFile(sys.argv[1]) as z:
 assert z.testzip() is None
PY
echo "E6 results: $archive"
