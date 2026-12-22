#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if ! command -v uv >/dev/null; then
  if ! command -v curl >/dev/null; then echo 'curl required'; exit 1; fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.12
uv venv --allow-existing --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
{ lscpu; free -h; cat /etc/os-release; nvidia-smi || true; df -h .; } > hardware_info.txt 2>&1
if [[ "${GPU_PROBE:-1}" == 1 ]]; then
  if uv pip install --python .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128; then
    .venv/bin/python gpu_probe.py || echo 'GPU probe failed; CPU experiments remain available'
  else echo 'PyTorch installation failed; CPU experiments remain available'; fi
fi
uv pip freeze --python .venv/bin/python > environment.txt
.venv/bin/python run_v08.py --workers "${WORKERS:-20}" "$@" 2>&1 | tee execution.log
.venv/bin/python -c 'import zipfile; z=zipfile.ZipFile("RESULTS_FOR_ANALYSIS.zip","a"); z.write("execution.log","execution_final.log"); z.close()'
