#!/bin/bash
# Reproducible, local-only Python environment for either Apple Silicon Mac.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Use an Apple Silicon macOS terminal running natively (not under Rosetta)." >&2
  exit 1
fi
if [[ ! -f requirements.txt ]]; then
  echo "requirements.txt is missing from this project." >&2
  exit 1
fi

export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_CACHE_DIR="$project_dir/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$project_dir/.cache/python"
export PIP_CACHE_DIR="$project_dir/.cache/pip"
export PYTHONDONTWRITEBYTECODE=1
export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1

requirements_file="requirements.txt"
if [[ -f requirements.lock.txt ]]; then requirements_file="requirements.lock.txt"; fi

uv_bin="$(command -v uv || true)"
if [[ -z "$uv_bin" && -x "$HOME/.local/bin/uv" ]]; then
  uv_bin="$HOME/.local/bin/uv"
fi

python_is_compatible() {
  "$1" -c 'import platform, sys; sys.exit(0 if platform.machine() == "arm64" and (3, 11) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null
}

if [[ -e .venv && ! -x .venv/bin/python ]]; then
  echo "An incomplete or copied .venv exists. Move it aside and rerun; environments must be recreated per Mac." >&2
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  python_bin="${CE_PYTHON:-}"
  if [[ -n "$python_bin" ]]; then
    if ! python_is_compatible "$python_bin"; then
      echo "CE_PYTHON must point to a native arm64 Python 3.11 or 3.12 interpreter." >&2
      exit 1
    fi
    "$python_bin" -m venv .venv
  elif [[ -n "$uv_bin" ]]; then
    # Explicit Python version avoids the legacy project's .python-version/lockfile.
    "$uv_bin" venv --python 3.11 .venv
  else
    for candidate in python3.11 python3.12 python3; do
      candidate_bin="$(command -v "$candidate" || true)"
      if [[ -n "$candidate_bin" ]] && python_is_compatible "$candidate_bin"; then
        python_bin="$candidate_bin"
        break
      fi
    done
    if [[ -z "$python_bin" ]]; then
      echo "Install uv or native Python 3.11/3.12 first (see docs/SETUP.md), then rerun." >&2
      exit 1
    fi
    "$python_bin" -m venv .venv
  fi
fi

if ! python_is_compatible "$project_dir/.venv/bin/python"; then
  echo "Existing .venv is incompatible. Move it aside, then recreate it with native Python 3.11/3.12." >&2
  exit 1
fi

memory_status=0
.venv/bin/python scripts/check_memory.py --fail-on-pressure || memory_status=$?
if [[ "$memory_status" -eq 2 ]]; then
  echo "Memory pressure is elevated. Stop the workload you started and rerun setup after it recovers." >&2
  exit 2
elif [[ "$memory_status" -ne 0 ]]; then
  echo "Memory pressure is unavailable here; use Activity Monitor's Memory tab during setup." >&2
fi
if [[ -n "$uv_bin" ]]; then
  "$uv_bin" pip install --python .venv/bin/python --only-binary=:all: -r "$requirements_file"
else
  .venv/bin/python -m pip install --only-binary=:all: -r "$requirements_file"
fi

.venv/bin/python -m pip check 2>/dev/null || {
  # uv-created environments need not contain pip.
  if [[ -n "$uv_bin" ]]; then
    "$uv_bin" pip check --python .venv/bin/python
  else
    exit 1
  fi
}
echo "Environment installed. Run .venv/bin/python scripts/fetch_backbone.py, then .venv/bin/python -m clinical_ears doctor."
echo "Setup complete. In VS Code select .venv/bin/python, then use Terminal > Run Task > Clinical Ears."
