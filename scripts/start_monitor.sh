#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CLOUDSDK_CONFIG="${CLOUDSDK_CONFIG:-$HOME/.config/clinical-ears-gcloud}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=-1
exec .venv/bin/python -m dashboard.monitor_live --start "$@"
