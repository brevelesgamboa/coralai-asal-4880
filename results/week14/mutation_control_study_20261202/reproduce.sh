#!/bin/sh
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$repo_dir"
python_bin=${CORALAI_PYTHON:-.venv/bin/python}
out_dir=${1:?Pass fresh output directory}
raw_dir=${2:?Pass fresh raw directory}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1 MPLBACKEND=Agg
"$python_bin" scripts/mutation_control_study.py prepare --output-dir "$out_dir" --raw-dir "$raw_dir"
"$python_bin" scripts/mutation_control_study.py run --output-dir "$out_dir"
"$python_bin" scripts/mutation_control_study.py analyze --output-dir "$out_dir"
