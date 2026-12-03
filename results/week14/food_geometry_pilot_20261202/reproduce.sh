#!/bin/sh
# Launches exactly the six predefined simulations, then exports their saved states.
set -eu
repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
cd "$repo_dir"
python_bin=${CORALAI_PYTHON:-.venv/bin/python}
protocol_dir=${1:?Pass a fresh protocol/output directory}
raw_dir=${2:?Pass a fresh raw-recording directory}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TI_CPU_MAX_NUM_THREADS=1
"$python_bin" scripts/food_geometry_pilot.py prepare --output-dir "$protocol_dir" --raw-dir "$raw_dir"
"$python_bin" scripts/food_geometry_pilot.py run --output-dir "$protocol_dir"
"$python_bin" scripts/food_geometry_pilot.py analyze --output-dir "$protocol_dir"
