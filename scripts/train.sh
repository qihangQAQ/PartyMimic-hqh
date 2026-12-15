#!/bin/bash
# Train PartyMimic (the defaults of partymimic.train are the recipe).
# Usage: bash scripts/train.sh <log_dir> --robot g1mj --motion_dir <npz clips> [more train.py flags, e.g. --seed 1]
# About 31 min on one RTX 4090 for the default 12000 iterations. Python: $PYTHON, default "uv run python".
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=${1:?usage: bash scripts/train.sh <log_dir> [train.py flags]}; shift
mkdir -p "$LOG_DIR"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}  # the reference runs used 4 CPU threads
export PYTHONPATH=src
read -ra python_cmd <<< "${PYTHON:-uv run python}"
sink=(tee "$LOG_DIR/stdout.log")
live=0
if [[ -t 1 && ${TERM:-} != dumb ]]; then
  live=1
  sink=("${python_cmd[@]}" -u -m partymimic.training_console "$LOG_DIR/stdout.log")
fi
PARTYMIMIC_LIVE=$live "${python_cmd[@]}" -u -m partymimic.train --log_dir "$LOG_DIR" "$@" 2>&1 | "${sink[@]}"
