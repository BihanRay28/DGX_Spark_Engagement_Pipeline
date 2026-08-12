#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_GROUP="${RUN_GROUP:-$(date +%Y%m%d_%H%M%S)}"

for experiment in a1 a2 a3; do
  "${PYTHON_BIN}" -m src.train \
    --experiment "${experiment}" \
    --run-name "${experiment}_regularized_15f_${RUN_GROUP}" \
    --resume none \
    "$@"
done
