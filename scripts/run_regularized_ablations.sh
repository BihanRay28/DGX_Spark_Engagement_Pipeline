#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_GROUP="${RUN_GROUP:-$(date +%Y%m%d_%H%M%S)}"
read -r -a experiment_list <<< "${EXPERIMENTS:-a1 a2 a3}"

for experiment in "${experiment_list[@]}"; do
  case "${experiment}" in
    a1|a2|a3) ;;
    *)
      echo "Unsupported experiment '${experiment}'. Choose from: a1 a2 a3." >&2
      exit 2
      ;;
  esac
  "${PYTHON_BIN}" -m src.train \
    --experiment "${experiment}" \
    --run-name "${experiment}_regularized_10f_${RUN_GROUP}" \
    --resume none \
    "$@"
done
