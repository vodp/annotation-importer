#!/usr/bin/env bash
set -euo pipefail

# Resolve to the directory containing this script and exec main.py import-ds, forwarding all args
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -gt 0 ]]; then
  exec "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/main.py" import-ds "$@"
fi

# Iterative mode: run for a predefined list of project IDs
PROJECT_IDS=(
  cmbhxm0p50pix07ybfyj2elqw
  cmc241qwq019x07217l05apeb
  cmcneoaqc0gcj07zb81kzdr6r
)

OUTPUT_DIR="/data/labelbox"

for pid in "${PROJECT_IDS[@]}"; do
  echo "[RUN] Importing project ${pid} -> ${OUTPUT_DIR}"
  "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/main.py" import-ds --project-id "$pid" --output-dir "$OUTPUT_DIR" --override "$@"
done
