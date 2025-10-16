#!/usr/bin/env bash
set -euo pipefail

# Resolve to the directory containing this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# If arguments are provided, run in pass-through mode
if [[ $# -gt 0 ]]; then
  exec "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/main.py" extract-ds "$@"
fi

# Iterative mode: run for a predefined list of project IDs
PROJECT_IDS=(
  cmbhxm0p50pix07ybfyj2elqw
  cmc241qwq019x07217l05apeb
  cmcneoaqc0gcj07zb81kzdr6r
)

DATA_DIR="/data/labelbox"
mkdir -p "$DATA_DIR"

for pid in "${PROJECT_IDS[@]}"; do
  in_json="${DATA_DIR}/${pid}_export.json"
  echo "[RUN] Extracting CSV for ${pid}: ${in_json} -> ${DATA_DIR}"
  "${PYTHON_BIN:-python3}" "$SCRIPT_DIR/main.py" extract-ds --input-json "$in_json" --output-csv "$DATA_DIR" "$@"
done
