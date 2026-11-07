#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <results-root> <output-directory>" >&2
  exit 2
fi
python scripts/export_tables.py --results-root "$1" --output "$2"
