#!/usr/bin/env bash
# Capture a JSON hardware/software report. Usage: scripts/check_host.sh [output.json]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -ge 1 ]]; then
  python3 "$ROOT/analysis/hardware.py" --output "$1"
  echo "Wrote hardware report to $1"
else
  python3 "$ROOT/analysis/hardware.py"
fi
