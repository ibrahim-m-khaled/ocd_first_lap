#!/usr/bin/env bash
# Requires bootstrap.sh and build.sh first. Default rendering includes Shanghai only.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python first_lap.py --smoke
for track in Shanghai Monza Spa; do
  .venv/bin/python first_lap.py --track "$track"
  .venv/bin/python plot_lap.py --track "$track"
done
.venv/bin/python animate_lap.py --track Shanghai
.venv/bin/python scripts/validate_results.py
