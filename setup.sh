#!/usr/bin/env bash
# One command: dependencies -> native build -> smoke test -> lap -> plot -> replay.
set -euo pipefail
cd "$(dirname "$0")"
./scripts/bootstrap.sh
./scripts/build.sh
.venv/bin/python first_lap.py --smoke
.venv/bin/python first_lap.py --track "${1:-Shanghai}"
.venv/bin/python plot_lap.py --track "${1:-Shanghai}"
.venv/bin/python animate_lap.py --track "${1:-Shanghai}"
