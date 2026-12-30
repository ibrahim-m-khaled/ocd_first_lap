#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HOMEBREW_NO_AUTO_UPDATE=1
# Do not upgrade a working ffmpeg just to build the simulation.
for formula in cmake eigen boost pybind11 ffmpeg python@3.12; do
  brew list --versions "$formula" >/dev/null 2>&1 || brew install "$formula"
done
PYTHON="${PYTHON:-$(brew --prefix python@3.12)/bin/python3.12}"
if [ ! -x .venv/bin/python ]; then
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 12), "This project requires Python 3.12; select a compatible venv."'
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
mkdir -p vendor results
if [ ! -d vendor/Open-Car-Dynamics/.git ]; then
  git clone --recursive https://github.com/TUMFTM/Open-Car-Dynamics.git vendor/Open-Car-Dynamics
fi
if [ -n "$(git -C vendor/Open-Car-Dynamics status --porcelain)" ]; then
  echo "vendor/Open-Car-Dynamics has local changes; preserve them before setup." >&2
  exit 1
fi
# Our OCD changes live on branch ocd-first-lap = pinned commit + patches/*.patch, rebuilt here.
OCD=vendor/Open-Car-Dynamics OCD_PIN=94f8fb187fb0ed22bba1d809bd74f66d1ff75af4 OCD_BRANCH=ocd-first-lap
shopt -s nullglob; PATCHES=(patches/*.patch); shopt -u nullglob
patched_tree() {  # tree of pin + patches, built in a throwaway index (no checkout)
  local index; index=$(mktemp)
  GIT_INDEX_FILE=$index git -C $OCD read-tree $OCD_PIN
  for patch in "${PATCHES[@]}"; do GIT_INDEX_FILE=$index git -C $OCD apply --cached "$PWD/$patch"; done
  GIT_INDEX_FILE=$index git -C $OCD write-tree; rm -f "$index"
}
if git -C $OCD rev-parse -q --verify $OCD_BRANCH >/dev/null && \
   [ "$(git -C $OCD rev-parse "$OCD_BRANCH^{tree}")" != "$(patched_tree)" ]; then
  echo "$OCD branch $OCD_BRANCH differs from pin + patches/; run scripts/export_patches.sh first." >&2
  exit 1
fi
if [ "$(git -C $OCD branch --show-current)" != $OCD_BRANCH ] || \
   [ "$(git -C $OCD rev-list --count $OCD_PIN..HEAD)" != "${#PATCHES[@]}" ]; then
  git -C $OCD checkout -q -B $OCD_BRANCH $OCD_PIN
  for patch in "${PATCHES[@]}"; do
    git -C $OCD -c user.name=ocd_first_lap -c user.email=ocd_first_lap@localhost \
      am -q --committer-date-is-author-date "$PWD/$patch"
  done
fi
git -C $OCD submodule update --init --recursive
if [ ! -d vendor/racetrack-database/.git ]; then
  git clone --depth 1 https://github.com/TUMFTM/racetrack-database.git vendor/racetrack-database
fi
git -C vendor/racetrack-database cat-file -e e59595d1f3573b30d1ded6a08984935b957688e0^{commit} 2>/dev/null || \
  git -C vendor/racetrack-database fetch --depth 1 origin e59595d1f3573b30d1ded6a08984935b957688e0
if [ -n "$(git -C vendor/racetrack-database status --porcelain)" ]; then
  echo "vendor/racetrack-database has local changes; preserve them before setup." >&2
  exit 1
fi
git -C vendor/racetrack-database checkout e59595d1f3573b30d1ded6a08984935b957688e0
