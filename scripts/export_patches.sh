#!/usr/bin/env bash
# Export the commits on the OCD branch ocd-first-lap (on top of the pinned commit) to patches/.
set -euo pipefail
cd "$(dirname "$0")/.."
OCD=vendor/Open-Car-Dynamics OCD_PIN=94f8fb187fb0ed22bba1d809bd74f66d1ff75af4
rm -f patches/*.patch
git -C $OCD format-patch -q --no-signature -o "$PWD/patches" $OCD_PIN..ocd-first-lap
ls patches/
