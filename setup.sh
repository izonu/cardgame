#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Installing gamspy dependencies into vendor/..."
nix-shell -p python3Packages.pip --run \
  "pip install gamspy --target vendor/ --quiet"
# Remove C-extension packages — provided by nix at runtime
rm -rf vendor/numpy* vendor/pandas* vendor/dateutil
echo "Done. Run ./run.sh to start the server."
