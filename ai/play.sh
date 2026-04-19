#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec nix-shell \
  -p python3Packages.torch python3Packages.numpy \
  --run "python3 ai/play.py $*"
