#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec nix-shell -p python3Packages.numpy python3Packages.pandas python3Packages.flask \
  --run "PYTHONPATH=vendor:\$PYTHONPATH python3 server.py"
