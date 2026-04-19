#!/usr/bin/env bash
cd "$(dirname "$0")"

# Prioritize the virtual environment so gamspy and pandas are available.
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
    exec python3 server.py
else
    exec nix-shell -p python3Packages.flask --run "python3 server.py"
fi
