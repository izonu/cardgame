#!/usr/bin/env bash
cd "$(dirname "$0")"
exec nix-shell -p python3Packages.flask --run "python3 server.py"
