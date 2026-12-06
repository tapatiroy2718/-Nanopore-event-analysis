#!/usr/bin/env bash
# Reproduce every result and figure in this repository.
set -euo pipefail
cd "$(dirname "$0")"
python src/run_all.py
