#!/usr/bin/env bash
# Reproduce every result and figure in this repository (~5 minutes).
set -euo pipefail
cd "$(dirname "$0")"
python src/run_all.py          # Part 1: synthetic events with ground truth
python src/part2_real_data.py  # Part 2: real nanopore DNA reads
