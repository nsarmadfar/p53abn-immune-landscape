#!/usr/bin/env bash
# Runs the whole analysis from simulated data to figures (about 10 minutes on a laptop CPU)
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_simulate_data.py
python scripts/02_map_cells_scanvi.py
python scripts/03_immune_status.py
python scripts/04_signatures_vs_immune.py
