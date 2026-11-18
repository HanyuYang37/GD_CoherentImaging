#!/bin/bash
# Reuse the Figure 1 submission/selection/plot pipeline with independent inputs.
set -euo pipefail
export RUN_PREFIX=${RUN_PREFIX:-figure1_binary_L4_sigma64_grid20_20261118}
export CONFIG_DIR=configs/figure1_binary
exec bash scripts/figure1_ginsburg.sh "$@"
