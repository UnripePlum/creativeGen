#!/bin/bash
# Write-up 2.4 table: draw the fruits listed in experiment.colour_table of the config with the stage-2 and the
# stage-1 checkpoint (folders experiment.colour_table.stages), then measure them (scripts/colour_table.py).
# Needs README steps 1 and 4 first. Run from the code folder:  bash scripts/colour_table.sh
set -euo pipefail
EXP="${1:-configs/stripes/wavepix_fruit.yaml}"
T="uv run --frozen python scripts/colour_table.py --exp $EXP"
F=$($T --faces | tail -n 1)
S1=$($T --folder "stage 1" | tail -n 1)
S2=$($T --folder "stage 2" | tail -n 1)
uv run --frozen python scripts/barpix_sample.py --exp "$EXP" \
  experiment.apply.output_subdir=$S2 "experiment.apply.only=[$F]"
uv run --frozen python scripts/barpix_sample.py --exp "$EXP" \
  experiment.output_subdir=stripes/wavepix_final experiment.apply.output_subdir=$S1 \
  "experiment.apply.only=[$F]"
$T
