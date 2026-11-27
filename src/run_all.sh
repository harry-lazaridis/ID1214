#!/usr/bin/env bash
# Run the whole experiment: 3 configurations x 3 seeds, then evaluate and plot.
# Usage (from src/):  bash run_all.sh            (default 5M frames per run)
#                     bash run_all.sh 2000000    (smaller budget, quicker)
set -e
FRAMES=${1:-5000000}
PY=../venv/bin/python

for SEED in 0 1 2; do
    $PY train_neat.py --seed $SEED --frames $FRAMES
    $PY train_ppo.py --obs tiles  --seed $SEED --frames $FRAMES
    $PY train_ppo.py --obs pixels --seed $SEED --frames $FRAMES
done
$PY evaluate.py
$PY plot_results.py
