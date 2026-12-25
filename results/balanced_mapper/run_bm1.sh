#!/bin/bash
# Balanced mapper bm1: waits for the GPU driver and the yaw estimator, then evaluates the linear start,
# trains bm1 (8000 steps, bs 8) and evaluates it. Student runs are started separately after looking at the grids.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
until nvidia-smi > /dev/null 2>&1 && [ -f results/balanced_mapper/yaw_net.pt ]; do sleep 60; done
echo "=== bm1 start $(date)" >> results/scratch/run_scratch.log
python -u balanced_mapper.py eval --linear > results/balanced_mapper/eval_linear.log 2>&1
python -u balanced_mapper.py train --name bm1 > results/balanced_mapper/bm1.log 2>&1 || { echo "=== bm1 FAILED $(date)" >> results/scratch/run_scratch.log; exit 1; }
echo "=== bm1 done $(date)" >> results/scratch/run_scratch.log
