#!/bin/bash
# bm2: bm1 + relative age targets (+-35 y), colour-statistics, W-prior, background LPIPS, mouth/teeth kept.
# Waits for the bm1 job (run_bm1.sh) to finish, then trains bm2 and re-evaluates linear / bm1 / bm2 on the same
# relative targets (--rel_age 35) so all three are comparable.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export OPENBLAS_CORETYPE=SkylakeX     # numpy 1.23 OpenBLAS auto-picks a broken kernel on this Xeon (wrong eigh/solve)
while pgrep -f "run_bm1.sh" > /dev/null; do sleep 60; done
echo "=== bm2 start $(date)" >> results/scratch/run_scratch.log
python -u balanced_mapper.py train --name bm2 --rel_age 35 --l_color 1 --l_wprior 1 --l_lpips_bg 0.5 --attr_extra --l_attr 2 \
    > results/balanced_mapper/bm2.log 2>&1 || { echo "=== bm2 FAILED $(date)" >> results/scratch/run_scratch.log; exit 1; }
python -u balanced_mapper.py eval --linear --rel_age 35 > results/balanced_mapper/eval_linear_rel35.log 2>&1
python -u balanced_mapper.py eval --name bm1 --rel_age 35 > results/balanced_mapper/eval_bm1_rel35.log 2>&1
python -u balanced_mapper.py eval --name bm2 --rel_age 35 > results/balanced_mapper/eval_bm2_rel35.log 2>&1
echo "=== bm2 done $(date)" >> results/scratch/run_scratch.log
