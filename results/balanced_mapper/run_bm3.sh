#!/bin/bash
# bm3 = bm2 + MouthNet preservation + mouth direction projected out of the linear age step; then rel35 evals of all
cd "$(dirname "$0")/../.."; source .venv/bin/activate
export OPENBLAS_CORETYPE=SkylakeX
echo "=== bm3 start $(date)" >> results/scratch/run_scratch.log
python -u balanced_mapper.py train --name bm3 --rel_age 35 --l_color 1 --l_wprior 1 --l_lpips_bg 0.5 --attr_extra --l_attr 2 \
    --l_mouth 1 --orth_mouth > results/balanced_mapper/bm3.log 2>&1 || { echo "=== bm3 FAILED $(date)" >> results/scratch/run_scratch.log; exit 1; }
python -u balanced_mapper.py eval --linear --rel_age 35 > results/balanced_mapper/eval_linear_rel35.log 2>&1
for n in bm1 bm2 bm3; do python -u balanced_mapper.py eval --name $n --rel_age 35 > results/balanced_mapper/eval_${n}_rel35.log 2>&1; done
echo "=== bm3 done $(date)" >> results/scratch/run_scratch.log
