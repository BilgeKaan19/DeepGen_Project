#!/bin/bash
# am3 = am2 settings + realism (frozen D), identity hinge, second age estimator (CLIP ViT-B/16), background LPIPS.
# Afterwards: evaluate am2 and am3 on the same faces at extreme age edits, with realism and ViT-B/16 age reported.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== am3 start $(date)" >> results/scratch/run_scratch.log
python -u age_mapper.py train --name am3 --prompts v2 --age_hi 85 --dmax_up 55 --l_bg 5 --l_chroma 20 \
  --l_real 1 --id_margin 0.75 --age2 --l_lpips 1 --steps 8000 > results/age_mapper/am3.log 2>&1 || { echo "=== am3 FAILED $(date)" >> results/scratch/run_scratch.log; exit 1; }
for M in am2 am3; do
  python -u age_mapper.py eval --name $M --realism --no_linear --eval_d -30 -15 30 45 55 >> results/age_mapper/am3_eval.log 2>&1
done
echo "=== am3 done $(date)" >> results/scratch/run_scratch.log
