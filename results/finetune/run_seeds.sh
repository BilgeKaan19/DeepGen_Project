#!/bin/bash
# seed repeats of the key arms: same data and start model, different training seeds (shuffle order, augmentation)
cd "$(dirname "$0")/../.."
source .venv/bin/activate
for sb in 3021 4021; do
  for spec in "mix data/mix_sg192k_eg3d64k" "mix25_disco data/mix_sg192k_disco64k" "mix50_ref_gray data/mix_sg128k_eg3dref128k --gray"; do
    set -- $spec; name=$1; ds=$2; shift 2
    echo "=== ${name}_s$sb $(date)"
    python -u finetune_rounds.py --arm mix --name ${name}_s$sb --mix_dataset $ds --seed_base $sb "$@" 2>&1 | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
  done
done
echo "=== done $(date)"
