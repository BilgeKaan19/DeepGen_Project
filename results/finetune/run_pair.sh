#!/bin/bash
# Relational (pair) distillation loss, train.py --pair_loss 10 --pair_pos_weight 1: per-image MSE + 10 x mean over
# all batch pairs of (cos_student - cos_teacher)^2 (+ same again over same-identity pairs); batches made of whole
# identity groups (group.npy from make_groups.py). Same data and recipe as the plain-MSE controls:
#   mvpair  vs mix50_mv_gray   (multi-view refined EG3D: 16k identities x 4 yaws)
#   agepair vs mix50_age_gray  (age mapper am1: 32k StyleGAN identities x 4 ages)
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
for spec in "mvpair data/mix_sg128k_eg3dref64k_mvref64k" "agepair data/mix_sgage128k_eg3dref128k"; do
  set -- $spec
  for sb in 2021 3021 4021; do
    echo "=== mix50_$1_gray_s$sb $(date)"
    python -u finetune_rounds.py --arm mix --name mix50_$1_gray_s$sb --mix_dataset $2 --seed_base $sb --gray \
      --pair_loss 10 --pair_pos_weight 1 2>&1 | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
  done
done
echo "=== done $(date)"
