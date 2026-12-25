#!/bin/bash
# Identity-keeping refine vs mix50_ref_gray: same synth 128k + the same refined EG3D 128k, but with the source's
# low frequencies put back (make_lowkeep.py). lk25 = sigma 2.5 px (identity 0.46), lk15 = sigma 1.5 px (0.68).
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
until [ -f data/eg3d_64k_b_lk15/meta.json ]; do sleep 30; done
for tag in lk25 lk15; do
  mix=data/mix_sg128k_eg3d${tag}128k
  echo "=== mix $tag $(date)"
  [ -f $mix/meta.json ] || python -u make_mix_dataset.py --out $mix data/synth_256k:128000 data/eg3d_64k_$tag:64000 data/eg3d_64k_b_$tag:64000 || exit 1
  for sb in 2021 3021 4021; do
    echo "=== mix50_${tag}_gray_s$sb $(date)"
    python -u finetune_rounds.py --arm mix --name mix50_${tag}_gray_s$sb --mix_dataset $mix --seed_base $sb --gray 2>&1 \
      | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
  done
done
echo "=== done $(date)"
