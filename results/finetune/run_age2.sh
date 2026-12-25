#!/bin/bash
# Fair age test: 128k DISTINCT StyleGAN identities, each with ONE random version (original / young / middle / old,
# 1/4 each, mapper am2: bg + colour losses, prompts to 85, old bin 65-85) + the same SDXL-refined EG3D 128k as mix50_ref_gray. Same identity count as the control.
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
ds=data/sgage2_128k; mix=data/mix_sgage2128k_eg3dref128k
echo "=== generate $(date)"
[ -f $ds/meta.json ] || python -u age_mapper.py generate --name am2 --single --old_bin 65 85 --dmax_up 55 --n_id 128000 --out $ds 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== mix $(date)"
[ -f $mix/meta.json ] || python -u make_mix_dataset.py --out $mix $ds:128000 data/eg3d_64k_ref:64000 data/eg3d_64k_b_ref:64000 || exit 1
for sb in 2021 3021 4021; do
  echo "=== mix50_age2_gray_s$sb $(date)"
  python -u finetune_rounds.py --arm mix --name mix50_age2_gray_s$sb --mix_dataset $mix --seed_base $sb --gray 2>&1 \
    | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
done
echo "=== done $(date)"
