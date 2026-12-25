#!/bin/bash
# Age-mapper arm vs control (no mapper = mix50_ref_gray, already run with 3 seeds).
#   sgage_128k : 32k StyleGAN identities x 4 ages (original + mapper edits to young / middle / old)
#   mix        : sgage_128k + the same SDXL-refined EG3D 128k as mix50_ref_gray -> only the StyleGAN half changes
# then optional linear-edit control (same layout, linear direction instead of the mapper): pass "linear".
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
NAME=${1:-am1}
run_arm () {   # $1 tag, $2 generate flags
  tag=$1; ds=data/sg${tag}_128k; mix=data/mix_sg${tag}128k_eg3dref128k
  echo "=== generate $tag $(date)"
  [ -f $ds/meta.json ] || python -u age_mapper.py generate $2 --out $ds --n_id 32000 2>&1 | grep -vi warn
  echo "=== mix $tag $(date)"
  [ -f $mix/meta.json ] || python -u make_mix_dataset.py --out $mix $ds:128000 data/eg3d_64k_ref:64000 data/eg3d_64k_b_ref:64000
  for sb in 2021 3021 4021; do
    echo "=== mix50_${tag}_gray_s$sb $(date)"
    python -u finetune_rounds.py --arm mix --name mix50_${tag}_gray_s$sb --mix_dataset $mix --seed_base $sb --gray 2>&1 \
      | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
  done
}
run_arm age "--name $NAME"
[ "$2" = "linear" ] && run_arm lin "--linear"
echo "=== done $(date)"
