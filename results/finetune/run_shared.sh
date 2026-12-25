#!/bin/bash
# Shared-target loss: edited versions / extra views are distilled toward the teacher embedding of the identity's original.
#   age_sh : sgage1_128k_shared (128k ids, 1 version each)        vs mix50_age1_gray (same images, own targets)
#   mv_sh  : synth 128k + eg3d_64k_ref 64k + eg3dmv_64k_shared 64k (raw EG3D, 16k ids x 4 views)
#   mv_raw : same images with their own targets (control for mv_sh)
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
arm () {  # tag, mix dir, parts...
  tag=$1; mix=$2; shift 2
  echo "=== mix $tag $(date)"
  [ -f $mix/meta.json ] || python -u make_mix_dataset.py --out $mix "$@" || exit 1
  for sb in 2021 3021 4021; do
    echo "=== mix50_${tag}_gray_s$sb $(date)"
    python -u finetune_rounds.py --arm mix --name mix50_${tag}_gray_s$sb --mix_dataset $mix --seed_base $sb --gray 2>&1 \
      | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
  done
}
arm agesh data/mix_sgage1sh128k_eg3dref128k data/sgage1_128k_shared:128000 data/eg3d_64k_ref:64000 data/eg3d_64k_b_ref:64000
arm mvsh  data/mix_sg128k_eg3dref64k_mvsh64k  data/synth_256k:128000 data/eg3d_64k_ref:64000 data/eg3dmv_64k_shared:64000
arm mvraw data/mix_sg128k_eg3dref64k_mvraw64k data/synth_256k:128000 data/eg3d_64k_ref:64000 data/eg3dmv_64k:64000
echo "=== done $(date)"
