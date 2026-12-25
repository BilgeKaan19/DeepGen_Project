#!/bin/bash
# Multi-view pose arm vs control mix50_ref_gray (3 seeds already run).
#   eg3dmv_64k : 16k EG3D identities x 4 yaws (|yaw| 0-15 / 20-40 / 40-55 / 55-70, random side), SDXL-refined as before
#   mix        : synth_256k:128k + eg3d_64k_ref:64k (as control) + eg3dmv_64k_ref:64k (replaces eg3d_64k_b_ref)
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
S=data/eg3dmv_64k; MIX=data/mix_sg128k_eg3dref64k_mvref64k
echo "=== generate $(date)"
[ -f $S/meta.json ] || python -u eg3d_faces.py generate --n 64000 --views 4 --seed 11 --out $S --teacher_fp16 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== render512 $(date)"
[ -f ${S}_r512/lmk512.npy ] || python -u eg3d_faces.py render512 --src $S --out ${S}_r512 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== refine $(date)"
grep -q '"done": 64000' ${S}_ref/refine_progress.json 2>/dev/null || .venv-diff/bin/python -u refine_faces.py refine --src $S --r512 ${S}_r512 --out ${S}_ref --seed 2 2>&1 | grep --line-buffered -E "img/s|refined|Error|Traceback" || exit 1
echo "=== embed $(date)"
[ -f ${S}_ref/meta.json ] || python -u embed_dataset.py embed --dir ${S}_ref --ref $S --teacher_fp16 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== mix $(date)"
[ -f $MIX/meta.json ] || python -u make_mix_dataset.py --out $MIX data/synth_256k:128000 data/eg3d_64k_ref:64000 ${S}_ref:64000 || exit 1
for sb in 2021 3021 4021; do
  echo "=== mix50_mv_gray_s$sb $(date)"
  python -u finetune_rounds.py --arm mix --name mix50_mv_gray_s$sb --mix_dataset $MIX --seed_base $sb --gray 2>&1 \
    | grep --line-buffered -E "round 5:|Error|Traceback|line [0-9]"
done
echo "=== done $(date)"
