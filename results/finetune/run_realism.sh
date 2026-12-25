#!/bin/bash
# Realism distillation (eg3d_realism.py): SR head of EG3D trained adversarially (frozen-ResNet-50 feature D, no R1)
# against SDXL-refined EG3D crops,
# then 128k fresh faces (seed 5, unseen latents) in the 50% mix + grayscale, 3 seeds; raw-EG3D control, 3 seeds.
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
echo "=== train $(date)"
[ -f results/realism/rd/done ] || { python -u eg3d_realism.py train --name rd --steps 8000 2>&1 | grep --line-buffered -E "^step [0-9]*000 |eval|margin|Error|Traceback|line [0-9]" && touch results/realism/rd/done; } || exit 1
echo "=== generate $(date)"
[ -f data/eg3drd_128k/meta.json ] || python -u eg3d_realism.py generate --name rd --out data/eg3drd_128k --n 128000 --seed 5 --teacher_fp16 2>&1 | grep --line-buffered -E "000/|faces|Error|Traceback" || exit 1
echo "=== mix $(date)"
[ -f data/mix_sg128k_eg3drd128k/meta.json ] || python -u make_mix_dataset.py --out data/mix_sg128k_eg3drd128k data/synth_256k:128000 data/eg3drd_128k:128000 || exit 1
for sb in 2021 3021 4021; do
  echo "=== mix50_rd_gray_s$sb $(date)"
  python -u finetune_rounds.py --arm mix --gray --name mix50_rd_gray_s$sb --mix_dataset data/mix_sg128k_eg3drd128k --seed_base $sb 2>&1 | grep --line-buffered -E "round 5: lfw|Error|Traceback|line [0-9]"
done
for sb in 2021 3021 4021; do
  echo "=== mix50_gray_s$sb $(date)"
  python -u finetune_rounds.py --arm mix --gray --name mix50_gray_s$sb --mix_dataset data/mix_sg128k_eg3d128k --seed_base $sb 2>&1 | grep --line-buffered -E "round 5: lfw|Error|Traceback|line [0-9]"
done
echo "=== done $(date)"
