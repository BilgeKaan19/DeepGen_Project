#!/bin/bash
# EG3D pose source: 64k EG3D faces (yaw U(-70,70) deg) mixed 25% into StyleGAN data; static control vs mix, 5 rounds.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== eg3d generate $(date)"
[ -f data/eg3d_64k/meta.json ] || python -u eg3d_faces.py generate --n 64000 --out data/eg3d_64k --teacher_fp16 --psi 1.0 2>&1 | grep --line-buffered -vi warn || exit 1
echo "=== mix $(date)"
[ -f data/mix_sg192k_eg3d64k/meta.json ] || python -u make_mix_dataset.py --out data/mix_sg192k_eg3d64k data/synth_256k:192000 data/eg3d_64k:64000 || exit 1
for arm in mix static; do
  echo "=== $arm $(date)"
  python -u finetune_rounds.py --arm $arm --rounds 5 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
done
echo "=== done $(date)"
