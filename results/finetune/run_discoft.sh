#!/bin/bash
# Pose-contrastive fine-tuned DiscoFaceGAN (results/discoft/base) as the pose source: same latents/yaws as
# data/disco_64k (paired), same crop + mix (192k StyleGAN + 64k = 25%); compare with results/finetune/mix25_disco.
set -e -o pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== wait for generator fine-tuning $(date)"
until grep -q "^\[eval 6000\]" results/discoft/base.log; do
  grep -qE "Traceback|Error" results/discoft/base.log && { echo "fine-tuning failed"; exit 1; }
  sleep 30
done
while pgrep -f "disco_finetune.py --name base" > /dev/null; do sleep 10; done
echo "=== generate $(date)"
python disco_torch.py generate --out data/discoft_64k --ckpt results/discoft/base/G.pt --seed 0 2>&1 | grep --line-buffered -E "img/s|faces|Error|Traceback"
echo "=== crop $(date)"
python disco_faces.py crop --dir data/discoft_64k --teacher_fp16
echo "=== mix $(date)"
python make_mix_dataset.py --out data/mix_sg192k_discoft64k data/synth_256k:192000 data/discoft_64k:64000
echo "=== mix25_discoft $(date)"
python -u finetune_rounds.py --arm mix --name mix25_discoft --mix_dataset data/mix_sg192k_discoft64k 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
