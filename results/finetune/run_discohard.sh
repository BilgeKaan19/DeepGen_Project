#!/bin/bash
# Hard-sample fine-tuned DiscoFaceGAN (min student-teacher cosine, LPIPS trust region, D realism hinge, pose):
# (v1 without bounded hardness / identity floor painted an adversarial patch: results/discoft/hard_v1_patch)
# train the generator, render 64k with the latents/yaws of data/disco_64k (paired), crop, mix 25%, 5 rounds;
# compare with results/finetune/mix25_disco (original) and mix25_discoft (pose-contrastive).
set -e -o pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
echo "=== generator fine-tuning $(date)"
python -u disco_finetune.py --name hard --objective hard --train mapping --trust_margin 0.10 2>&1 | grep --line-buffered -E "^\[eval|^trainable|Error|Traceback" 
echo "=== generate $(date)"
python disco_torch.py generate --out data/discohard_64k --ckpt results/discoft/hard/G.pt --seed 0 2>&1 | grep --line-buffered -E "faces|Error|Traceback"
echo "=== crop $(date)"
python disco_faces.py crop --dir data/discohard_64k --teacher_fp16 2>&1 | grep -v Warning
echo "=== mix $(date)"
python make_mix_dataset.py --out data/mix_sg192k_discohard64k data/synth_256k:192000 data/discohard_64k:64000
echo "=== mix25_discohard $(date)"
python -u finetune_rounds.py --arm mix --name mix25_discohard --mix_dataset data/mix_sg192k_discohard64k 2>&1 | grep --line-buffered -E "^\[mix25|Error|Traceback|line [0-9]"
echo "=== done $(date)"
