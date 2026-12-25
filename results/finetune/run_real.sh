#!/bin/bash
# Real-data ceiling test: CASIA-WebFace (no labels) -> cached teacher embeddings -> 5 static rounds from TinyFaR-A.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
echo "=== build $(date)"
[ -f data/casia_real/meta.json ] || python -u build_real_dataset.py --rec data/casia_raw/train.rec --out data/casia_real --teacher_fp16 || exit 1
echo "=== real $(date)"
python -u finetune_rounds.py --arm real --rounds 5 2>&1 | grep --line-buffered -E "^\[|Error|Traceback|line [0-9]"
echo "=== done $(date)"
