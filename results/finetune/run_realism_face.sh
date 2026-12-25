#!/bin/bash
# Realism distillation with the face-feature D (frozen IResNet-50 critic, not the teacher): eg3d_realism.py --d_arch face.
# Gate before the expensive part: the student-teacher cosine on |yaw|>45 deg samples (st45) must fall at least halfway
# from raw EG3D (0.498) toward the SDXL-refined set (0.377), i.e. <= 0.44; otherwise stop.
cd "$(dirname "$0")/../.."
set -o pipefail
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
echo "=== train $(date)"
[ -f results/realism/rdf/done ] || { python -u eg3d_realism.py train --name rdf --d_arch face --steps 8000 2>&1 | grep --line-buffered -E "eval|margin|Error|Traceback|line [0-9]" && touch results/realism/rdf/done; } || exit 1
st45=$(grep "eval 8000" results/realism/rdf/log.txt | sed -E 's/.* st45 ([0-9.]+).*/\1/')
echo "=== gate: st45 = $st45 (need <= 0.44)"
python -c "import sys; sys.exit(0 if float('$st45') <= 0.44 else 1)" || { echo "=== gate failed, stopping $(date)"; exit 0; }
echo "=== generate $(date)"
[ -f data/eg3drdf_128k/meta.json ] || python -u eg3d_realism.py generate --name rdf --out data/eg3drdf_128k --n 128000 --seed 5 --teacher_fp16 2>&1 | grep --line-buffered -E "faces|Error|Traceback" || exit 1
echo "=== mix $(date)"
[ -f data/mix_sg128k_eg3drdf128k/meta.json ] || python -u make_mix_dataset.py --out data/mix_sg128k_eg3drdf128k data/synth_256k:128000 data/eg3drdf_128k:128000 || exit 1
for sb in 2021 3021 4021; do
  echo "=== mix50_rdf_gray_s$sb $(date)"
  python -u finetune_rounds.py --arm mix --gray --name mix50_rdf_gray_s$sb --mix_dataset data/mix_sg128k_eg3drdf128k --seed_base $sb 2>&1 | grep --line-buffered -E "round 5: lfw|Error|Traceback|line [0-9]"
done
echo "=== done $(date)"
