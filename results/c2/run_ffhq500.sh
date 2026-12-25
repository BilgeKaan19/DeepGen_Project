#!/bin/bash
# waits until the GPU has had >=13 GB free for 10 min in a row, then trains C2 and evaluates its snapshots
cd "$(dirname "$0")/../.." && . .venv/bin/activate
export OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
ok=0; echo "$(date) waiting for the GPU"
while [ $ok -lt 10 ]; do
  f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  if [[ "$f" =~ ^[0-9]+$ ]] && [ "$f" -ge 13000 ]; then ok=$((ok+1)); else ok=0; fi
  sleep 60
done
echo "$(date) training starts"
python -u c2/train_c2.py --name c2_ffhq500 --kimg 500 > results/c2/c2_ffhq500.log 2>&1
rc=$?; echo "$(date) training exit $rc"; [ $rc -eq 0 ] || exit $rc
for s in results/c2/c2_ffhq500/snap_*.pkl; do
  echo "$(date) eval $s"; python -u c2/eval_c2.py --snap $s > ${s%.pkl}_eval.log 2>&1; echo "exit $?"
done
echo "$(date) all done"
