#!/bin/bash
# First real student test of the C2 generator. Same 4-epoch fine-tunes as ctrl_ft / ctrl_ft_s3021 (the controls: same start,
# seeds, general and EG3D shares, augmentation); sg_pose .11 + sg_age .18 are replaced by sg_id .29 (same-person groups from C2)
# with --l_relg 2. In a short check on Dec 24, weight 20 broke the student (cos .83 -> .62) and 5 lowered cos slightly.
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256 OPENBLAS_CORETYPE=SkylakeX
rc=0
for seed in 2021 3021; do
  n=c2_ft; [ $seed = 3021 ] && n=c2_ft_s3021
  echo "=== $n start $(date)" >> results/scratch/run_scratch.log
  python -u train_adaptive.py --name $n --epochs 16 --iters 3000 --lr_step 7 --seed $seed \
    --branch_from results/scratch/adaptive_am3_64k --branch_epoch 11 --eg3d_pool data/eg3dmv_64k_ref \
    --aug_gray 0.2 --aug_lowres 0.1 --aug_blur 0.1 --cats general,sg_id,eg3d --init_p general=.6,sg_id=.29,eg3d=.11 \
    --c2_pkl results/c2/c2_ffhq500/snap_0500.pkl --l_relg 2 > results/scratch/$n.log 2>&1
  r=$?; [ $r -ne 0 ] && rc=$r
  echo "=== $n done (exit $r) $(date)" >> results/scratch/run_scratch.log
done
exit $rc
