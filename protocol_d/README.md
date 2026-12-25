# Protocol D: Pose-Aware Sampling and Generator Rebalancing

This directory contains the implementation of the full-budget
SynthDistill experiments conducted for the Deep Generative Networks
course project.

## Experiments

- Baseline: reproduction of SynthDistill using the original StyleGAN2.
- Scheme B: fixed-rate pose-aware latent sampling.
- Scheme D: adaptive pose-aware sampling based on teacher-student disagreement.
- Re-balanced generator: StyleGAN2 fine-tuning on jointly rebalanced
  FFHQ and LPFF data, followed by student training from scratch.

## Results

Verification accuracy (%) using TinyFaR-A.

| Method | LFW | CALFW | CPLFW | CFP-FP | AgeDB-30 |
|---|---:|---:|---:|---:|---:|
| Baseline | 99.40 | 94.38 | 86.53 | 91.60 | 94.98 |
| Fixed pose sampling | 99.47 | 94.83 | 87.70 | 92.54 | 94.88 |
| Adaptive pose sampling | 99.48 | 94.58 | 87.60 | 92.67 | 95.05 |
| Re-balanced generator | 99.52 | 94.20 | 89.53 | 94.33 | 93.75 |

The re-balanced generator reduces the mean pose gap from 5.46 to
2.59 percentage points, while the age gap increases from 2.49 to 3.20.
Each Protocol D result is based on one training seed.

## 1. Environment and external dependencies

The experiments used Python 3.10 and PyTorch 2.7.1 with CUDA 12.8.
InsightFace 0.7.3 with ONNX Runtime CPU was used for automatic
yaw and age estimation.

Install the dependencies required by SynthDistill, StyleGAN3 and
InsightFace. The repository-level environment configuration is a
starting point; the exact environment may need to be adapted to
the available GPU and CUDA installation.

From this directory, clone the external repositories:

```bash
git clone https://github.com/NVlabs/stylegan3.git synthdistill/stylegan3
git -C synthdistill/stylegan3 checkout c233a919a6faee6e36a316ddd4eddababad1adf9

git clone https://github.com/deepinsight/insightface.git insightface
git -C insightface checkout c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52

mkdir -p checkpoints
```

Required pretrained checkpoints:

- `synthdistill/stylegan2-ffhq-256x256.pkl`
- `checkpoints/iresnet100-73e07ba7.pth`

The pretrained generator and teacher checkpoint must be obtained
separately from their original sources.

The teacher checkpoint and InsightFace source paths can also be
configured through the `ARCFACE_CHECKPOINT` and
`INSIGHTFACE_ARCFACE_DIR` environment variables.

## 2. Baseline training

```bash
cd synthdistill
python train_full.py --model TinyFaR_A --resampling_coef 1.0
```

All full-budget student runs use batch size 128 and 17 epochs.

## 3. Fixed and adaptive pose sampling

From the synthdistill directory:

```bash
python train_pose_b.py --model TinyFaR_A --pose_ratio 0.05
python train_pose_d.py --model TinyFaR_A --pose_ratio 0.05
```

Scheme B replaces six samples per batch of 128 using an edited
latent pool of 1,277 selected samples.

Scheme D uses four absolute yaw bins and adapts their sampling
probabilities and the controlled sampling ratio based on
teacher-student cosine disagreement.

The pose_sampling directory includes the cached synthetic latent
vectors and sampling metadata used by these runs. This allows
the student training experiments to use the original sampling
inputs without regenerating the pools.

Supporting preprocessing scripts are provided, but complete
regeneration of the initial latent pool and SVM direction is
not automated in this repository.

## 4. Dataset preparation

Return to the protocol_d directory.

Obtain FFHQ at 256x256 resolution and the StyleGAN-aligned LPFF
dataset according to their respective licenses.

Place the archives at:

- stylegan_finetuning/datasets/raw/FFHQ_256.zip
- stylegan_finetuning/datasets/raw/LPFF_stylegan.zip

```bash
cd stylegan_finetuning
mkdir -p metadata evaluation

python scripts/prepare_dataset.py
python scripts/label_dataset.py
python scripts/analyze_distribution.py
python scripts/rebalance_dataset.py
```

FFHQ and LPFF contain 89,590 images in total. Images are grouped
into joint yaw-age bins and oversampled up to six times,
producing 166,150 effective training images.

Yaw and age labels are automatic estimates, not ground truth.

## 5. Generator fine-tuning

From the stylegan_finetuning directory:

```bash
bash finetune_generator.sh
```

Main training configuration:

- StyleGAN2, 256x256
- Pretrained FFHQ initialization
- Training duration: 1,000 kimg
- Batch size: 16
- Microbatch size: 4
- R1 gamma: 1
- ADA target: 0.6
- First 10 discriminator layers frozen
- Seed: 2021

For the separate 100 kimg pilot:

```bash
RUN_GROUP=pilot KIMG=100 bash finetune_generator.sh
```

## 6. Student training with the fine-tuned generator

From the synthdistill directory:

```bash
python train_finetuned_gan.py --model TinyFaR_A
```

The script defaults to the 1,000 kimg checkpoint from the first
full fine-tuning run. For other run directories, configure
FINETUNED_GAN_PATH to point to the appropriate checkpoint.

The student is initialized from scratch for a fresh run, and
the teacher and generator remain fixed during distillation.
Existing student checkpoints trigger resumption, so use fresh
output directories when repeating experiments.

## 7. Generator evaluation

From the stylegan_finetuning directory:

```bash
python scripts/evaluate_pilot.py
python scripts/label_pilot.py

python scripts/evaluate_full.py
python scripts/label_full.py
```

The evaluation uses 2,000 identical latent codes per generator,
with seed 2021, truncation psi 1.0 and constant noise.

The scripts assume fresh pilot and full run directories numbered
00000. Adjust the checkpoint paths for other run identifiers.

The large-pose ratio (absolute yaw >= 45 degrees) increased
from 1.90% to 23.28% after full fine-tuning.

## 8. Face verification benchmarks

From the protocol_d directory, link InsightFace into the
official benchmarking directory:

```bash
cd synthdistill_official
ln -s ../insightface insightface
mkdir -p binaries
```

Place the InsightFace benchmark binary datasets in binaries/.

Evaluate the final student:

```bash
for dataset in lfw calfw cplfw cfp_fp agedb_30; do
    python benchmark.py \
        --model TinyFaR_A \
        --datasets "$dataset" \
        --path ../synthdistill/results_finetuned_gan_1000/light_model_16.pt
done
```

For the other experiments, use the corresponding student
checkpoint paths.

## Limitations

The main result is based on a single training seed. Extreme
poses can still contain visual artefacts. Automatic age and yaw
estimates may be unreliable for challenging synthetic faces.

Increasing age diversity across identities does not necessarily
improve intra-identity age variation.

The raw face datasets and model checkpoints are not distributed
with this repository.

## Acknowledgements

This implementation builds on SynthDistill (IJCB 2023),
NVLabs StyleGAN, InsightFace, FFHQ and LPFF. Their original
licenses and dataset usage restrictions apply.
