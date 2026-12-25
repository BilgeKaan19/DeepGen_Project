# Variation-Aware Synthetic Distillation: project code

PyTorch code for the final report. It extends SynthDistill (IJCB 2023, original README: `README_SynthDistill.md`).
Every extension is opt-in: with its flags off, `train.py` is the original algorithm.
**The student never sees a real face.** Only the generators train on real photographs (FFHQ, LPFF). CASIA-WebFace is used once, as a reference.

## Report section -> code

| Report | What | Code | How to run |
|---|---|---|---|
| III-A | Baseline SynthDistill, teacher, student | `train.py`, `src/` | `python train.py --model TinyFaR_A` |
| III-A, IV | Benchmarks, 10-fold accuracy, gaps | `eval.py`, `download_benchmarks.py`, `finetune_rounds.py` | `python eval.py --help` |
| III-B | EG3D renders with chosen yaw | `eg3d_faces.py` | `results/finetune/run_eg3d.sh`, `run_eg3d50.sh` |
| III-B | SDXL realism | `refine_faces.py`, `embed_dataset.py` | `results/finetune/run_refine.sh`, `run_ref50.sh` |
| III-C, Table I | Yaw and age directions, and their check | `label_attributes.py`, `find_attr_directions.py`, `verify_directions.py` | see the top of each file |
| III-C | Age mapper | `age_mapper.py` | `results/age_mapper/run_am2.sh`, `run_am3.sh` |
| III-C, Eq. 3 | **Gap-adaptive mixture**, augmentation | `train_adaptive.py` | `results/scratch/run_scratch.sh`, `run_noaug.sh` |
| III-D | Shared targets | `make_shared_target.py` | `results/finetune/run_shared.sh` |
| III-D, Eq. 4 | Relational / pair loss | `train.py --pair_loss`, `train_adaptive.py --l_rel` | `results/finetune/run_pair.sh`, `results/scratch/run_rel.sh` |
| III-D | Adversarial latent search | `adv_generator.py` | `results/scratch/run_adv.sh`, `run_adv_s3021.sh` |
| III-E, Eq. 5-7 | **Conditional generator G(z,c)** | `c2/` | `results/c2/run_ffhq500.sh`, student: `results/scratch/run_c2.sh` |
| III-F, Eq. 8 | **Re-balanced generator (main result)** | `c1/` | see below |
| V-B | DiscoFaceGAN source | `disco_faces.py`, `disco_torch.py` | `results/finetune/run_disco.sh` |
| V-B | Balanced yaw/age mapper | `balanced_mapper.py`, `results/balanced_mapper/` | `run_bm1.sh` ... `run_bm3.sh`, student: `results/scratch/run_bm3_adaptive.sh` |
| V-D, Table V | Extra test sets | `results/extra_eval.py`, `data_eval/convert.py` | `python results/extra_eval.py` |
| IV | Real-image reference | `build_real_dataset.py` | `results/finetune/run_real.sh` |
| Table III | All trials, from the raw logs | `report/make_table.py` | `python report/make_table.py` |
| Fig. 3-7 | Figures, from the raw logs | `report/make_figs.py` | `python report/make_figs.py` |

Seed repeats: `results/finetune/run_seeds.sh`. Scripts for a few configurations not shown in the report are also in `results/finetune/`.

## Main result, step by step (`c1/`)

1. Put FFHQ + LPFF, 256x256, in `datasets/processed/combined_256.zip`, and yaw/age estimates (InsightFace) in
   `metadata/yaw_age.csv` with columns `image,yaw,age,status`.
2. `python c1/rebalance_dataset.py` writes `datasets/processed/balanced_256.zip` (166,150 entries).
3. `bash c1/finetune_generator.sh datasets/processed/balanced_256.zip training-runs/full` fine-tunes StyleGAN2.
4. `python c1/train_finetuned_gan.py --generator <network-snapshot-001000.pkl> --out results/c1_student` distils the student
   (17 epochs). With `--generator stylegan2-ffhq-256x256.pkl` it is the original generator.
5. `python eval.py --model TinyFaR_A --checkpoint results/c1_student/light_model_16.pt`

`c1/evaluate_pilot.py` and `c1/evaluate_full.py` generate the 2000 faces per generator. Evaluation logs are in `c1/logs/`.
Changes to the original `c1` scripts: file paths became options or relative paths. `finetune_generator.sh` was written afterwards from the
saved `training_options.json`; a dry run gives the same options apart from paths and data set size.

**Not included yet:** the script that merges FFHQ + LPFF and labels them (step 1), and the code of the fixed and adaptive
pose-sampling runs (protocol D, "B" and "D"; only their logs are here).

## Setup

```sh
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install --index-strategy unsafe-best-match -r requirements.txt
uv pip install psutil                                        # only to train StyleGAN2 (c1/)
git clone https://github.com/NVlabs/stylegan3
wget https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-256x256.pkl
python download_benchmarks.py
```
- Also clone [EG3D](https://github.com/NVlabs/eg3d) into `eg3d/` and [DiscoFaceGAN](https://github.com/microsoft/DiscoFaceGAN) into `discofacegan/` for those trials.
- Published student for protocol A: `checkpoints/SynthDistill-TinyFaR-A.pt` (link in `README_SynthDistill.md`).
- Separate environments, versions in `envs/`: `.venv-label` (MediaPipe, CLIP), `.venv-diff` (SDXL), `.venv-tf` (DiscoFaceGAN).
- On some Xeon CPUs, numpy 1.23 returns wrong linear algebra: `export OPENBLAS_CORETYPE=SkylakeX`.
- Run everything from this folder. The scripts build on each other's data, in the order of the table.
- Weights, data sets and benchmark images are not included. `results/` holds only scripts, small logs and small fitted files.

## Licence and sources
SynthDistill and this extension: see `LICENSE`. `src/iresnet.py` is from pytorch-insightface (MIT). StyleGAN, EG3D, DiscoFaceGAN, SDXL, FFHQ and LPFF have their own licences.

## Protocol D — Pose-Aware Sampling and Generator Rebalancing

The [Protocol D implementation](protocol_d/README.md) contains
our full-budget SynthDistill experiments:

- Baseline reproduction.
- Fixed-rate pose-aware latent sampling.
- Adaptive pose-aware sampling.
- Joint yaw-age dataset rebalancing and StyleGAN2 fine-tuning.
- Student distillation and benchmark evaluation.

Our re-balanced generator improves CPLFW accuracy from 86.53%
to 89.53% and CFP-FP accuracy from 91.60% to 94.33%.

Training scripts, cached pose sampling inputs, fine-tuning
configurations and reproduction instructions are available
in the `protocol_d/` directory.
