# C2: yaw / age-conditional StyleGAN2 that keeps the person

Fine-tunes our `stylegan2-ffhq-256x256.pkl` (or a C1 snapshot) so that `z` picks the person and `(yaw, age)` is requested.

| File | What |
|---|---|
| `cond.py` | conditional G and D, exact warm start, label encoding, `load_c2` |
| `data.py` | builds `images.npy` + `labels.csv`, rebalanced sampler, yaw-aware x-flip |
| `attr_net.py` | yaw / age regressor trained on the dataset's own labels |
| `losses.py` | attribute, same-person band and different-person repulsion terms |
| `train_c2.py` | trainer (one GPU, resumable) |
| `eval_c2.py` | evaluation with judges the training never uses |

## When the C1 dataset arrives
```bash
export OPENBLAS_CORETYPE=SkylakeX
python c2/data.py build --src <C1 images folder or zip> --labels labels.csv --out data/c1set   # file,yaw_deg,age,source
python c2/attr_net.py --data data/c1set --out results/c2/attr_c1set.pt
python c2/train_c2.py --name c2_main --data data/c1set --attr results/c2/attr_c1set.pt --kimg 2000
python c2/eval_c2.py --snap results/c2/c2_main/snap_XXXX.pkl --data data/c1set
```
`--src <C1 snapshot.pkl>` starts from a C1 generator; the pickle must hold G, D and G_ema. Give unrepeated images: the
sampler re-balances by itself. After an interruption add `--resume`.

**Yaw sign.** The labels need our convention (the sign of `yaw_net.py` = EG3D camera yaw). Compare a few C1 labels with
`python c2/data.py bootstrap` output before training: if the correlation is negative, negate the C1 column. The training
itself would run either way, but left and right would be swapped for the student.

## Student
```bash
python train_adaptive.py ... --cats general,sg_id,eg3d --init_p general=.6,sg_id=.29,eg3d=.11 \
  --c2_pkl results/c2/c2_main/snap_XXXX.pkl --id_k 4 --l_relg <w>
```
`sg_id` draws groups of `--id_k` faces of one person; `--l_relg` is the relational loss on those pairs only.

## Differences from the report's C2 table
- **No 50% random label swap.** In EG3D the camera is also given to the renderer; here the label is the only control, so
  swapping it would teach G to ignore it.
- **Attribute loss from `attr_net.py`** instead of 6DRepNet / MiVOLO in the loop: label scale and loss scale then agree.
- **Pose band measured** on our EG3D multi-view faces instead of guessed (0.5-0.85). Its lower edge is far lower when a
  near-frontal view meets one past 60 deg (about 0.11), so a fixed 0.5 would have been wrong for profiles.
- **Loss FR = IResNet-50** (already here), not AdaFace. It is not the teacher but comes from the same model family.
- `labels.csv` made by `data.py bootstrap` (YawNet + CLIP age) is a placeholder for testing.
- **Frozen orthogonal label embedding** and `--c_boost 30`. A trained embedding collapsed to rank 1, and StyleGAN's
  normalisation then passed on only the sign of the request.
- **`--l_mean`** keeps different people apart on average; it must use fresh samples only (see `losses.py`).
- **Re-balancing reference = largest cell**, not the median.

## Pilot (Dec 22, `results/c2/pilot60d`, 60 kimg, FFHQ only, placeholder labels, about 36 s/kimg, 11 GB)
| Requested | Measured by judges not used in training |
|---|---|
| yaw -60 / -40 / -20 / 0 / 20 / 40 / 60 | -41 / -31 / -15 / -1 / 13 / 27 / 39 (MediaPipe) |
| age 8 / 25 / 45 / 70 | 17 / 30 / 48 / 63 (CLIP ViT-B/16, related to the ViT-B/32 labeller) |
| teacher cosine, different people | 0.040 (source G 0.026, real FFHQ 0.012) |
| teacher cosine, same person, groups as the student gets them | 0.38 mean, 0.11-0.73 (10-90%) |
| KID x1000 vs re-balanced FFHQ | 1.83 (source G 1.12) |

Open: identity is weak at large yaw (0.19 at 60 deg) and gender or accessories sometimes change; different people are
still closer than in the source generator. Earlier pilots with the two bugs are in `results/c2/old`; their snapshots do
not work with the current label encoding.
