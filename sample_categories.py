'''Figure of what each train_adaptive category feeds the student (112x112 crops, exactly as in training).

rows = identities; columns: original | yaw edit -2..+2 steps (~14 deg/step) | age mapper am2 targets 15 / 40 / 75
plus one row of SDXL-refined EG3D pool faces sorted by camera yaw, and one row showing the augmentations.
Runs on CPU by default so it can run next to a training job.
usage: python sample_categories.py [--n_id 5] [--seed 7] [--out results/scratch/category_samples.png]
'''
import argparse, os, sys, numpy as np, torch
from PIL import Image, ImageDraw
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
p = argparse.ArgumentParser()
p.add_argument('--n_id', type=int, default=5); p.add_argument('--seed', type=int, default=7)
p.add_argument('--device', default='cpu'); p.add_argument('--out', default='results/scratch/category_samples.png')
a = p.parse_args()
dev = torch.device(a.device); torch.manual_seed(a.seed)
from src.stylegan_utils import load_stylegan, synthesize
from age_mapper import load_mapper
G = load_stylegan(os.path.join(SCRIPT_DIR, 'stylegan3'), os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'), dev,
                  ref_ops=(a.device == 'cpu'))
AD = np.load(os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
tt = lambda k: torch.as_tensor(AD[k], dtype=torch.float32, device=dev)
yaw_dir, yaw_beta, yaw_b = tt('yaw_dir'), tt('yaw_beta'), float(AD['yaw_b'])
age_beta, age_b = tt('age_beta'), float(AD['age_b'])
YAW_STEP = float(AD['yaw_std']) / float(AD['yaw_gain'])
M = load_mapper(dev, 'am2').to(dev)
NW = G.num_ws

with torch.no_grad():
    w = G.mapping(torch.randn(a.n_id, G.z_dim, device=dev), None, truncation_psi=1.0)[:, 0]
    rend = lambda ws: synthesize(G.synthesis, ws[:, None].repeat(1, NW, 1) if ws.dim() == 2 else ws).clamp(0, 1).cpu()
    cols, heads = [rend(w)], ['original']
    for k in (-2, -1, 1, 2):                               # train_adaptive uses |k| in [0.5, 2], away from frontal
        cols.append(rend(w + k * YAW_STEP * yaw_dir)); heads.append(f'yaw {k:+d} (~{14*abs(k)}°)')
    age0 = w @ age_beta + age_b
    for t in (15., 40., 75.):
        cols.append(rend(M(w, (t - age0).clamp(-35, 55))[0])); heads.append(f'age -> {int(t)}')

# EG3D pool (memory-mapped), sorted by camera yaw
imgs = np.load(os.path.join(SCRIPT_DIR, 'data', 'eg3d_64k_ref', 'images.npy'), mmap_mode='r')
yaw = np.load(os.path.join(SCRIPT_DIR, 'data', 'eg3d_64k', 'pose.npy'))[:len(imgs), 0]
rng = np.random.default_rng(a.seed); ncol = len(cols)
targets = np.linspace(np.deg2rad(-65), np.deg2rad(65), ncol)
eg_idx = [int(rng.choice(np.argsort(np.abs(yaw - t))[:50])) for t in targets]
eg = [torch.from_numpy(np.array(imgs[i])).float() / 255. for i in eg_idx]
eg_heads = [f'EG3D {np.rad2deg(yaw[i]):+.0f}°' for i in eg_idx]

# augmentations on the first identity (same ops as train_adaptive.augment)
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur
x0 = cols[0][:1]
gray = (x0 * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True).repeat(1, 3, 1, 1)
low = lambda r: F.interpolate(F.interpolate(x0, size=r, mode='bilinear', align_corners=False, antialias=True), size=112, mode='bilinear', align_corners=False)
aug = [x0[0], gray[0], low(56)[0], low(32)[0], low(20)[0], gaussian_blur(x0, 9, 1.0)[0], gaussian_blur(x0, 11, 1.8)[0], (low(28) * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1).repeat(3, 1, 1)]
aug_heads = ['original', 'gray (p .2)', 'low-res 56', 'low-res 32', 'low-res 20', 'blur s1.0', 'blur s1.8', 'gray + low-res 28']

S, PAD, HEAD, LAB = 112, 4, 18, 128
rows = [[c[i] for c in cols] for i in range(a.n_id)] + [eg, aug[:ncol]]
row_labels = [f'StyleGAN id {i+1}' for i in range(a.n_id)] + ['EG3D pool', 'augmentation']
row_heads = [heads] * 1 + [None] * (a.n_id - 1) + [eg_heads, aug_heads[:ncol]]
H = sum(S + PAD + (HEAD if h else 0) for h in row_heads) + PAD
W = LAB + ncol * (S + PAD)
canvas = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(canvas); y = PAD
for r, (row, lab, hd) in enumerate(zip(rows, row_labels, row_heads)):
    if hd:
        for j, h in enumerate(hd): d.text((LAB + j * (S + PAD) + 3, y + 3), h, fill='black')
        y += HEAD
    d.text((6, y + S // 2 - 6), lab, fill='black')
    for j, im in enumerate(row):
        arr = (im.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(arr), (LAB + j * (S + PAD), y))
    y += S + PAD
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True); canvas.save(a.out); print(a.out)
