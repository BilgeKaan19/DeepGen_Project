'''
Age diagnostic (synthetic data only).
  part 1: student-teacher cosine vs CLIP apparent age on the 30k labelled StyleGAN faces (data/synth_256k)
  part 2: walk 1000 StyleGAN faces along the linear age direction (results/attr_dirs.npz) and measure
          identity drift (teacher / IResNet-50 cosine to the unedited face) and student-teacher cosine.
          Edited crops are saved for CLIP age labelling in .venv-label (clip_ages.py).
    .venv/bin/python results/age_diag/diag.py
'''
import os, sys, json
sys.path.insert(0, os.getcwd())
import numpy as np, torch, torch.nn.functional as F
from disco_finetune import load_student, student_embed, iresnet, embed
from src.stylegan_utils import load_stylegan, Crop_and_resize

OUT = 'results/age_diag'
dev = 'cuda'
torch.manual_seed(0)
STUDENTS = {'orig': None, 'mix': 'results/finetune/mix/round5/light_model_0.pt',
            'best': 'results/finetune/mix50_ref_gray/round5/light_model_0.pt'}
S = {k: (load_student(dev) if p is None else load_student(dev, p)) for k, p in STUDENTS.items()}
T = iresnet('iresnet100', dev); T50 = iresnet('iresnet50', dev)
res = {}

# ---------------------------------------------------------------- part 1
d = 'data/synth_256k'
a = np.load(f'{d}/attributes.npz'); ok = a['ok']
idx, age = a['idx'][ok], a['age'][ok]
imgs = np.load(f'{d}/images.npy', mmap_mode='r'); temb = np.load(f'{d}/teacher_emb.npy', mmap_mode='r')
order = np.argsort(idx); idx, age = idx[order], age[order]
cos = {k: [] for k in S}
with torch.no_grad():
    for s in range(0, len(idx), 512):
        j = idx[s:s + 512]
        x = torch.from_numpy(np.ascontiguousarray(imgs[j])).to(dev).float()
        t = F.normalize(torch.from_numpy(np.ascontiguousarray(temb[j])).to(dev).float(), dim=1)
        for k, net in S.items():
            cos[k].append((student_embed(net, x) * t).sum(1).cpu())
cos = {k: torch.cat(v).numpy() for k, v in cos.items()}
bins = [0, 13, 20, 30, 40, 50, 60, 100]
rows = []
for i in range(len(bins) - 1):
    m = (age >= bins[i]) & (age < bins[i + 1])
    rows.append({'bin': f'{bins[i]}-{bins[i+1]}', 'n': int(m.sum()), 'pct': round(100 * m.mean(), 1),
                 **{k: round(float(cos[k][m].mean()), 4) for k in S}})
res['part1'] = rows
print('part 1: student-teacher cos by CLIP age')
print(f'{"age":8s} {"n":>6s} {"pct":>5s} ' + ' '.join(f'{k:>6s}' for k in S))
for r in rows:
    print(f'{r["bin"]:8s} {r["n"]:6d} {r["pct"]:5.1f} ' + ' '.join(f'{r[k]:6.3f}' for k in S))
print('all     ', ' '.join(f'{k} {cos[k].mean():.3f}' for k in S), flush=True)

# ---------------------------------------------------------------- part 2
G = load_stylegan('stylegan3', 'stylegan2-ffhq-256x256.pkl', dev, ref_ops=True)
ad = np.load('results/attr_dirs.npz')
unit = float(ad['age_std'] / ad['age_gain'])          # W units per 1 std of apparent age
direc = torch.tensor(ad['age_dir'], dtype=torch.float32, device=dev)
STEPS = [-2, -1, 0, 1, 2, 3]                          # in age std
print(f'part 2: age std {float(ad["age_std"]):.1f} y, gain {float(ad["age_gain"]):.2f} y/unit -> {unit:.2f} W units per std, '
      f'R2 {float(ad["age_r2"]):.2f}', flush=True)
N = 1000
w0 = torch.from_numpy(np.load(f'{d}/w.npy', mmap_mode='r')[-N:].copy()).to(dev)     # last rows: not labelled
crops = np.zeros((len(STEPS), N, 112, 112, 3), np.uint8)
E = {n: np.zeros((len(STEPS), N, 512), np.float32) for n in ['T', 'T50', 'best']}
with torch.no_grad():
    for si, st in enumerate(STEPS):
        for s in range(0, N, 50):
            w = (w0[s:s + 50] + st * unit * direc)[:, None].repeat(1, G.num_ws, 1)
            img = (G.synthesis(w, noise_mode='const').clamp(-1, 1) + 1) / 2
            c = (Crop_and_resize(img) * 255).round().clamp(0, 255)
            crops[si, s:s + 50] = c.permute(0, 2, 3, 1).byte().cpu().numpy()
            E['T'][si, s:s + 50] = embed(T, c).cpu().numpy()
            E['T50'][si, s:s + 50] = embed(T50, c).cpu().numpy()
            E['best'][si, s:s + 50] = student_embed(S['best'], c).cpu().numpy()
z = STEPS.index(0)
diff_T = float((E['T'][z] @ E['T'][z].T)[~np.eye(N, dtype=bool)].mean())
rows = []
for si, st in enumerate(STEPS):
    rows.append({'step_std': st, 'T_to_orig': round(float((E['T'][si] * E['T'][z]).sum(1).mean()), 4),
                 'T50_to_orig': round(float((E['T50'][si] * E['T50'][z]).sum(1).mean()), 4),
                 'student_teacher': round(float((E['best'][si] * E['T'][si]).sum(1).mean()), 4)})
res['part2'] = {'rows': rows, 'diff_identity_T': round(diff_T, 4), 'unit': unit, 'steps': STEPS}
print(f'{"step":>5s} {"T->orig":>8s} {"R50->orig":>9s} {"stud-T":>7s}   (different people, teacher: {diff_T:.3f})')
for r in rows:
    print(f'{r["step_std"]:5d} {r["T_to_orig"]:8.3f} {r["T50_to_orig"]:9.3f} {r["student_teacher"]:7.3f}')
np.save(f'{OUT}/edit_crops.npy', crops)
json.dump(res, open(f'{OUT}/diag.json', 'w'), indent=1)
# grid: 8 faces x steps
g = crops[:, :8].transpose(1, 2, 0, 3, 4).reshape(8 * 112, len(STEPS) * 112, 3)
from PIL import Image; Image.fromarray(g).save(f'{OUT}/age_walk.png')
print('saved', flush=True)
