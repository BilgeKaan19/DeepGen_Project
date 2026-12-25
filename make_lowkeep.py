'''Identity-keeping refine, applied to an existing SDXL-refined set: keep the low spatial frequencies (colour,
shading, face shape -> identity) of the EG3D source render and take only the high frequencies (skin texture,
photo detail) from the diffusion output:   out = ref - blur(ref) + blur(src),  Gaussian sigma in 112-px crop units.
(The pilot showed sigma 2.5 at 112 px == refine_faces.py --low_sigma 8 at 512 px: same identity / variety / realism.)
The source crop is the 512 render aligned with the same landmarks as the refined image, so both are pixel-aligned.
    python make_lowkeep.py --ref data/eg3d_64k_ref --r512 data/eg3d_64k_r512 --sigma 2.5 --out data/eg3d_64k_lk25
'''
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from eg3d_faces import align, teacher

p = argparse.ArgumentParser()
p.add_argument('--ref', required=True); p.add_argument('--r512', required=True); p.add_argument('--out', required=True)
p.add_argument('--sigma', type=float, default=2.5); p.add_argument('--bs', type=int, default=64)
a = p.parse_args()
dev = torch.device('cuda'); T = teacher(dev)
REF = np.load(os.path.join(a.ref, 'images.npy'), mmap_mode='r')
R5 = np.load(os.path.join(a.r512, 'images512.npy'), mmap_mode='r'); LM = np.load(os.path.join(a.r512, 'lmk512.npy'))
assert np.array_equal(np.load(os.path.join(a.r512, 'src_idx.npy'))[:len(REF)], np.arange(len(REF))) if os.path.exists(os.path.join(a.r512, 'src_idx.npy')) else True
n = len(REF); os.makedirs(a.out, exist_ok=True)
IMG = np.lib.format.open_memmap(os.path.join(a.out, 'images.npy'), mode='w+', dtype=np.uint8, shape=(n, 3, 112, 112))
EMB = np.lib.format.open_memmap(os.path.join(a.out, 'teacher_emb.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
k = int(4 * a.sigma) | 1; t = torch.arange(k, device=dev, dtype=torch.float32) - k // 2
g = torch.exp(-t ** 2 / (2 * a.sigma ** 2)); g = g / g.sum()


def blur(x):
    x = F.pad(x, (k // 2,) * 4, mode='reflect')
    x = F.conv2d(x, g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(x, g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)


E_src = np.load(os.path.join(a.ref, 'teacher_emb.npy'), mmap_mode='r'); cos_ref = np.zeros(n, np.float32); cos_src = np.zeros(n, np.float32)
t0 = time.time()
with torch.no_grad():
    for s in range(0, n, a.bs):
        e = min(s + a.bs, n)
        src = (align(torch.from_numpy(np.ascontiguousarray(R5[s:e])).to(dev).float() / 255., torch.as_tensor(LM[s:e], device=dev)).clamp(0, 1) * 255).round()
        ref = torch.from_numpy(np.ascontiguousarray(REF[s:e])).to(dev).float()
        out = (ref - blur(ref) + blur(src)).clamp(0, 255).round()
        with torch.autocast('cuda', dtype=torch.float16):
            emb = T.transform(out).float(); es = T.transform(src).float()
        IMG[s:e] = out.byte().cpu().numpy(); EMB[s:e] = emb.cpu().numpy()
        nz = lambda v: F.normalize(v, dim=1)
        cos_src[s:e] = (nz(emb) * nz(es)).sum(1).cpu().numpy()
        cos_ref[s:e] = (nz(emb) * nz(torch.from_numpy(np.asarray(E_src[s:e])).to(dev))).sum(1).cpu().numpy()
        if (s // a.bs) % 200 == 0:
            print(f'{e}/{n}  {(e) / (time.time() - t0):.0f}/s', flush=True)
IMG.flush(); EMB.flush()
d = os.path.join(a.out, 'w.npy')
if not os.path.exists(d): os.symlink(os.path.abspath(os.path.join(a.ref, 'w.npy')), d)
meta = json.load(open(os.path.join(a.ref, 'meta.json')))
meta.update(source='refined+lowkeep', lowkeep_sigma_112=a.sigma, refined_from=os.path.abspath(a.ref), r512=os.path.abspath(a.r512),
            cos_to_source_render_mean=round(float(cos_src.mean()), 4), cos_to_plain_refined_mean=round(float(cos_ref.mean()), 4),
            created=time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print(f'{n} -> {a.out}: identity to source render {cos_src.mean():.3f}, to plain refined {cos_ref.mean():.3f}')
