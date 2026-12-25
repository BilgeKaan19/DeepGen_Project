'''Shared-target datasets: every edited version / extra view of an identity is trained toward the teacher
embedding of that identity's ORIGINAL image (age: the unedited StyleGAN face; pose: the near-frontal view 0),
instead of the teacher embedding of the edited image itself. Images and w are symlinked, only teacher_emb changes.
    python make_shared_target.py age   --src data/sgage1_128k --out data/sgage1_128k_shared
    python make_shared_target.py views --src data/eg3dmv_64k  --out data/eg3dmv_64k_shared
'''
import argparse, json, os, time
import numpy as np, torch

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['age', 'views'])
p.add_argument('--src', required=True); p.add_argument('--out', required=True); p.add_argument('--bs', type=int, default=64)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
E = np.load(os.path.join(a.src, 'teacher_emb.npy'))
meta = json.load(open(os.path.join(a.src, 'meta.json')))
if a.mode == 'views':
    K = meta['views']; assert K > 1
    tgt = np.repeat(E.reshape(-1, K, 512)[:, 0], K, axis=0)          # identity-major rows, view 0 = |yaw| 0-15 deg
    info = {'target': f'teacher emb of view 0 of each identity ({K} views)'}
else:
    from age_mapper import load_G, render, L
    from eg3d_faces import teacher
    assert meta.get('single'), 'expects age_mapper generate --single output'
    dev = torch.device('cuda'); G = load_G(dev); T = teacher(dev)
    W = np.load(os.path.join(a.src, 'w.npy')); dage = np.load(os.path.join(a.src, 'age_meta.npy'))[:, 0]
    edited = np.flatnonzero(dage != 0); tgt = E.copy(); t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(edited), a.bs):
            i = edited[s:s + a.bs]
            w = torch.from_numpy(W[i]).to(dev)
            u8 = (render(G, w[:, None].repeat(1, L, 1)) * 255).round().clamp(0, 255)
            with torch.autocast('cuda', dtype=torch.float16):
                tgt[i] = T.transform(u8).float().cpu().numpy()
            if (s // a.bs) % 300 == 0:
                print(f'{s + len(i)}/{len(edited)} originals re-rendered, {(s + len(i)) / (time.time() - t0):.0f}/s', flush=True)
        # sanity: re-rendering an unedited row must reproduce its stored embedding
        i = np.flatnonzero(dage == 0)[:256]
        u8 = (render(G, torch.from_numpy(W[i]).to(dev)[:, None].repeat(1, L, 1)) * 255).round().clamp(0, 255)
        with torch.autocast('cuda', dtype=torch.float16):
            chk = T.transform(u8).float().cpu().numpy()
        c = (chk * E[i]).sum(1) / np.linalg.norm(chk, axis=1) / np.linalg.norm(E[i], axis=1)
        print(f'sanity: cos(re-rendered original, stored) min {c.min():.4f}', flush=True); assert c.min() > 0.99
    info = {'target': 'teacher emb of the unedited original (edited rows only)', 'n_edited': int(len(edited))}
cos = (tgt * E).sum(1) / np.linalg.norm(tgt, axis=1) / np.linalg.norm(E, axis=1)
info['cos_target_vs_own_mean'] = round(float(cos.mean()), 4)
np.save(os.path.join(a.out, 'teacher_emb.npy'), tgt.astype(np.float32))
for k in ('images.npy', 'w.npy'):
    d = os.path.join(a.out, k)
    if not os.path.exists(d): os.symlink(os.path.abspath(os.path.join(a.src, k)), d)
meta.update(info, shared_target_from=os.path.abspath(a.src), created=time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print(json.dumps(info), '->', a.out)
