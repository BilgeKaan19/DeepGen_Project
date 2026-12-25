'''
Teacher embeddings for an images.npy written outside the training env (e.g. refine_faces.py), turning it
into a cached dataset train.py can read; with --ref, also reports how well identity survived (teacher
cosine between each refined face and its source) and can drop faces below --min_cos.

    python embed_dataset.py pilot                                   # refinement pilot: identity by strength + grid
    python embed_dataset.py embed --dir data/eg3d_64k_ref --ref data/eg3d_64k --teacher_fp16
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

TEACHER = os.path.expanduser('~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth')


def teacher(dev):
    from src.ArcFace import get_FaceRecognition_transformer
    return get_FaceRecognition_transformer(dev, checkpoint_path=TEACHER)


@torch.no_grad()
def embed(T, u8, dev, fp16, bs=256):
    out = []
    for s in range(0, len(u8), bs):
        x = torch.from_numpy(np.ascontiguousarray(u8[s:s + bs])).to(dev)
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
            out.append(T.transform(x.float()).float().cpu())
    return torch.cat(out).numpy()


def cos(a, b):
    return (F.normalize(torch.as_tensor(a), dim=1) * F.normalize(torch.as_tensor(b), dim=1)).sum(1).numpy()


def cmd_pilot(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev = torch.device('cuda')
    T = teacher(dev)
    d = np.load(a.inp)
    e0 = embed(T, d['orig'], dev, False)
    keys = [str(s) if not str(s).replace('.', '').isdigit() else f's{s}' for s in d['strengths']]
    print('teacher cos(refined, original) by strength; per yaw bucket:')
    yaw = d['yaw_deg']
    for k in keys:
        c = cos(embed(T, d[k], dev, False), e0)
        buckets = {f'{lo}-{lo + 7}°': c[(yaw >= lo) & (yaw < lo + 7)].mean().round(3) for lo in (0, 20, 40, 55, 63)}
        print(f'  {k}: mean {c.mean():.3f}  min {c.min():.3f}  {buckets}')
    cols = ['orig'] + keys
    n = len(d['orig'])
    fig, ax = plt.subplots(n, len(cols), figsize=(1.3 * len(cols), 1.35 * n))
    for r in range(n):
        for c, k in enumerate(cols):
            ax[r, c].imshow(d[k][r].transpose(1, 2, 0)); ax[r, c].axis('off')
            if r == 0:
                ax[r, c].set_title(k, fontsize=7)
        ax[r, 0].set_ylabel(f'{yaw[r]:.0f}°')
    fig.tight_layout(pad=0.1)
    out = os.path.splitext(a.inp)[0] + '_grid.png'
    fig.savefig(out, dpi=100)
    print('grid ->', out)


def cmd_embed(a):
    dev = torch.device('cuda')
    T = teacher(dev)
    imgs = np.load(os.path.join(a.dir, 'images.npy'), mmap_mode='r')
    n = len(imgs)
    t0 = time.time()
    emb = np.concatenate([embed(T, imgs[s:s + 20000], dev, a.teacher_fp16) for s in range(0, n, 20000)])
    info = {}
    if a.ref:
        e_ref = np.load(os.path.join(a.ref, 'teacher_emb.npy'), mmap_mode='r')[:n]
        c = cos(emb, np.asarray(e_ref))
        np.save(os.path.join(a.dir, 'cos_to_source.npy'), c)
        info = {'cos_to_source_mean': float(c.mean()), 'cos_to_source_p05': float(np.quantile(c, 0.05))}
        print(f'identity kept: teacher cos to source mean {c.mean():.3f}, 5th pct {np.quantile(c, 0.05):.3f}, '
              f'< {a.min_cos}: {np.mean(c < a.min_cos) * 100:.1f}%')
        if os.path.isfile(os.path.join(a.ref, 'pose.npy')):
            pose = np.load(os.path.join(a.ref, 'pose.npy'))[:n]
            deg = np.degrees(np.abs(pose[:, 0]))
            print('  by |yaw|:', {f'{lo}-{lo + 20}°': round(float(c[(deg >= lo) & (deg < lo + 20)].mean()), 3)
                                 for lo in (0, 20, 40, 60)})
    np.save(os.path.join(a.dir, 'teacher_emb.npy'), emb.astype(np.float32))
    if not os.path.isfile(os.path.join(a.dir, 'w.npy')):
        W = np.lib.format.open_memmap(os.path.join(a.dir, 'w.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
        W.flush()
    meta = {'format_version': 1, 'n': n, 'done': n, 'complete': True, 'source': 'refined',
            'ref': os.path.abspath(a.ref) if a.ref else None, 'teacher_fp16': a.teacher_fp16, 'image_size': 112,
            'w_dim': 512, 'teacher_checkpoint': TEACHER, 'seconds': round(time.time() - t0, 1), **info,
            'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    json.dump(meta, open(os.path.join(a.dir, 'meta.json'), 'w'), indent=1)
    print(f'{n} teacher embeddings -> {a.dir}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('pilot'); s.add_argument('--inp', default=os.path.join(SCRIPT_DIR, 'results', 'refine', 'pilot.npz'))
    s = sub.add_parser('embed'); s.add_argument('--dir', required=True); s.add_argument('--ref', default=None)
    s.add_argument('--teacher_fp16', action='store_true'); s.add_argument('--min_cos', type=float, default=0.5)
    a = p.parse_args()
    {'pilot': cmd_pilot, 'embed': cmd_embed}[a.cmd](a)


if __name__ == '__main__':
    main()
