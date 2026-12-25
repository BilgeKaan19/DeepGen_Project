'''C2 data: images.npy (N,3,256,256 uint8) + labels.csv (file,yaw_deg,age,source) in one folder.

    python c2/data.py build --src data/ffhq256/parquet --out data/ffhq256      # parquet shards, image folder or zip
    python c2/data.py bootstrap --out data/ffhq256                             # placeholder labels (see below)

A folder prepared for C1 works directly: build with --labels labels.csv (its `file` column selects and orders the images).
`bootstrap` labels: yaw = our YawNet, age = CLIP ViT-B/32. They only exist so C2 can be tested before the C1 labels
(MiVOLO / 6DRepNet) arrive.
'''
import os, sys, csv, io, glob, zipfile, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for q in (ROOT, os.path.dirname(os.path.abspath(__file__))):
    if q not in sys.path: sys.path.insert(0, q)
import numpy as np, torch
YAW_EDGES = np.array([10., 30., 50., 70.])             # on |yaw|: the 9 bins of 20 deg folded by the x-flip
AGE_EDGES = np.array([13., 20., 35., 50., 65.])


def cells(yaw, age):
    return np.digitize(np.abs(yaw), YAW_EDGES) * 6 + np.digitize(age, AGE_EDGES)


def repeats(yaw, age, beta=1.0, cap=6.0, ref='max'):
    '''per-image sampling weight clip((n_ref / n_cell)^beta, 1, cap). n_ref = largest cell; the C1 spec's median cell
    leaves every medium-rare cell at 1x (FFHQ: |yaw| > 30 deg goes from 4.8% to only 8.5% of samples; with the largest cell, 13%)'''
    k = cells(yaw, age); n = np.bincount(k, minlength=30); ref = n.max() if ref == 'max' else np.median(n[n > 0])
    return np.clip((ref / np.maximum(n, 1)) ** beta, 1, cap)[k]


class FaceData:
    '''rebalanced batches (uint8 images, yaw, age) with a random x-flip that also negates yaw (the stock x-flip does not)'''
    def __init__(self, root, beta=1.0, cap=6.0, seed=0):
        self.X = np.load(os.path.join(root, 'images.npy'), mmap_mode='r')
        rows = list(csv.DictReader(open(os.path.join(root, 'labels.csv')))); assert len(rows) == len(self.X), 'labels.csv != images.npy'
        self.yaw = np.array([float(r['yaw_deg']) for r in rows], np.float32); self.age = np.array([float(r['age']) for r in rows], np.float32)
        self.ok = np.isfinite(self.yaw) & np.isfinite(self.age); self.idx = np.where(self.ok)[0]
        self.r = repeats(self.yaw[self.idx], self.age[self.idx], beta, cap)
        self.cdf = np.cumsum(self.r / self.r.sum()); self.rng = np.random.default_rng(seed)

    def draw(self, n):
        return self.idx[np.searchsorted(self.cdf, self.rng.random(n)).clip(0, len(self.idx) - 1)]

    def labels(self, n):
        i = self.draw(n); s = np.where(self.rng.random(n) < .5, -1, 1)
        return torch.from_numpy((self.yaw[i] * s).astype(np.float32)), torch.from_numpy(self.age[i])

    def batch(self, n):
        i = self.draw(n); f = self.rng.random(n) < .5
        x = np.stack([self.X[j][:, :, ::-1] if g else self.X[j] for j, g in zip(i, f)])
        return torch.from_numpy(x.copy()), torch.from_numpy(np.where(f, -self.yaw[i], self.yaw[i]).astype(np.float32)), torch.from_numpy(self.age[i])


def to01(x_uint8, dev):
    return x_uint8.to(dev, non_blocking=True).float() / 255.


def _dec(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert('RGB')
    if im.size != (256, 256): im = im.resize((256, 256), Image.LANCZOS)
    return np.asarray(im).transpose(2, 0, 1)


def _iter(src, want):
    '''(file name, encoded bytes) in a fixed order'''
    if os.path.isfile(src):
        z = zipfile.ZipFile(src)
        for n in (want or sorted(n for n in z.namelist() if n.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')))): yield n, z.read(n)
        return
    pq = sorted(glob.glob(os.path.join(src, '**', '*.parquet'), recursive=True))
    if pq:
        assert not want, '--labels selection needs an image folder or zip'
        import pyarrow.parquet as P; k = 0
        for f in pq:
            for b in P.ParquetFile(f).iter_batches(512, columns=['image']):
                for r in b.column(0).to_pylist(): yield f'{k:06d}', r['bytes']; k += 1
        return
    fs = want or sorted(os.path.relpath(p, src) for p in glob.glob(os.path.join(src, '**', '*'), recursive=True) if p.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')))
    for n in fs: yield n, open(os.path.join(src, n), 'rb').read()


def build(a):
    from multiprocessing import Pool
    import shutil
    os.makedirs(a.out, exist_ok=True); names = []
    want = [r['file'] for r in csv.DictReader(open(a.labels))] if a.labels else None
    raw = os.path.join(a.out, 'images.raw')
    def gen():
        for n, b in _iter(a.src, want): names.append(n); yield b
    with Pool(24) as p, open(raw, 'wb') as f:
        for x in p.imap(_dec, gen(), 64): f.write(x.tobytes())
    R = np.memmap(raw, np.uint8, 'r', shape=(len(names), 3, 256, 256))
    M = np.lib.format.open_memmap(os.path.join(a.out, 'images.npy'), 'w+', np.uint8, R.shape)
    for s in range(0, len(R), 4096): M[s:s + 4096] = R[s:s + 4096]
    M.flush(); del R, M; os.remove(raw)
    open(os.path.join(a.out, 'names.txt'), 'w').write('\n'.join(names))
    if a.labels: shutil.copy(a.labels, os.path.join(a.out, 'labels.csv'))
    print('images', len(names))


@torch.no_grad()
def bootstrap(a):
    from balanced_mapper import Est
    from src.Crop import Crop_and_resize
    dev = torch.device('cuda'); E = Est(dev); X = np.load(os.path.join(a.out, 'images.npy'), mmap_mode='r'); Y, A = [], []
    for s in range(0, len(X), 256):
        o = E(Crop_and_resize(to01(torch.from_numpy(X[s:s + 256].copy()), dev))); Y.append(o['yaw'].cpu()); A.append(o['age'].cpu())
    y, g = torch.cat(Y).numpy(), torch.cat(A).numpy(); names = open(os.path.join(a.out, 'names.txt')).read().split('\n')
    with open(os.path.join(a.out, 'labels.csv'), 'w') as f:
        f.write('file,yaw_deg,age,source\n'); f.writelines(f'{n},{u:.2f},{v:.2f},ffhq_bootstrap\n' for n, u, v in zip(names, y, g))
    r = repeats(y, g)
    for t, w in (('raw', None), ('rebalanced', r)):
        print(t, '% per cell (rows |yaw| <10,30,50,70,90; cols age <13,20,35,50,65,65+)')
        h = np.bincount(cells(y, g), w, 30).reshape(5, 6); print(np.round(100 * h / h.sum(), 2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['build', 'bootstrap'])
    p.add_argument('--src'); p.add_argument('--out', required=True); p.add_argument('--labels', default='')
    a = p.parse_args(); globals()[a.cmd](a)
