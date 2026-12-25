'''Concatenate cached datasets (generate_dataset.py / build_real_dataset.py / eg3d_faces.py format) into one,
taking the first n_i items of each (DIR:N) or the items listed in an index file (DIR@idx.npy):
    python make_mix_dataset.py --out DIR data/synth_256k:192000 data/eg3d_64k:64000
    python make_mix_dataset.py --out DIR data/casia_real@results/finetune/casia_frontal_idx.npy'''
import argparse, json, os, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('parts', nargs='+', help='DIR:N or DIR@idx.npy')
a = p.parse_args()
parts = []
for x in a.parts:
    if '@' in x:
        d, f = x.rsplit('@', 1)
        parts.append((d, np.sort(np.load(f))))
    else:
        d, n = x.rsplit(':', 1)
        parts.append((d, np.arange(int(n))))
N = sum(len(ix) for _, ix in parts)
os.makedirs(a.out, exist_ok=True)
shapes = {'images': ((3, 112, 112), np.uint8), 'teacher_emb': ((512,), np.float32), 'w': ((512,), np.float32)}
src = []
for k, (shp, dt) in shapes.items():
    O = np.lib.format.open_memmap(os.path.join(a.out, f'{k}.npy'), mode='w+', dtype=dt, shape=(N,) + shp)
    s = 0
    for d, ix in parts:
        X = np.load(os.path.join(d, f'{k}.npy'), mmap_mode='r')
        assert len(X) > ix[-1], (d, len(X), ix[-1])
        n = len(ix)
        for i in range(0, n, 20000):
            j = ix[i:i + 20000]
            O[s + i:s + i + len(j)] = X[j] if not np.array_equal(j, np.arange(j[0], j[0] + len(j))) else X[j[0]:j[0] + len(j)]
        s += n
    O.flush()
src = np.concatenate([np.full(len(ix), i, np.int8) for i, (_, ix) in enumerate(parts)])
np.save(os.path.join(a.out, 'source.npy'), src)
json.dump({'format_version': 1, 'n': N, 'done': N, 'complete': True, 'source': 'mix',
           'parts': [[os.path.abspath(d), int(len(ix))] for d, ix in parts], 'image_size': 112, 'w_dim': 512,
           'created': time.strftime('%Y-%m-%d %H:%M:%S')}, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print(N, 'items ->', a.out)
