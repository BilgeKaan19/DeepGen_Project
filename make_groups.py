'''Write group.npy (identity group of every row) for a mix made by make_mix_dataset.py, for train.py --pair_loss.
K per part = how many consecutive rows of that part belong to one identity (1 = every row its own identity):
    python make_groups.py data/mix_sg128k_eg3dref64k_mvref64k 1 1 4
Only adds group.npy; the images / embeddings are not touched.'''
import json, os, sys
import numpy as np
root, Ks = sys.argv[1], [int(k) for k in sys.argv[2:]]
parts = json.load(open(os.path.join(root, 'meta.json')))['parts']
assert len(parts) == len(Ks), f'{len(parts)} parts, {len(Ks)} K values'
g, nxt = [], 0
for (d, n), K in zip(parts, Ks):
    assert n % K == 0, (d, n, K)
    if K > 1:   # check the identity-major layout claimed by the source dataset
        m = json.load(open(os.path.join(d, 'meta.json')))
        assert m.get('views', K) == K and not m.get('single'), (d, m.get('views'), m.get('single'))
    g.append(nxt + np.arange(n) // K); nxt += n // K
g = np.concatenate(g).astype(np.int64)
np.save(os.path.join(root, 'group.npy'), g)
print(f'{len(g)} rows, {nxt} groups -> {root}/group.npy')
