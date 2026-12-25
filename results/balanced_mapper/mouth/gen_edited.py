'''Edited StyleGAN faces for training MouthNet on the deployment domain (aged / turned faces, where the mouth opens).
All synthetic: frozen StyleGAN2-FFHQ + the linear / bm1 / bm2 mappers. Writes edited.npy (N,3,112,112) uint8.
    .venv/bin/python results/balanced_mapper/mouth/gen_edited.py [--n_per 8000]'''
import os, sys, argparse, types
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, ROOT)
import numpy as np, torch
import balanced_mapper as BM, age_mapper as AM
p = argparse.ArgumentParser(); p.add_argument('--n_per', type=int, default=8000); p.add_argument('--bs', type=int, default=50)
a = p.parse_args(); dev = torch.device('cuda'); torch.manual_seed(1)
G = AM.load_G(dev); out = []
for k, name in enumerate(['linear', 'bm1', 'bm2']):
    M = BM.build(dev, linear_only=True).eval() if name == 'linear' else BM.load_mapper(dev, name)
    for s in range(0, a.n_per, a.bs):
        with torch.no_grad():
            w = G.mapping(torch.randn(a.bs, 512, device=dev), None, truncation_psi=1.0)[:, 0]
            t = types.SimpleNamespace(yaw_max=50, age_lo=12, age_hi=80, rel_age=35 if (s // a.bs) % 2 else 0)
            yt, at = BM.sample_targets(a.bs, t, dev, age0=M.predict(w)[1])
            x = BM.render(G, M(w, yt, at)[0])
        out.append((x * 255).round().byte().cpu().numpy())
    print(name, 'done', flush=True)
np.save(os.path.join(HERE, 'edited.npy'), np.concatenate(out)); print('saved', sum(len(o) for o in out))
