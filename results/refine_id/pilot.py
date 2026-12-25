'''Identity-keeping refine pilot (.venv-diff): first N EG3D 512 renders x configs (strength, low_sigma).'''
import os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from refine_faces import load_pipe, refine, prompts, crop512
N = 256; BS = 16; dev = torch.device('cuda')
R = 'data/eg3d_64k_r512'
imgs = np.load(f'{R}/images512.npy', mmap_mode='r'); lmk = np.load(f'{R}/lmk512.npy')
pipe = load_pipe(dev)
pl = prompts(64000, np.random.RandomState(0), 'neutral')[:N]
CONF = [(0.375, 0), (0.375, 4), (0.375, 8), (0.375, 16), (0.25, 0), (0.25, 8)]
res = {'src': np.concatenate([crop512(imgs[s:s + BS], lmk[s:s + BS], dev) for s in range(0, N, BS)])}
for st, sig in CONF:
    t0 = time.time()
    res[f's{st}_l{sig}'] = np.concatenate([refine(pipe, imgs[s:s + BS], st, 8, pl[s:s + BS], s, lmk=lmk[s:s + BS], low_sigma=sig)
                                          for s in range(0, N, BS)])
    print(st, sig, f'{N / (time.time() - t0):.1f} img/s', flush=True)
np.savez('results/refine_id/pilot.npz', **res)
