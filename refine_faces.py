'''
Diffusion refinement of cached synthetic faces (SDEdit-style img2img with SDXL-Turbo).

The real-data tests showed the student gains most from faces that LOOK real -- especially profiles:
~34k real profile photos closed ~1.9 pose points, while far more EG3D profiles closed ~0.6. This adds
real-photo texture, lighting and capture conditions to aligned synthetic crops while keeping pose,
alignment and (mostly) identity: low strength, 1-2 denoising steps.

Runs in a separate environment (torch 2.x + diffusers); the teacher embeddings are computed afterwards
in the training env by embed_dataset.py, which also reports how well identity survived.
    uv venv --python 3.10 .venv-diff
    uv pip install --python .venv-diff/bin/python --index-strategy unsafe-best-match \\
        --extra-index-url https://download.pytorch.org/whl/cu121 "torch==2.4.1+cu121" diffusers==0.30.3 \\
        transformers==4.44.2 accelerate==0.34.2 safetensors "numpy<2" pillow

    python eg3d_faces.py render512 --src data/eg3d_64k --out data/eg3d_64k_r512        # sharp 512 renders
    .venv-diff/bin/python refine_faces.py pilot  --src data/eg3d_64k --r512 ...        # strength sweep
    .venv-diff/bin/python refine_faces.py refine --src data/eg3d_64k --r512 data/eg3d_64k_r512 --out data/eg3d_64k_ref
    python embed_dataset.py embed --dir data/eg3d_64k_ref --ref data/eg3d_64k --teacher_fp16
StyleGAN faces (--stylegan): each face is re-rendered at 256 from its cached w (StyleGAN noise is random, so the
render differs slightly from the cached crop), upsampled 2x to 512, refined, and cropped with the original
Crop_and_resize -- same alignment as SynthDistill.
    .venv-diff/bin/python refine_faces.py refine --src data/synth_256k --stylegan --n 192000 --out data/synth_192k_ref
Refining upsampled 112 crops instead of 512 renders blurs and 'beautifies' faces (pilot 1) -- avoid.
'''
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NEUTRAL = ['a photo', 'a photo of a person', 'a candid photo of a person', 'a snapshot of a person',
           'a press photo of a person', 'an amateur photo of a person', 'a photo of a person, jpeg',
           'an old photo of a person', 'a photo of a person, indoor', 'a photo of a person, outdoor']
LIGHT = ['natural daylight', 'indoor lighting', 'outdoor', 'camera flash', 'soft window light', 'dim light',
         'harsh sunlight', 'office lighting', 'evening light', 'studio lighting']
CAPTURE = ['', '', 'slightly blurry', 'jpeg artifacts', 'film grain', 'old photograph', 'webcam photo',
           'low resolution photo', 'press photo', 'candid snapshot']


def prompts(n, rng, style='neutral'):
    if style == 'neutral':
        return [NEUTRAL[rng.randint(len(NEUTRAL))] for _ in range(n)]
    out = []
    for _ in range(n):
        c = CAPTURE[rng.randint(len(CAPTURE))]
        out.append(f'a realistic photograph of a person\'s face, {LIGHT[rng.randint(len(LIGHT))]}'
                   + (f', {c}' if c else '') + ', natural skin texture')
    return out


def load_pipe(device):
    from diffusers import AutoPipelineForImage2Image
    pipe = AutoPipelineForImage2Image.from_pretrained('stabilityai/sdxl-turbo', torch_dtype=torch.float16,
                                                      variant='fp16').to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    return pipe


class StyleGANSource:
    '''cached w -> StyleGAN2 256 render in [0,1], upsampled to 512 (needs setuptools<70 in .venv-diff).'''
    def __init__(self, src, dev):
        import sys
        sys.path.insert(0, SCRIPT_DIR)
        from src.stylegan_utils import load_stylegan
        meta = json.load(open(os.path.join(src, 'meta.json')))
        self.G = load_stylegan(os.path.join(SCRIPT_DIR, 'stylegan3'), meta['stylegan_pkl'], dev, ref_ops=True)
        self.W = np.load(os.path.join(src, 'w.npy'), mmap_mode='r')
        self.dev = dev

    def __len__(self):
        return len(self.W)

    @torch.no_grad()
    def __getitem__(self, sl):
        w = torch.from_numpy(np.array(self.W[sl])).to(self.dev)
        img = self.G.synthesis(w.unsqueeze(1).repeat([1, self.G.num_ws, 1]))
        img = (torch.clamp(img, -1, 1) + 1) / 2.0
        return F.interpolate(img, size=512, mode='bicubic', align_corners=False).clamp(0, 1)


def sg_crop(x):
    import sys
    sys.path.insert(0, SCRIPT_DIR)
    from src.Crop import Crop_and_resize
    return Crop_and_resize(x)


@torch.no_grad()
def keep_low(out, src, sigma):
    '''identity-keeping blend: low frequencies (colour, shading, face shape) from the source render,
    high frequencies (skin texture, photo detail) from the diffusion output. sigma in px of the 512 image.'''
    k = int(4 * sigma) | 1
    t = torch.arange(k, device=out.device, dtype=torch.float32) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    def blur(x):
        c = x.shape[1]; x = F.pad(x, (k // 2,) * 4, mode='reflect')
        x = F.conv2d(x, g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
        return F.conv2d(x, g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)
    return (out - blur(out) + blur(src)).clamp(0, 1)


@torch.no_grad()
def refine(pipe, u8, strength, steps, prompt_list, seed, size=512, lmk=None, crop=None, low_sigma=0.):
    '''u8: (B,3,H,W) uint8 numpy -> refined ArcFace crops (B,3,112,112) uint8 numpy.
    112 crops are upsampled first (blurry -- not recommended); 512 renders are refined natively and then
    aligned with their 512-px landmarks (lmk, (B,5,2)).'''
    dev = pipe.device
    x = u8 if torch.is_tensor(u8) else torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float() / 255.
    if x.shape[-1] != size:
        x = F.interpolate(x, size=size, mode='bicubic', align_corners=False).clamp(0, 1)
    g = torch.Generator(device=dev).manual_seed(seed)
    out = pipe(prompt=prompt_list, image=x, strength=strength, num_inference_steps=steps, guidance_scale=0.0,
               generator=g, output_type='pt').images.float()               # (B,3,size,size) in [0,1]
    if low_sigma > 0:
        out = keep_low(out, x, low_sigma)
    if crop is not None:
        out = crop(out)
    elif lmk is not None:
        from eg3d_faces import align
        out = align(out, torch.as_tensor(lmk, device=dev))
    else:
        out = F.interpolate(out, size=112, mode='bilinear', align_corners=False, antialias=True)
    return (out.clamp(0, 1) * 255).round().byte().cpu().numpy()


def crop512(u8, lmk, dev):
    from eg3d_faces import align
    x = torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float() / 255.
    return (align(x, torch.as_tensor(lmk, device=dev)).clamp(0, 1) * 255).round().byte().cpu().numpy()


def pilot_indices(src, n):
    pose = np.load(os.path.join(src, 'pose.npy'))
    deg = np.degrees(np.abs(pose[:, 0]))
    pick = []
    for lo in (0, 20, 40, 55, 63):                                           # a spread of yaws
        pick += list(np.where((deg >= lo) & (deg < lo + 7))[0][:3])
    return np.array(pick[:n]), deg


def cmd_pilot(a):
    '''--r512 DIR: refine the 512 renders written by `eg3d_faces.py render512 --idx <pilot idx>`'''
    dev = torch.device('cuda')
    pipe = load_pipe(dev)
    crop = None
    if a.stylegan:
        sg = StyleGANSource(a.src, dev)
        pick, deg = np.arange(a.n), np.zeros(a.n)
        src, lmk, crop = sg[pick], None, sg_crop
        orig = (crop(src).clamp(0, 1) * 255).round().byte().cpu().numpy()
    elif a.r512:
        pick, deg = pilot_indices(a.src, a.n)
        assert np.array_equal(np.load(os.path.join(a.r512, 'src_idx.npy')), pick)
        src = np.load(os.path.join(a.r512, 'images512.npy'))
        lmk = np.load(os.path.join(a.r512, 'lmk512.npy'))
        orig = crop512(src, lmk, dev)
    else:
        pick, deg = pilot_indices(a.src, a.n)
        src = np.asarray(np.load(os.path.join(a.src, 'images.npy'), mmap_mode='r')[pick])
        lmk, orig = None, src
    pl = prompts(len(pick), np.random.RandomState(0), a.prompt_style)
    res = {'idx': pick, 'yaw_deg': deg[pick], 'orig': orig, 'strengths': np.array([f'{st}x{s}' for st, s in a.configs])}
    for st, s in a.configs:
        t0 = time.time()
        res[f'{st}x{s}'] = refine(pipe, src, s, st, pl, 0, lmk=lmk, crop=crop)
        print(f'steps {st} strength {s}: {len(pick) / (time.time() - t0):.1f} img/s', flush=True)
    out = os.path.join(SCRIPT_DIR, 'results', 'refine', a.name + '.npz')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, prompts=np.array(pl), **res)
    print('->', out)


def cmd_refine(a):
    dev = torch.device('cuda')
    pipe = load_pipe(dev)
    crop = None
    if a.stylegan:
        imgs, lmks, crop = StyleGANSource(a.src, dev), None, sg_crop
    elif a.r512:   # native 512 renders + landmarks from `eg3d_faces.py render512` (recommended)
        imgs = np.load(os.path.join(a.r512, 'images512.npy'), mmap_mode='r')
        lmks = np.load(os.path.join(a.r512, 'lmk512.npy'))
    else:
        imgs, lmks = np.load(os.path.join(a.src, 'images.npy'), mmap_mode='r'), None
    n = len(imgs) if a.n <= 0 else min(a.n, len(imgs))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'images.npy')
    done_path = os.path.join(a.out, 'refine_progress.json')
    if os.path.isfile(path) and os.path.isfile(done_path):
        OUT = np.load(path, mmap_mode='r+')
        start = json.load(open(done_path))['done']
    else:
        OUT = np.lib.format.open_memmap(path, mode='w+', dtype=np.uint8, shape=(n, 3, 112, 112))
        start = 0
    rng = np.random.RandomState(a.seed)
    allp = prompts(n, rng, a.prompt_style)
    t0 = time.time()
    for s in range(start, n, a.bs):
        e = min(s + a.bs, n)
        OUT[s:e] = refine(pipe, imgs[s:e], a.strength, a.steps, allp[s:e], a.seed + s,
                          lmk=None if lmks is None else lmks[s:e], crop=crop, low_sigma=a.low_sigma)
        if (s // a.bs) % 50 == 0:
            OUT.flush()
            json.dump({'done': e}, open(done_path, 'w'))
            print(f'   {e}/{n}  {(e - start) / (time.time() - t0):.1f} img/s', flush=True)
    OUT.flush()
    json.dump({'done': n}, open(done_path, 'w'))
    with open(os.path.join(a.out, 'prompts.txt'), 'w') as f:
        f.write('\n'.join(allp))
    json.dump({'src': os.path.abspath(a.src), 'r512': a.r512, 'stylegan': a.stylegan, 'prompt_style': a.prompt_style,
               'n': n, 'strength': a.strength, 'steps': a.steps, 'low_sigma': a.low_sigma,
               'model': 'stabilityai/sdxl-turbo', 'seed': a.seed,
               'created': time.strftime('%Y-%m-%d %H:%M:%S')}, open(os.path.join(a.out, 'refine.json'), 'w'), indent=1)
    print(f'{n} refined faces -> {a.out}  (next: embed_dataset.py)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('pilot'); s.add_argument('--src', required=True); s.add_argument('--n', type=int, default=15)
    s.add_argument('--r512', default=None); s.add_argument('--name', default='pilot')
    s.add_argument('--configs', type=lambda x: (int(x.split('x')[0]), float(x.split('x')[1])), nargs='+',
                   default=[(4, 0.25), (8, 0.125), (8, 0.25), (8, 0.375)], help='STEPSxSTRENGTH, e.g. 8x0.125')
    s.add_argument('--prompt_style', choices=['neutral', 'rich'], default='neutral')
    s.add_argument('--stylegan', action='store_true', help='--src is a StyleGAN cached dataset (re-render from w)')
    s = sub.add_parser('refine'); s.add_argument('--src', required=True); s.add_argument('--out', required=True)
    s.add_argument('--n', type=int, default=0); s.add_argument('--strength', type=float, default=0.375)
    s.add_argument('--steps', type=int, default=8); s.add_argument('--bs', type=int, default=16)
    s.add_argument('--r512', default=None); s.add_argument('--prompt_style', choices=['neutral', 'rich'], default='neutral')
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--low_sigma', type=float, default=0., help='>0: keep the source low frequencies (identity-keeping refine)')
    s.add_argument('--stylegan', action='store_true', help='--src is a StyleGAN cached dataset (re-render from w)')
    a = p.parse_args()
    {'pilot': cmd_pilot, 'refine': cmd_refine}[a.cmd](a)


if __name__ == '__main__':
    main()
