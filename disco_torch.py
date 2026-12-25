'''
PyTorch port of DiscoFaceGAN (Deng et al., CVPR 2020) for generator fine-tuning: the four coefficient VAE
decoders (z -> 3DMM lambda), the StyleGAN1 mapping + synthesis networks at 256, the attribute-preserving
truncation of generate_images.py, and the StyleGAN1 discriminator. Weights keep TF's equalized-learning-rate
parameterization (stored value x runtime coefficient), so fine-tuning sees the same effective learning rates
as the original training (mapping lrmul 0.01).

    .venv-tf/bin/python disco_faces.py export     # TF weights + reference outputs -> discofacegan/pretrained/*.npz
    python disco_torch.py check                    # torch vs TF on the references (coeff, w, images, D scores)
    python disco_torch.py generate --out data/discoft_64k --ckpt results/discoft/base/G.pt   # same latents as disco_64k

    from disco_torch import load
    G, D = load(dev)                               # DiscoG, DiscoD (eval mode, fp32)
    img, coeff = G(lat, noise, rot=rot, rot_mask=(0, 1, 0))      # img in [-1, 1], (B, 3, 256, 256)
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DISCO_DIR = os.path.join(SCRIPT_DIR, 'discofacegan')
SRC_NPZ = os.path.join(DISCO_DIR, 'pretrained', 'discofacegan_torch_src.npz')
PT = os.path.join(DISCO_DIR, 'pretrained', 'discofacegan_torch.pt')
AVG_W_ID = os.path.join(DISCO_DIR, 'pretrained', 'discofacegan_ffhq256-average_w_id.txt')

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ID, N_EXP, N_GAMMA, N_ROT, N_NOISE = 128, 32, 16, 3, 32
C_ID, C_EXP, C_ROT, C_GAMMA = 160, 64, 3, 27            # lambda layout: id | exp | rot | gamma (| noise)
N_LAT = N_ID + N_EXP + N_GAMMA + N_ROT
SQRT2 = float(np.sqrt(2))
NUM_LAYERS = 14                                          # 2 per resolution 4..256
TRUNC_LAYERS = 8                                         # generate_images.truncate_generation


# ---------------------------------------------------------------------------------------------- primitives
class EqDense(nn.Module):
    def __init__(self, fin, fout, gain=SQRT2, lrmul=1.0, act=False):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(fout, fin))
        self.bias = nn.Parameter(torch.zeros(fout))
        self.coef, self.lrmul, self.act = gain / np.sqrt(fin) * lrmul, lrmul, act

    def forward(self, x):
        x = F.linear(x.flatten(1), self.weight * self.coef, self.bias * self.lrmul)
        return F.leaky_relu(x, 0.2) if self.act else x


def conv_weight(w, coef):
    return w * coef                                                     # (out, in, k, k)


def fused_up_weight(w):
    '''TF upscale2d_conv2d (fused): 3x3 conv after nearest x2 == 4x4 transposed conv, stride 2'''
    w = w.permute(1, 0, 2, 3)                                           # (in, out, 3, 3)
    w = F.pad(w, (1, 1, 1, 1))
    return w[..., 1:, 1:] + w[..., :-1, 1:] + w[..., 1:, :-1] + w[..., :-1, :-1]


def fused_down_weight(w):
    '''TF conv2d_downscale2d (fused): 3x3 conv then 2x2 average == 4x4 conv, stride 2'''
    w = F.pad(w, (1, 1, 1, 1))
    return (w[..., 1:, 1:] + w[..., :-1, 1:] + w[..., 1:, :-1] + w[..., :-1, :-1]) * 0.25


class Blur(nn.Module):
    def __init__(self):
        super().__init__()
        f = torch.tensor([1., 2., 1.])
        f = f[:, None] * f[None, :]
        self.register_buffer('f', (f / f.sum())[None, None], persistent=False)

    def forward(self, x):
        return F.conv2d(x, self.f.expand(x.shape[1], 1, 3, 3), padding=1, groups=x.shape[1])


def instance_norm(x, eps=1e-8):
    x = x - x.mean((2, 3), keepdim=True)
    return x * torch.rsqrt(x.square().mean((2, 3), keepdim=True) + eps)


# ---------------------------------------------------------------------------------------------- generator
class SynthLayer(nn.Module):
    '''conv (optionally upsampling, + blur) -> noise -> bias -> lrelu -> instance norm -> style modulation'''
    def __init__(self, fin, fout, res, up=False, const=False):
        super().__init__()
        self.const, self.up, self.res = const, up, res
        if const:
            self.const_input = nn.Parameter(torch.ones(1, fout, 4, 4))
        else:
            self.weight = nn.Parameter(torch.zeros(fout, fin, 3, 3))
            self.coef = SQRT2 / np.sqrt(9 * fin)
            self.fused = up and res >= 128                              # fused_scale='auto': output >= 128
            self.blur = Blur() if up else None
        self.noise_strength = nn.Parameter(torch.zeros(fout))
        self.bias = nn.Parameter(torch.zeros(fout))
        self.register_buffer('noise_const', torch.zeros(1, 1, res, res))
        self.style = EqDense(512, 2 * fout, gain=1.0)

    def forward(self, x, w, noise_mode='const'):
        if self.const:
            x = self.const_input.expand(w.shape[0], -1, -1, -1)
        else:
            wt = conv_weight(self.weight, self.coef)
            if self.up and self.fused:
                x = F.conv_transpose2d(x, fused_up_weight(wt), stride=2, padding=1)
            else:
                if self.up:
                    x = F.interpolate(x, scale_factor=2, mode='nearest')
                x = F.conv2d(x, wt, padding=1)
            if self.up:
                x = self.blur(x)
        if noise_mode == 'random':
            noise = torch.randn(x.shape[0], 1, self.res, self.res, device=x.device, dtype=x.dtype)
        else:
            noise = self.noise_const
        if noise_mode != 'none':
            x = x + noise * self.noise_strength.view(1, -1, 1, 1)
        x = F.leaky_relu(x + self.bias.view(1, -1, 1, 1), 0.2)
        x = instance_norm(x)
        s = self.style(w).view(-1, 2, x.shape[1], 1, 1)
        return x * (s[:, 0] + 1) + s[:, 1]


def nf(stage, fmap_base=8192, fmap_max=512):
    return min(int(fmap_base / 2.0 ** stage), fmap_max)


class Synthesis(nn.Module):
    def __init__(self, resolution=256):
        super().__init__()
        self.log2 = int(np.log2(resolution))
        layers = [SynthLayer(0, nf(1), 4, const=True), SynthLayer(nf(1), nf(1), 4)]
        for r in range(3, self.log2 + 1):
            layers += [SynthLayer(nf(r - 2), nf(r - 1), 2 ** r, up=True), SynthLayer(nf(r - 1), nf(r - 1), 2 ** r)]
        self.layers = nn.ModuleList(layers)
        self.torgb_weight = nn.Parameter(torch.zeros(3, nf(self.log2 - 1), 1, 1))
        self.torgb_bias = nn.Parameter(torch.zeros(3))
        self.torgb_coef = 1.0 / np.sqrt(nf(self.log2 - 1))

    def forward(self, ws, noise_mode='const'):                          # ws: (B, 14, 512)
        x = None
        for i, layer in enumerate(self.layers):
            x = layer(x, ws[:, i], noise_mode)
        return F.conv2d(x, self.torgb_weight * self.torgb_coef, self.torgb_bias)


class Mapping(nn.Module):
    def __init__(self, fin=C_ID + C_EXP + C_ROT + C_GAMMA + N_NOISE, n=8):
        super().__init__()
        self.net = nn.Sequential(*[EqDense(fin if i == 0 else 512, 512, lrmul=0.01, act=True) for i in range(n)])

    def forward(self, x):
        return self.net(x)


class CoeffDecoder(nn.Module):
    def __init__(self, fin, ch, fout):
        super().__init__()
        self.fc = nn.ModuleList([nn.Linear(fin if i == 0 else ch, ch) for i in range(3)])
        self.x_hat = nn.Linear(ch, fout)

    def forward(self, z):
        for fc in self.fc:
            z = F.relu(fc(z))
        return self.x_hat(z)


class DiscoG(nn.Module):
    '''z (id 128 | exp 32 | gamma 16 | rot 3) + noise 32 -> 3DMM lambda (VAEs, frozen in the original training)
    -> W (+ attribute-preserving truncation on layers 0..7) -> 256 image in [-1, 1]'''
    def __init__(self):
        super().__init__()
        self.vae = nn.ModuleDict({'id': CoeffDecoder(N_ID, 512, C_ID), 'exp': CoeffDecoder(N_EXP, 256, C_EXP),
                                  'gamma': CoeffDecoder(N_GAMMA, 128, C_GAMMA), 'rot': CoeffDecoder(N_ROT, 32, C_ROT)})
        self.mapping = Mapping()
        self.synthesis = Synthesis()
        self.register_buffer('w_avg_id', torch.zeros(NUM_LAYERS, 512))

    def coeffs(self, lat, rot=None, rot_mask=(0., 0., 0.)):
        i, e, g = N_ID, N_ID + N_EXP, N_ID + N_EXP + N_GAMMA
        c_rot = self.vae['rot'](lat[:, g:g + N_ROT])
        if rot is not None:
            m = torch.as_tensor(rot_mask, dtype=lat.dtype, device=lat.device)
            c_rot = m * rot + (1 - m) * c_rot
        return torch.cat([self.vae['id'](lat[:, :i]), self.vae['exp'](lat[:, i:e]), c_rot,
                          self.vae['gamma'](lat[:, e:g])], 1)

    def ws(self, coeff, noise, psi=0.7):
        w = self.mapping(torch.cat([coeff, noise], 1))[:, None].expand(-1, NUM_LAYERS, -1)
        if psi == 1:
            return w
        coeff_id = torch.cat([coeff[:, :C_ID], torch.zeros_like(coeff[:, C_ID:]), torch.zeros_like(noise)], 1)
        w_id = self.mapping(coeff_id)[:, None]
        w_tr = w + (self.w_avg_id[None] - w_id) * (1 - psi)
        return torch.cat([w_tr[:, :TRUNC_LAYERS], w[:, TRUNC_LAYERS:]], 1)

    def forward(self, lat, noise, rot=None, rot_mask=(0., 0., 0.), psi=0.7, noise_mode='const', return_ws=False):
        coeff = self.coeffs(lat, rot, rot_mask)
        ws = self.ws(coeff, noise, psi)
        img = self.synthesis(ws, noise_mode)
        return (img, coeff, ws) if return_ws else (img, coeff)


def to_uint8_range(img):
    return ((img + 1) * 127.5).clamp(0, 255)


# ---------------------------------------------------------------------------------------------- discriminator
class DBlock(nn.Module):
    def __init__(self, fin, fout, res):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(fin, fin, 3, 3)); self.b0 = nn.Parameter(torch.zeros(fin))
        self.w1 = nn.Parameter(torch.zeros(fout, fin, 3, 3)); self.b1 = nn.Parameter(torch.zeros(fout))
        self.coef = SQRT2 / np.sqrt(9 * fin)
        self.fused = res >= 128                                         # fused_scale='auto': input >= 128
        self.blur = Blur()

    def forward(self, x):
        x = F.leaky_relu(F.conv2d(x, self.w0 * self.coef, self.b0, padding=1), 0.2)
        x = self.blur(x)
        w1 = self.w1 * self.coef
        if self.fused:
            x = F.conv2d(x, fused_down_weight(w1), stride=2, padding=1)
        else:
            x = F.avg_pool2d(F.conv2d(x, w1, padding=1), 2)
        return F.leaky_relu(x + self.b1.view(1, -1, 1, 1), 0.2)


def minibatch_stddev(x, group_size=4):
    N, C, H, W = x.shape
    G = min(group_size, N)
    y = x.reshape(G, -1, 1, C, H, W)
    y = (y - y.mean(0, keepdim=True)).square().mean(0)
    y = torch.sqrt(y + 1e-8).mean((2, 3, 4)).mean(1)                    # (M,)
    y = y.view(-1, 1, 1, 1).repeat(G, 1, H, W)
    return torch.cat([x, y], 1)


class DiscoD(nn.Module):
    def __init__(self, resolution=256):
        super().__init__()
        log2 = int(np.log2(resolution))
        self.fromrgb_w = nn.Parameter(torch.zeros(nf(log2 - 1), 3, 1, 1))
        self.fromrgb_b = nn.Parameter(torch.zeros(nf(log2 - 1)))
        self.fromrgb_coef = SQRT2 / np.sqrt(3)
        self.blocks = nn.ModuleList([DBlock(nf(r - 1), nf(r - 2), 2 ** r) for r in range(log2, 2, -1)])
        self.conv_w = nn.Parameter(torch.zeros(nf(1), nf(1) + 1, 3, 3)); self.conv_b = nn.Parameter(torch.zeros(nf(1)))
        self.conv_coef = SQRT2 / np.sqrt(9 * (nf(1) + 1))
        self.dense0 = EqDense(nf(1) * 16, nf(0), act=True)
        self.dense1 = EqDense(nf(0), 1, gain=1.0)

    def forward(self, img):                                             # img in [-1, 1]
        x = F.leaky_relu(F.conv2d(img, self.fromrgb_w * self.fromrgb_coef, self.fromrgb_b), 0.2)
        for b in self.blocks:
            x = b(x)
        x = minibatch_stddev(x)
        x = F.leaky_relu(F.conv2d(x, self.conv_w * self.conv_coef, self.conv_b, padding=1), 0.2)
        return self.dense1(self.dense0(x))


# ---------------------------------------------------------------------------------------------- conversion
def _conv(v):                                                           # TF (k, k, in, out) -> torch (out, in, k, k)
    return torch.from_numpy(np.ascontiguousarray(v.transpose(3, 2, 0, 1)))


def _dense(v):                                                          # TF (in, out) -> torch (out, in)
    return torch.from_numpy(np.ascontiguousarray(v.T))


def _t(v):
    return torch.from_numpy(np.ascontiguousarray(v))


def convert(npz=SRC_NPZ):
    s = np.load(npz)
    G, D = DiscoG(), DiscoD()
    sd = {}
    for name in ('id', 'exp', 'gamma', 'rot'):
        p = f'VAE/{name}/stage1/decoder/'
        for i in range(3):
            sd[f'vae.{name}.fc.{i}.weight'] = _dense(s[p + f'fc{i}/kernel']); sd[f'vae.{name}.fc.{i}.bias'] = _t(s[p + f'fc{i}/bias'])
        sd[f'vae.{name}.x_hat.weight'] = _dense(s[p + 'x_hat/kernel']); sd[f'vae.{name}.x_hat.bias'] = _t(s[p + 'x_hat/bias'])
    for i in range(8):
        sd[f'mapping.net.{i}.weight'] = _dense(s[f'G/G_mapping/Dense{i}/weight'])
        sd[f'mapping.net.{i}.bias'] = _t(s[f'G/G_mapping/Dense{i}/bias'])
    scopes = ['4x4/Const', '4x4/Conv'] + [f'{2 ** r}x{2 ** r}/{c}' for r in range(3, 9) for c in ('Conv0_up', 'Conv1')]
    for i, sc in enumerate(scopes):
        p, q = f'G/G_synthesis/{sc}/', f'synthesis.layers.{i}.'
        if i == 0:
            sd[q + 'const_input'] = _t(s[p + 'const'])
        else:
            sd[q + 'weight'] = _conv(s[p + 'weight'])
        sd[q + 'noise_strength'] = _t(s[p + 'Noise/weight'])
        sd[q + 'bias'] = _t(s[p + 'bias'])
        sd[q + 'noise_const'] = _t(s[f'G/G_synthesis/noise{i}'])
        sd[q + 'style.weight'] = _dense(s[p + 'StyleMod/weight']); sd[q + 'style.bias'] = _t(s[p + 'StyleMod/bias'])
    sd['synthesis.torgb_weight'] = _conv(s['G/G_synthesis/ToRGB_lod0/weight'])
    sd['synthesis.torgb_bias'] = _t(s['G/G_synthesis/ToRGB_lod0/bias'])
    sd['w_avg_id'] = torch.from_numpy(np.loadtxt(AVG_W_ID).reshape(NUM_LAYERS, 512).astype(np.float32))
    G.load_state_dict(sd, strict=True)

    sd = {'fromrgb_w': _conv(s['D/FromRGB_lod0/weight']), 'fromrgb_b': _t(s['D/FromRGB_lod0/bias'])}
    for i, r in enumerate(range(8, 2, -1)):
        p = f'D/{2 ** r}x{2 ** r}/'
        sd[f'blocks.{i}.w0'] = _conv(s[p + 'Conv0/weight']); sd[f'blocks.{i}.b0'] = _t(s[p + 'Conv0/bias'])
        sd[f'blocks.{i}.w1'] = _conv(s[p + 'Conv1_down/weight']); sd[f'blocks.{i}.b1'] = _t(s[p + 'Conv1_down/bias'])
    sd['conv_w'] = _conv(s['D/4x4/Conv/weight']); sd['conv_b'] = _t(s['D/4x4/Conv/bias'])
    sd['dense0.weight'] = _dense(s['D/4x4/Dense0/weight']); sd['dense0.bias'] = _t(s['D/4x4/Dense0/bias'])
    sd['dense1.weight'] = _dense(s['D/4x4/Dense1/weight']); sd['dense1.bias'] = _t(s['D/4x4/Dense1/bias'])
    D.load_state_dict(sd, strict=True)
    return G, D


def load(dev='cpu', path=PT):
    if not os.path.isfile(path):
        G, D = convert()
        torch.save({'G': G.state_dict(), 'D': D.state_dict()}, path)
    ck = torch.load(path, map_location='cpu')
    G, D = DiscoG(), DiscoD()
    G.load_state_dict(ck['G']); D.load_state_dict(ck['D'])
    return G.to(dev).eval().requires_grad_(False), D.to(dev).eval().requires_grad_(False)


# ---------------------------------------------------------------------------------------------- check
@torch.no_grad()
def cmd_check(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    if a.reconvert and os.path.isfile(PT):
        os.remove(PT)
    G, D = load(dev)
    s = np.load(SRC_NPZ)
    lat, noise, rot = (torch.from_numpy(s['REF/' + k]).to(dev) for k in ('lat', 'noise', 'rot'))
    psi = float(s['REF/psi'])
    ok = True
    for tag, r, m in (('vae', None, (0., 0., 0.)), ('yaw', rot, (0., 1., 0.))):
        img, coeff, ws = G(lat, noise, r, m, psi=psi, return_ws=True)
        u8 = to_uint8_range(img).cpu().numpy()
        d_c = np.abs(coeff.cpu().numpy() - s[f'REF/{tag}_coeff']).max()
        d_w = np.abs(ws.cpu().numpy() - s[f'REF/{tag}_w']).max()
        diff = np.abs(u8 - s[f'REF/{tag}_img'])
        print(f'{tag}: coeff max|d| {d_c:.2e}  w max|d| {d_w:.2e}  image (0..255) max|d| {diff.max():.3f} '
              f'mean|d| {diff.mean():.4f}')
        ok &= diff.max() < a.tol
    sc = D(torch.from_numpy(s['REF/vae_img']).to(dev) / 127.5 - 1).cpu().numpy()
    d_d = np.abs(sc - s['REF/vae_dscore']).max()
    print(f'D score max|d| {d_d:.2e}  (TF scores {s["REF/vae_dscore"].ravel().round(3)})')
    ok &= d_d < 1e-2 * max(1.0, np.abs(s['REF/vae_dscore']).max())
    print('PASS' if ok else 'FAIL')


@torch.no_grad()
def cmd_generate(a):
    '''same sampling and numpy RNG stream as disco_faces.py generate (so --seed 0 gives the latents and yaws of
    data/disco_64k), optionally with a fine-tuned generator from disco_finetune.py; writes images256.npy,
    rot.npy, gen.json for disco_faces.py crop'''
    import json, time
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device('cuda')
    G, _ = load(dev)
    if a.ckpt:
        G.load_state_dict(torch.load(a.ckpt, map_location='cpu')['G'])
    rng = np.random.RandomState(a.seed)
    os.makedirs(a.out, exist_ok=True)
    IMG = np.lib.format.open_memmap(os.path.join(a.out, 'images256.npy'), mode='w+', dtype=np.uint8, shape=(a.n, 3, 256, 256))
    ROT = np.zeros((a.n, 3), np.float32)
    t0 = time.time()
    for s in range(0, a.n, a.rng_bs):                                   # RNG drawn in chunks of the TF batch size
        b = min(a.rng_bs, a.n - s)
        lat = rng.randn(b, N_LAT).astype(np.float32)
        noise = rng.randn(b, N_NOISE).astype(np.float32)
        rot = np.zeros((b, 3), np.float32)
        rot[:, 1] = np.radians(rng.uniform(-a.max_yaw, a.max_yaw, b))
        for k in range(0, b, a.bs):
            t = lambda v: torch.from_numpy(v[k:k + a.bs]).to(dev)
            img, coeff = G(t(lat), t(noise), t(rot), (0., 1., 0.), psi=a.psi)
            IMG[s + k:s + k + len(img)] = to_uint8_range(img).round().byte().cpu().numpy()
            ROT[s + k:s + k + len(img)] = coeff[:, C_ID + C_EXP:C_ID + C_EXP + C_ROT].cpu().numpy()
        if (s // a.rng_bs) % 100 == 0:
            print(f'   {s + b}/{a.n}  {(s + b) / (time.time() - t0):.1f} img/s', flush=True)
    IMG.flush()
    np.save(os.path.join(a.out, 'rot.npy'), ROT)
    json.dump({'source': 'discofacegan-torch', 'ckpt': os.path.abspath(a.ckpt) if a.ckpt else None, 'n': a.n,
               'psi': a.psi, 'seed': a.seed, 'max_yaw_deg': a.max_yaw, 'created': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(os.path.join(a.out, 'gen.json'), 'w'), indent=1)
    print(f'{a.n} DiscoFaceGAN faces -> {a.out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('check'); s.add_argument('--device', default='cuda'); s.add_argument('--tol', type=float, default=1.0)
    s.add_argument('--reconvert', action='store_true')
    s = sub.add_parser('generate'); s.add_argument('--out', required=True); s.add_argument('--ckpt', default=None)
    s.add_argument('--n', type=int, default=64000); s.add_argument('--seed', type=int, default=0)
    s.add_argument('--psi', type=float, default=1.0); s.add_argument('--max_yaw', type=float, default=70.0)
    s.add_argument('--bs', type=int, default=64)
    s.add_argument('--rng_bs', type=int, default=64, help='RNG chunk; 64 = disco_faces.py generate --bs 64 (disco_64k)')
    a = p.parse_args()
    {'check': cmd_check, 'generate': cmd_generate}[a.cmd](a)


if __name__ == '__main__':
    main()
