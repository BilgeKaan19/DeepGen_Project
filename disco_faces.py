'''
DiscoFaceGAN (Deng et al., CVPR 2020: disentangled StyleGAN with 3DMM-controlled identity / expression /
lighting / pose) as a face source with explicit pose. Runs in .venv-tf (nvidia-tensorflow 1.15, Ampere-capable):
    uv venv --python 3.8 .venv-tf
    uv pip install --python .venv-tf/bin/python --index-strategy unsafe-best-match \\
        --extra-index-url https://pypi.nvidia.com "nvidia-tensorflow==1.15.5+nv22.12" "numpy==1.21.6" gdown pillow scipy
    git clone https://github.com/YuDeng/DisentangledFaceGAN discofacegan     # + pretrained/ (see README there)

    .venv-tf/bin/python disco_faces.py stats                 # pose range the pose VAE samples (FFHQ-like)
    .venv-tf/bin/python disco_faces.py sweep                 # identities x yaw -> results/disco/sweep.npz
    .venv-label/bin/python eg3d_faces.py landmarks --inp results/disco/sweep.npz
    python disco_faces.py check                              # (training env) alignment + teacher identity by yaw

Pose is set directly in the 3DMM rotation coefficients (radians, [pitch, yaw, roll] as in Deep3DFaceRecon),
bypassing the pose VAE, so yaw can go beyond what the VAE samples.

Training data (yaw ~ U(-70, 70) deg, pitch/roll/identity/expression/lighting from the VAEs). As for EG3D,
2D detectors fail on profiles, so five canonical 3D landmarks are fitted once (linear least squares,
weak perspective) to MediaPipe points on a calibration set with |yaw| <= 45 and then projected with each
image's own rotation:
    .venv-tf/bin/python disco_faces.py generate --n 3000 --out results/disco/calib --seed 100
    .venv-label/bin/python disco_faces.py landmarks --dir results/disco/calib
    python disco_faces.py fit                                # -> results/disco/lmk3d.npz
    .venv-tf/bin/python disco_faces.py generate --n 64000 --out data/disco_64k
    python disco_faces.py crop --dir data/disco_64k --teacher_fp16   # ArcFace crops + teacher -> cached dataset

PyTorch port (for generator fine-tuning): export the weights + reference outputs, then check disco_torch.py:
    .venv-tf/bin/python disco_faces.py export                # -> discofacegan/pretrained/discofacegan_torch_src.npz
    python disco_torch.py check
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DISCO_DIR = os.path.join(SCRIPT_DIR, 'discofacegan')
PKL = os.path.join(DISCO_DIR, 'pretrained', 'discofacegan_ffhq256.pkl')

import argparse
import numpy as np

N_ID, N_EXP, N_GAMMA, N_ROT, N_NOISE = 128, 32, 16, 3, 32
C_ID, C_EXP, C_ROT, C_GAMMA = 160, 64, 3, 27            # lambda layout: id | exp | rot | gamma (| noise)


class Disco:
    '''batched z -> lambda -> w (attribute-preserving truncation as in generate_images.py) -> 256 image'''
    def __init__(self, psi=0.7):
        cwd = os.getcwd()
        os.chdir(DISCO_DIR)
        sys.path.insert(0, DISCO_DIR)
        import tensorflow as tf
        import dnnlib.tflib as tflib
        from training import misc
        import generate_images as gi
        tflib.init_tf()
        self.tf, self.tflib = tf, tflib
        _, _, Gs = misc.load_pkl(PKL)
        avg = np.loadtxt(PKL.replace('.pkl', '-average_w_id.txt')).reshape(1, 14, 512).astype(np.float32)
        self.lat = tf.placeholder(tf.float32, [None, N_ID + N_EXP + N_GAMMA + N_ROT])
        self.noise = tf.placeholder(tf.float32, [None, N_NOISE])
        self.rot = tf.placeholder(tf.float32, [None, C_ROT])              # override for components with mask 1
        self.rot_mask = tf.placeholder(tf.float32, [C_ROT])
        coeff = gi.z_to_lambda_mapping(self.lat)                          # id | exp | rot | gamma
        rot = self.rot_mask * self.rot + (1 - self.rot_mask) * coeff[:, C_ID + C_EXP:C_ID + C_EXP + C_ROT]
        coeff = tf.concat([coeff[:, :C_ID + C_EXP], rot, coeff[:, C_ID + C_EXP + C_ROT:]], 1)
        self.coeff = coeff
        full = tf.concat([coeff, self.noise], 1)
        full_id = tf.concat([coeff[:, :C_ID], tf.zeros_like(full[:, C_ID:])], 1)
        w = Gs.components.mapping.get_output_for(full, None, is_training=False, is_validation=True)
        w_id = Gs.components.mapping.get_output_for(full_id, None, is_training=False, is_validation=True)
        w_tr = w + (tf.constant(avg) - w_id) * (1 - psi)
        w_fin = tf.concat([w_tr[:, :8], w[:, 8:]], 1)
        self.Gs, self.w = Gs, w_fin
        img = Gs.components.synthesis.get_output_for(w_fin, randomize_noise=False)
        self.img = tf.clip_by_value((img + 1) * 127.5, 0, 255)            # (B,3,256,256)
        gi.restore_weights_and_initialize()
        os.chdir(cwd)

    def run(self, lat, noise, rot=None, mask=(1., 1., 1.)):
        feed = {self.lat: lat, self.noise: noise, self.rot_mask: np.array(mask if rot is not None else (0., 0., 0.), np.float32),
                self.rot: np.zeros((len(lat), C_ROT), np.float32) if rot is None else rot}
        return self.tflib.run([self.img, self.coeff], feed)


def cmd_stats(a):
    D = Disco()
    rng = np.random.RandomState(0)
    rots = []
    for _ in range(a.n // 500):
        lat = rng.randn(500, N_ID + N_EXP + N_GAMMA + N_ROT).astype(np.float32)
        rots.append(D.tflib.run(D.coeff, {D.lat: lat, D.noise: np.zeros((500, N_NOISE), np.float32),
                                          D.rot_mask: np.zeros(3, np.float32), D.rot: np.zeros((500, 3), np.float32)})[:, C_ID + C_EXP:C_ID + C_EXP + 3])
    R = np.degrees(np.concatenate(rots))
    for k, name in enumerate(['pitch', 'yaw', 'roll']):
        print(f'{name}: mean {R[:, k].mean():6.1f}  std {R[:, k].std():5.1f}  pct 1/50/99 '
              f'{np.percentile(R[:, k], [1, 50, 99]).round(1)}  |x|>30: {np.mean(np.abs(R[:, k]) > 30) * 100:.1f}%  '
              f'|x|>45: {np.mean(np.abs(R[:, k]) > 45) * 100:.1f}%')


def cmd_sweep(a):
    D = Disco()
    rng = np.random.RandomState(a.seed)
    yaws = np.arange(-90, 91, 15)
    imgs, yl, il = [], [], []
    for i in range(a.ids):
        lat = rng.randn(1, N_ID + N_EXP + N_GAMMA + N_ROT).astype(np.float32)
        noise = rng.randn(1, N_NOISE).astype(np.float32)
        rot = np.zeros((len(yaws), 3), np.float32)
        rot[:, a.yaw_index] = np.radians(yaws)
        img, _ = D.run(np.repeat(lat, len(yaws), 0), np.repeat(noise, len(yaws), 0), rot)
        imgs.append(img); yl += list(yaws); il += [i] * len(yaws)
    x = np.concatenate(imgs).round().astype(np.uint8)
    x = x.repeat(2, axis=2).repeat(2, axis=3)                              # 256 -> 512 (nearest; landmark tools expect 512)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez(a.out, images=x, yaw=np.array(yl), ident=np.array(il))
    print(f'{len(x)} images ({a.ids} ids x {len(yaws)} yaws) -> {a.out}')


def cmd_check(a):
    '''training env: align with per-image MediaPipe points (fallback: the identity's frontal points),
    teacher cosine to the frontal view by |yaw|, and a grid'''
    import torch
    import torch.nn.functional as F
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, SCRIPT_DIR)
    from eg3d_faces import align, teacher
    d = np.load(a.inp)
    lmk = np.load(os.path.splitext(a.inp)[0] + '_lmk.npy')
    yaw, ident = d['yaw'], d['ident']
    found = np.isfinite(lmk[:, 0, 0])
    for i in np.unique(ident):                                            # fallback crop: same identity, frontal
        f = (ident == i) & (yaw == 0)
        lmk[(ident == i) & ~found] = lmk[f][0]
    dev = torch.device('cuda')
    x = torch.from_numpy(d['images']).float().div(255).to(dev)
    crops = align(x, torch.as_tensor(lmk, device=dev))
    T = teacher(dev)
    with torch.no_grad():
        e = F.normalize(T.transform((crops * 255).round()), dim=1).cpu().numpy()
    cos = np.array([e[k] @ e[(ident == ident[k]) & (yaw == 0)][0] for k in range(len(e))])
    other = np.mean([e[k] @ e[j] for k in range(len(e)) for j in range(len(e))
                     if yaw[k] == 0 and yaw[j] == 0 and ident[k] != ident[j]])
    print(f'different identities (frontal): teacher cos {other:.3f}')
    for y in sorted(set(np.abs(yaw))):
        m = np.abs(yaw) == y
        print(f'|yaw| {y:3d}: teacher cos to frontal {cos[m].mean():.3f}   landmarks found {found[m].mean() * 100:5.1f}%')
    ids, yaws = np.unique(ident), np.unique(yaw)
    fig, ax = plt.subplots(len(ids), len(yaws), figsize=(1.1 * len(yaws), 1.15 * len(ids)))
    for r, i in enumerate(ids):
        for c, y in enumerate(yaws):
            k = np.where((ident == i) & (yaw == y))[0][0]
            ax[r, c].imshow(crops[k].permute(1, 2, 0).cpu().numpy()); ax[r, c].axis('off')
            if r == 0:
                ax[r, c].set_title(f'{y:+d}°', fontsize=7)
    fig.tight_layout(pad=0.1)
    out = os.path.splitext(a.inp)[0] + '_grid.png'
    fig.savefig(out, dpi=100)
    print('grid ->', out)


def cmd_generate(a):
    import json, time
    D = Disco(psi=a.psi)
    rng = np.random.RandomState(a.seed)
    os.makedirs(a.out, exist_ok=True)
    IMG = np.lib.format.open_memmap(os.path.join(a.out, 'images256.npy'), mode='w+', dtype=np.uint8, shape=(a.n, 3, 256, 256))
    ROT = np.zeros((a.n, 3), np.float32)
    t0 = time.time()
    for s in range(0, a.n, a.bs):
        b = min(a.bs, a.n - s)
        lat = rng.randn(b, N_ID + N_EXP + N_GAMMA + N_ROT).astype(np.float32)
        noise = rng.randn(b, N_NOISE).astype(np.float32)
        rot = np.zeros((b, 3), np.float32)
        rot[:, 1] = np.radians(rng.uniform(-a.max_yaw, a.max_yaw, b))
        img, coeff = D.run(lat, noise, rot, mask=(0., 1., 0.))           # yaw set, pitch/roll from the pose VAE
        IMG[s:s + b] = img.round().astype(np.uint8)
        ROT[s:s + b] = coeff[:, C_ID + C_EXP:C_ID + C_EXP + C_ROT]
        if (s // a.bs) % 100 == 0:
            print(f'   {s + b}/{a.n}  {(s + b) / (time.time() - t0):.1f} img/s', flush=True)
    IMG.flush()
    np.save(os.path.join(a.out, 'rot.npy'), ROT)
    json.dump({'source': 'discofacegan', 'n': a.n, 'psi': a.psi, 'seed': a.seed, 'max_yaw_deg': a.max_yaw,
               'pkl': PKL, 'created': time.strftime('%Y-%m-%d %H:%M:%S')}, open(os.path.join(a.out, 'gen.json'), 'w'), indent=1)
    print(f'{a.n} DiscoFaceGAN faces -> {a.out}')


def cmd_landmarks(a):
    '''(.venv-label) MediaPipe 5 points (iris centres, nose tip, mouth corners) in 256 px; NaN = miss'''
    import mediapipe as mp
    imgs = np.load(os.path.join(a.dir, 'images256.npy'), mmap_mode='r')
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
    out = np.full((len(imgs), 5, 2), np.nan, np.float32)
    for i in range(len(imgs)):
        r = mesh.process(np.ascontiguousarray(imgs[i].transpose(1, 2, 0)))
        if not r.multi_face_landmarks:
            continue
        L = r.multi_face_landmarks[0].landmark
        out[i] = [[L[k].x * 256 - 0.5, L[k].y * 256 - 0.5] for k in (468, 473, 1, 61, 291)]
        if out[i, 0, 0] > out[i, 1, 0]:
            out[i, [0, 1]] = out[i, [1, 0]]
        if out[i, 3, 0] > out[i, 4, 0]:
            out[i, [3, 4]] = out[i, [4, 3]]
    np.save(os.path.join(a.dir, 'lmk256.npy'), out)
    print(f'{np.isfinite(out[:, 0, 0]).mean() * 100:.1f}% detected -> {a.dir}/lmk256.npy')


def rotmat(rot, order, signs):
    '''rot (N,3) [pitch, yaw, roll] radians -> (N,3,3)'''
    p, y, r = (rot * np.array(signs)).T
    c, s_ = np.cos, np.sin
    o, z = np.ones_like(p), np.zeros_like(p)
    Rx = np.stack([o, z, z, z, c(p), -s_(p), z, s_(p), c(p)], 1).reshape(-1, 3, 3)
    Ry = np.stack([c(y), z, s_(y), z, o, z, -s_(y), z, c(y)], 1).reshape(-1, 3, 3)
    Rz = np.stack([c(r), -s_(r), z, s_(r), c(r), z, z, z, o], 1).reshape(-1, 3, 3)
    M = {'x': Rx, 'y': Ry, 'z': Rz}
    return M[order[0]] @ M[order[1]] @ M[order[2]]


def project_lmk(rot, fit):
    '''rot (N,3) -> (N,5,2) pixel coords in 256 (weak perspective: u = (RX)_x + tu, v = -(RX)_y + tv)'''
    R = rotmat(rot, str(fit['order']), fit['signs'])
    P = np.einsum('nij,kj->nki', R, fit['X'])
    return np.stack([P[..., 0] + fit['t'][0], -P[..., 1] + fit['t'][1]], -1)


def cmd_fit(a):
    import itertools
    rot = np.load(os.path.join(a.dir, 'rot.npy')).astype(np.float64)
    lmk = np.load(os.path.join(a.dir, 'lmk256.npy')).astype(np.float64)
    yaw = np.degrees(np.abs(rot[:, 1]))
    use = np.isfinite(lmk[:, 0, 0]) & (yaw <= a.fit_max_yaw)
    best = None
    for order in itertools.permutations('xyz'):
        for signs in itertools.product([1, -1], repeat=3):
            R = rotmat(rot[use], order, signs)                            # (N,3,3)
            # unknowns: X (5x3) and t (2); u_nk = R[n,0,:] X_k + tu ; v_nk = -R[n,1,:] X_k + tv
            N = use.sum()
            A = np.zeros((N, 5, 2, 17))
            for k in range(5):
                A[:, k, 0, 3 * k:3 * k + 3] = R[:, 0, :]
                A[:, k, 1, 3 * k:3 * k + 3] = -R[:, 1, :]
            A[:, :, 0, 15] = 1
            A[:, :, 1, 16] = 1
            sol, *_ = np.linalg.lstsq(A.reshape(-1, 17), lmk[use].reshape(-1), rcond=None)
            fit = {'X': sol[:15].reshape(5, 3), 't': sol[15:], 'order': ''.join(order), 'signs': np.array(signs, float)}
            err = np.linalg.norm(project_lmk(rot[use], fit) - lmk[use], axis=-1).mean()
            if best is None or err < best[0]:
                best = (err, fit)
    err, fit = best
    print(f'best rotation convention: order {fit["order"]}, signs {fit["signs"]}; mean landmark error {err:.2f} px (256 px image)')
    print('3D points (px units, x right, y up, z to camera):\n', fit['X'].round(1))
    found = np.isfinite(lmk[:, 0, 0])
    e = np.linalg.norm(project_lmk(rot, fit) - lmk, axis=-1).mean(1)
    for lo in range(0, 75, 15):
        m = found & (yaw >= lo) & (yaw < lo + 15)
        print(f'  |yaw| {lo:2d}-{lo + 15:2d}: detected {np.mean(np.isfinite(lmk[(yaw >= lo) & (yaw < lo + 15), 0, 0])) * 100:5.1f}%, '
              f'error vs MediaPipe {np.median(e[m]) if m.any() else float("nan"):.2f} px (median)')
    np.savez(a.out, **fit)
    print('->', a.out)


def cmd_crop(a):
    '''(training env) project the fitted 3D landmarks with each image's rotation, align to ArcFace 112, teacher
    embeddings -> cached dataset (images.npy, teacher_emb.npy, w.npy zeros, pose.npy, meta.json)'''
    import json, time
    import torch
    sys.path.insert(0, SCRIPT_DIR)
    from eg3d_faces import align, teacher
    fit = dict(np.load(a.lmk3d))
    rot = np.load(os.path.join(a.dir, 'rot.npy'))
    src = np.load(os.path.join(a.dir, 'images256.npy'), mmap_mode='r')
    n = len(src)
    lmk = project_lmk(rot.astype(np.float64), fit).astype(np.float32) * 2 + 0.5   # 256 px -> 512 px centres
    dev = torch.device('cuda')
    T = teacher(dev)
    mm = np.lib.format.open_memmap
    IMG = mm(os.path.join(a.dir, 'images.npy'), mode='w+', dtype=np.uint8, shape=(n, 3, 112, 112))
    EMB = mm(os.path.join(a.dir, 'teacher_emb.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
    W = mm(os.path.join(a.dir, 'w.npy'), mode='w+', dtype=np.float32, shape=(n, 512)); W.flush(); del W
    t0 = time.time()
    for s in range(0, n, 256):
        x = torch.from_numpy(np.ascontiguousarray(src[s:s + 256])).to(dev).float() / 255.
        x = torch.nn.functional.interpolate(x, size=512, mode='bilinear', align_corners=False)
        u8 = (align(x, torch.as_tensor(lmk[s:s + 256], device=dev)).clamp(0, 1) * 255).round().byte()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=a.teacher_fp16):
            EMB[s:s + len(x)] = T.transform(u8.float()).float().cpu().numpy()
        IMG[s:s + len(x)] = u8.cpu().numpy()
    IMG.flush(); EMB.flush()
    np.save(os.path.join(a.dir, 'pose.npy'), np.stack([rot[:, 1], rot[:, 0]], 1).astype(np.float32))   # yaw, pitch
    json.dump({'format_version': 1, 'n': n, 'done': n, 'complete': True, 'source': 'discofacegan',
               'teacher_fp16': a.teacher_fp16, 'image_size': 112, 'w_dim': 512, 'lmk3d': os.path.abspath(a.lmk3d),
               'seconds': round(time.time() - t0, 1), 'created': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(os.path.join(a.dir, 'meta.json'), 'w'), indent=1)
    print(f'{n} aligned DiscoFaceGAN crops + teacher embeddings -> {a.dir}')


def cmd_export(a):
    '''G (Gs), D and the four coefficient VAEs -> one npz for disco_torch.py, plus reference outputs
    (coefficients, w, images, D scores) on fixed inputs for the equivalence check'''
    Dz = Disco(psi=a.psi)
    from training import misc
    tf = Dz.tf
    _, Dnet, _ = misc.load_pkl(PKL)
    out = {}
    for prefix, net in (('G/', Dz.Gs), ('D/', Dnet)):
        for k, v in zip(net.vars.keys(), Dz.tflib.run(list(net.vars.values()))):
            out[prefix + k] = v
    vae = [v for v in tf.global_variables() if 'stage1' in v.name]
    for v, val in zip(vae, Dz.tflib.run(vae)):
        out['VAE/' + v.name.split(':')[0]] = val
    rng = np.random.RandomState(a.seed)
    lat = rng.randn(a.n, N_ID + N_EXP + N_GAMMA + N_ROT).astype(np.float32)
    noise = rng.randn(a.n, N_NOISE).astype(np.float32)
    rot = np.zeros((a.n, 3), np.float32); rot[:, 1] = np.radians(rng.uniform(-80, 80, a.n))
    ref = {}
    for tag, r, m in (('vae', None, (0., 0., 0.)), ('yaw', rot, (0., 1., 0.))):
        feed = {Dz.lat: lat, Dz.noise: noise, Dz.rot_mask: np.array(m, np.float32),
                Dz.rot: np.zeros_like(rot) if r is None else r}
        img, coeff, w = Dz.tflib.run([Dz.img, Dz.coeff, Dz.w], feed)
        ref.update({f'{tag}_img': img, f'{tag}_coeff': coeff, f'{tag}_w': w})
    x_in = tf.placeholder(tf.float32, [None, 3, 256, 256])
    score = Dnet.get_output_for(x_in, None)
    ref['vae_dscore'] = Dz.tflib.run(score, {x_in: ref['vae_img'] / 127.5 - 1})
    np.savez(a.out, **out, **{'REF/' + k: v for k, v in ref.items()}, **{'REF/lat': lat, 'REF/noise': noise, 'REF/rot': rot,
             'REF/psi': np.float32(a.psi)})
    print(f'{len(out)} arrays ({sum(v.size for v in out.values()) / 1e6:.1f}M values) + references -> {a.out}')
    for k in sorted(out):
        print(' ', k, out[k].shape)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stats'); s.add_argument('--n', type=int, default=20000)
    s = sub.add_parser('sweep'); s.add_argument('--ids', type=int, default=8); s.add_argument('--seed', type=int, default=3)
    s.add_argument('--yaw_index', type=int, default=1, help='which rotation coefficient is yaw')
    s.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'disco', 'sweep.npz'))
    s = sub.add_parser('generate'); s.add_argument('--n', type=int, default=64000); s.add_argument('--out', required=True)
    s.add_argument('--seed', type=int, default=0); s.add_argument('--psi', type=float, default=1.0)
    s.add_argument('--max_yaw', type=float, default=70.0); s.add_argument('--bs', type=int, default=32)
    s = sub.add_parser('landmarks'); s.add_argument('--dir', required=True)
    s = sub.add_parser('fit'); s.add_argument('--dir', default=os.path.join(SCRIPT_DIR, 'results', 'disco', 'calib'))
    s.add_argument('--fit_max_yaw', type=float, default=45.0)
    s.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'disco', 'lmk3d.npz'))
    s = sub.add_parser('crop'); s.add_argument('--dir', required=True); s.add_argument('--teacher_fp16', action='store_true')
    s.add_argument('--lmk3d', default=os.path.join(SCRIPT_DIR, 'results', 'disco', 'lmk3d.npz'))
    s = sub.add_parser('check'); s.add_argument('--inp', default=os.path.join(SCRIPT_DIR, 'results', 'disco', 'sweep.npz'))
    s = sub.add_parser('export'); s.add_argument('--n', type=int, default=8); s.add_argument('--seed', type=int, default=11)
    s.add_argument('--psi', type=float, default=0.7)
    s.add_argument('--out', default=os.path.join(DISCO_DIR, 'pretrained', 'discofacegan_torch_src.npz'))
    a = p.parse_args()
    {'export': cmd_export, 'stats': cmd_stats, 'sweep': cmd_sweep, 'check': cmd_check, 'generate': cmd_generate, 'landmarks': cmd_landmarks,
     'fit': cmd_fit, 'crop': cmd_crop}[a.cmd](a)


if __name__ == '__main__':
    main()
