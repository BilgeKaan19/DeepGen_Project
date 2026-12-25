'''
EG3D (3D-aware GAN, FFHQ "rebalanced" 512) as a second face source with explicit head pose.

StyleGAN2-FFHQ has almost no strong profiles (|yaw| > 0.6: 0.5% vs 18-22% on CP-LFW / CFP-FP); the real-data
ceiling test showed about half the pose gap to the teacher comes from that. EG3D renders the same identity
from any camera, so yaw can be sampled where the benchmarks need it.

Alignment to the ArcFace 112x112 template uses the camera instead of a 2D landmark detector (detectors
fail on profiles): five canonical 3D landmarks (eye centres, nose tip, mouth corners) are lifted once from
frontal renders (MediaPipe landmarks + EG3D depth, averaged over identities) and then projected with the
render camera of every sample.

Steps (frontal + lift once; landmarks run in the labelling env .venv-label):
    python eg3d_faces.py frontal --n 300 --out results/eg3d/frontal.npz
    .venv-label/bin/python eg3d_faces.py landmarks --inp results/eg3d/frontal.npz
    python eg3d_faces.py lift --inp results/eg3d/frontal.npz        # -> results/eg3d/lmk3d.npy
    python eg3d_faces.py preview                                   # yaw sweep grid + teacher identity check
    python eg3d_faces.py generate --n 64000 --out data/eg3d_64k --teacher_fp16
Attribute directions in EG3D's W (pose needs none: the camera sets it exactly):
    python eg3d_faces.py wsample --n 20000 --out data/eg3d_attr        # frontal crops + their w
    .venv-label/bin/python label_attributes.py --dataset data/eg3d_attr --n 0 --workers 16
    python find_attr_directions.py --dataset data/eg3d_attr --attrs age --no_grid --out results/eg3d/attr_dirs.npz
    python eg3d_faces.py agegrid                                         # age sweep at 0/35/60 deg + identity check
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

EG3D_DIR = os.path.join(SCRIPT_DIR, 'eg3d', 'eg3d')
EG3D_PKL = os.path.join(SCRIPT_DIR, 'checkpoints', 'ffhqrebalanced512-128.pkl')
ARCFACE_5 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
TEACHER = os.path.expanduser('~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth')
FOV_DEG = 18.837


# ---------------------------------------------------------------- EG3D wrapper
class EG3D:
    def __init__(self, device, pkl=EG3D_PKL):
        sys.path.insert(0, EG3D_DIR)
        import dnnlib, legacy                                     # noqa: F401  (eg3d's own copies)
        from training.triplane import TriPlaneGenerator
        from torch_utils import misc
        from camera_utils import LookAtPoseSampler, FOV_to_intrinsics
        with dnnlib.util.open_url(pkl) as f:
            G = legacy.load_network_pkl(f)['G_ema'].to(device)
        G2 = TriPlaneGenerator(*G.init_args, **G.init_kwargs).eval().requires_grad_(False).to(device)
        misc.copy_params_and_buffers(G, G2, require_all=True)
        G2.neural_rendering_resolution = G.neural_rendering_resolution
        G2.rendering_kwargs = G.rendering_kwargs
        self.G, self.dev = G2, device
        self.LookAt = LookAtPoseSampler
        self.K = FOV_to_intrinsics(FOV_DEG, device=device).reshape(1, 9)
        self.pivot = torch.tensor(G.rendering_kwargs.get('avg_camera_pivot', [0, 0, 0.2]), device=device)
        self.radius = G.rendering_kwargs.get('avg_camera_radius', 2.7)

    def cams(self, yaw, pitch):
        '''yaw, pitch: tensors (B,) in radians -> (B, 25) camera params'''
        c2w = torch.stack([self.LookAt.sample(math.pi / 2 + float(y), math.pi / 2 + float(p), self.pivot,
                                              radius=self.radius, device=self.dev)[0]
                           for y, p in zip(yaw, pitch)])
        return torch.cat([c2w.reshape(-1, 16), self.K.repeat(len(c2w), 1)], 1)

    @torch.no_grad()
    def mapping(self, z, psi=1.0):
        cond = self.cams(torch.zeros(len(z)), torch.zeros(len(z)))          # frontal conditioning (as gen_samples.py)
        return self.G.mapping(z, cond, truncation_psi=psi, truncation_cutoff=14)

    @torch.no_grad()
    def render(self, ws, cam):
        out = self.G.synthesis(ws, cam, noise_mode='const')
        img = (out['image'].clamp(-1, 1) + 1) / 2                           # (B,3,512,512) in [0,1]
        return img, out['image_depth']                                       # depth (B,1,128,128), along unit rays


def project(cam, X):
    '''cam (B,25), X (5,3) world points -> (B,5,2) pixel coords in a 512 image (cv2 convention, centres at ints)'''
    c2w = cam[:, :16].reshape(-1, 4, 4)
    K = cam[:, 16:].reshape(-1, 3, 3)
    Xh = torch.cat([X, torch.ones(len(X), 1, device=X.device)], 1)           # (5,4)
    pc = torch.einsum('bij,nj->bni', torch.inverse(c2w), Xh)[..., :3]       # camera coords (OpenCV: +z forward)
    uv = torch.einsum('bij,bnj->bni', K, pc)
    uv = uv[..., :2] / uv[..., 2:3]                                          # normalised [0,1] image coords
    return uv * 512 - 0.5


def unproject(G, cam, uv_px, depth):
    '''pixel coords (B,5,2) in 512 image + depth map (B,1,128,128) -> world points (B,5,3)'''
    c2w = cam[:, :16].reshape(-1, 4, 4)
    K = cam[:, 16:].reshape(-1, 3, 3)
    uvn = (uv_px + 0.5) / 512                                                # normalised
    x = (uvn[..., 0] - K[:, None, 0, 2]) / K[:, None, 0, 0]
    y = (uvn[..., 1] - K[:, None, 1, 2]) / K[:, None, 1, 1]
    d_cam = torch.stack([x, y, torch.ones_like(x)], -1)
    d_cam = d_cam / d_cam.norm(dim=-1, keepdim=True)
    d_w = torch.einsum('bij,bnj->bni', c2w[:, :3, :3], d_cam)
    grid = (uvn * 2 - 1).unsqueeze(1)                                        # (B,1,5,2) for grid_sample
    t = F.grid_sample(depth, grid, mode='bilinear', align_corners=False)[:, 0, 0]   # (B,5)
    return c2w[:, None, :3, 3] + t[..., None] * d_w


def similarity(src, dst):
    '''Umeyama: batched similarity transform mapping src (B,N,2) -> dst (N,2); returns (B,2,3)'''
    dst = dst.expand_as(src)
    ms, md = src.mean(1, keepdim=True), dst.mean(1, keepdim=True)
    s0, d0 = src - ms, dst - md
    cov = d0.transpose(1, 2) @ s0 / src.shape[1]
    U, S, Vh = torch.linalg.svd(cov)
    D = torch.ones(src.shape[0], 2, device=src.device)
    D[:, 1] = torch.sign(torch.det(U @ Vh))
    R = U @ torch.diag_embed(D) @ Vh
    var = (s0 ** 2).sum((1, 2)) / src.shape[1]
    scale = (S * D).sum(1) / var
    t = md[:, 0] - scale[:, None] * (R @ ms[:, 0, :, None])[..., 0]
    return torch.cat([scale[:, None, None] * R, t[..., None]], 2)


def align(img, lmk_px, size=112):
    '''img (B,3,512,512) in [0,1], landmarks in 512 px -> ArcFace crops (B,3,112,112)'''
    tmpl = torch.as_tensor(ARCFACE_5, device=img.device)
    M = similarity(tmpl.expand(len(img), -1, -1), lmk_px)                    # template px -> source px
    small = F.interpolate(img, size=224, mode='bilinear', align_corners=False, antialias=True)
    M = M * (224 / 512)
    M[:, :, 2] += 0.5 * (224 / 512) - 0.5                                     # px-centre convention after resize
    ii, jj = torch.meshgrid(torch.arange(size, device=img.device, dtype=torch.float32),
                            torch.arange(size, device=img.device, dtype=torch.float32), indexing='ij')
    P = torch.stack([jj, ii, torch.ones_like(ii)], -1).reshape(-1, 3)        # (size*size, 3) as (x, y, 1)
    src = torch.einsum('bij,nj->bni', M, P)                                  # (B, n, 2)
    grid = ((2 * src + 1) / 224 - 1).reshape(len(img), size, size, 2)
    return F.grid_sample(small, grid, mode='bilinear', padding_mode='border', align_corners=False)


# ---------------------------------------------------------------- steps
def cmd_frontal(a):
    dev = torch.device('cuda')
    E = EG3D(dev)
    g = torch.Generator().manual_seed(a.seed)
    imgs, depths, camsl = [], [], []
    for s in range(0, a.n, a.bs):
        z = torch.randn(min(a.bs, a.n - s), 512, generator=g).to(dev)
        ws = E.mapping(z, a.psi)
        cam = E.cams(torch.zeros(len(z)), torch.zeros(len(z)))
        img, depth = E.render(ws, cam)
        imgs.append((img * 255).round().byte().cpu()); depths.append(depth.cpu()); camsl.append(cam.cpu())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, images=torch.cat(imgs).numpy(), depth=torch.cat(depths).numpy(), cam=torch.cat(camsl).numpy())
    print('frontal renders ->', a.out)


def cmd_landmarks(a):
    '''(run in .venv-label) MediaPipe 5 points on the frontal renders -> <inp>_lmk.npy (pixel coords, NaN = miss)'''
    import mediapipe as mp
    d = np.load(a.inp)
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)
    out = np.full((len(d['images']), 5, 2), np.nan, np.float32)
    for i, im in enumerate(d['images']):
        r = mesh.process(np.ascontiguousarray(im.transpose(1, 2, 0)))
        if not r.multi_face_landmarks:
            continue
        L = r.multi_face_landmarks[0].landmark
        pts = [L[468], L[473], L[1], L[61], L[291]]                          # iris centres, nose tip, mouth corners
        out[i] = [[p.x * 512 - 0.5, p.y * 512 - 0.5] for p in pts]
        if out[i, 0, 0] > out[i, 1, 0]:                                       # image-left eye first, as in ArcFace
            out[i, [0, 1]] = out[i, [1, 0]]
            out[i, [3, 4]] = out[i, [4, 3]]
    np.save(os.path.splitext(a.inp)[0] + '_lmk.npy', out)
    print(f'{np.isfinite(out[:, 0, 0]).mean() * 100:.1f}% detected')


def cmd_lift(a):
    dev = torch.device('cuda')
    sys.path.insert(0, EG3D_DIR)
    d = np.load(a.inp)
    lmk = torch.as_tensor(np.load(os.path.splitext(a.inp)[0] + '_lmk.npy'), device=dev)
    ok = torch.isfinite(lmk).all(-1).all(-1)
    cam = torch.as_tensor(d['cam'], device=dev)[ok]
    X = unproject(None, cam, lmk[ok], torch.as_tensor(d['depth'], device=dev)[ok])   # (B,5,3)
    X3 = X.median(0).values
    spread = (X - X3).norm(dim=-1).mean(0)
    reproj = (project(cam, X3) - lmk[ok]).norm(dim=-1).mean(0)
    out = os.path.join(os.path.dirname(a.inp), 'lmk3d.npy')
    np.save(out, X3.cpu().numpy())
    print('3D landmarks (world):\n', X3.cpu().numpy().round(4))
    print('per-identity spread (world units):', spread.cpu().numpy().round(4),
          '| frontal reprojection error (px of 512):', reproj.cpu().numpy().round(2), '->', out)


def sample_pose(n, g, max_yaw_deg, pitch_std_deg):
    yaw = (torch.rand(n, generator=g) * 2 - 1) * math.radians(max_yaw_deg)   # uniform in [-max, max]
    pitch = torch.randn(n, generator=g) * math.radians(pitch_std_deg)
    return yaw, pitch


VIEW_BINS = [(0, 15), (20, 40), (40, 55), (55, 70)]          # |yaw| degrees of the views of one identity (--views 4)


def draw(b, g, max_yaw_deg, pitch_std_deg, views=1):
    '''z, yaw, pitch for one batch. views=1: the original sampling (independent identities, unchanged RNG order).
    views=V: b/V identities, each rendered at V yaws, one from each VIEW_BINS bin, random left/right.'''
    if views == 1:
        z = torch.randn(b, 512, generator=g)
        yaw, pitch = sample_pose(b, g, max_yaw_deg, pitch_std_deg)
        return z, yaw, pitch
    assert b % views == 0 and views == len(VIEW_BINS), (b, views)
    z = torch.randn(b // views, 512, generator=g).repeat_interleave(views, 0)
    lo = torch.tensor([float(v[0]) for v in VIEW_BINS]).repeat(b // views)
    hi = torch.tensor([float(v[1]) for v in VIEW_BINS]).repeat(b // views)
    mag = lo + (hi - lo) * torch.rand(b, generator=g)
    sign = torch.where(torch.rand(b, generator=g) < 0.5, -1.0, 1.0)
    pitch = torch.randn(b, generator=g) * math.radians(pitch_std_deg)
    return z, torch.deg2rad(sign * mag), pitch


def teacher(dev):
    from src.ArcFace import get_FaceRecognition_transformer
    return get_FaceRecognition_transformer(dev, checkpoint_path=TEACHER)


def cmd_preview(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev = torch.device('cuda')
    E = EG3D(dev)
    X3 = torch.as_tensor(np.load(a.lmk3d), device=dev)
    T = teacher(dev)
    yaws = [-70, -50, -30, 0, 30, 50, 70]
    g = torch.Generator().manual_seed(7)
    z = torch.randn(a.ids, 512, generator=g).to(dev)
    ws = E.mapping(z, a.psi)
    rows, cos = [], np.zeros((a.ids, len(yaws)))
    for i in range(a.ids):
        cam = E.cams(torch.tensor([math.radians(y) for y in yaws]), torch.zeros(len(yaws)))
        img, _ = E.render(ws[i:i + 1].repeat(len(yaws), 1, 1), cam)
        crop = align(img, project(cam, X3))
        with torch.no_grad():
            e = F.normalize(T.transform(crop * 255.).float(), dim=1)
        cos[i] = (e @ e[yaws.index(0)]).cpu().numpy()
        rows.append(crop.cpu())
    fig, ax = plt.subplots(len(rows), len(yaws), figsize=(1.4 * len(yaws), 1.5 * len(rows)))
    for r, imgs in enumerate(rows):
        for c in range(len(yaws)):
            ax[r, c].imshow(imgs[c].permute(1, 2, 0).numpy()); ax[r, c].axis('off')
            ax[r, c].set_title(f'{yaws[c]}°  cos {cos[r, c]:.2f}', fontsize=6)
    fig.tight_layout(pad=0.1)
    os.makedirs(a.outdir, exist_ok=True)
    p = os.path.join(a.outdir, f'preview_psi{a.psi}.png')
    fig.savefig(p, dpi=110)
    print('teacher cos to the frontal view of the same identity, by yaw', yaws, ':', cos.mean(0).round(3), '->', p)
    # reference: different identities, frontal
    with torch.no_grad():
        cam0 = E.cams(torch.zeros(a.ids), torch.zeros(a.ids))
        img, _ = E.render(ws, cam0)
        e = F.normalize(T.transform(align(img, project(cam0, X3)) * 255.).float(), dim=1)
        C = (e @ e.T).cpu().numpy()
    print('different identities (frontal): mean cos', C[~np.eye(a.ids, dtype=bool)].mean().round(3))


def cmd_generate(a):
    dev = torch.device('cuda')
    E = EG3D(dev)
    X3 = torch.as_tensor(np.load(a.lmk3d), device=dev)
    T = teacher(dev)
    os.makedirs(a.out, exist_ok=True)
    mm = np.lib.format.open_memmap
    IMG = mm(os.path.join(a.out, 'images.npy'), mode='w+', dtype=np.uint8, shape=(a.n, 3, 112, 112))
    EMB = mm(os.path.join(a.out, 'teacher_emb.npy'), mode='w+', dtype=np.float32, shape=(a.n, 512))
    W = mm(os.path.join(a.out, 'w.npy'), mode='w+', dtype=np.float32, shape=(a.n, 512))   # unused (static)
    POSE = np.zeros((a.n, 2), np.float32)
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    for s in range(0, a.n, a.bs):
        b = min(a.bs, a.n - s)
        z, yaw, pitch = draw(b, g, a.max_yaw, a.pitch_std, a.views)
        ws = E.mapping(z.to(dev), a.psi)
        cam = E.cams(yaw, pitch)
        img, _ = E.render(ws, cam)
        crop = align(img, project(cam, X3))
        u8 = (crop * 255).round().clamp(0, 255).byte()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=a.teacher_fp16):
            emb = T.transform(u8.float()).float()                           # teacher sees exactly the stored image
        IMG[s:s + b] = u8.cpu().numpy(); EMB[s:s + b] = emb.cpu().numpy()
        POSE[s:s + b] = torch.stack([yaw, pitch], 1).numpy()
        if (s // a.bs) % 200 == 0:
            el = time.time() - t0
            print(f'   {s + b}/{a.n}  {(s + b) / max(el, 1e-6):.1f} img/s', flush=True)
    IMG.flush(); EMB.flush(); W.flush()
    np.save(os.path.join(a.out, 'pose.npy'), POSE)
    json.dump({'format_version': 1, 'n': a.n, 'done': a.n, 'complete': True, 'source': 'eg3d',
               'pkl': EG3D_PKL, 'psi': a.psi, 'max_yaw_deg': a.max_yaw, 'pitch_std_deg': a.pitch_std,
               'seed': a.seed, 'bs': a.bs, 'views': a.views, 'teacher_fp16': a.teacher_fp16, 'image_size': 112, 'w_dim': 512,
               'teacher_checkpoint': TEACHER, 'seconds': round(time.time() - t0, 1),
               'created': time.strftime('%Y-%m-%d %H:%M:%S')}, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(f'{a.n} EG3D faces -> {a.out}')


def replay(meta, idx, bs):
    '''z, yaw, pitch of items idx of a dataset written by cmd_generate (replays its RNG, no rendering)'''
    g = torch.Generator().manual_seed(meta['seed'])
    need = set(int(i) for i in idx)
    out, top = {}, max(need)
    for s in range(0, meta['n'], bs):
        b = min(bs, meta['n'] - s)
        z, yaw, pitch = draw(b, g, meta['max_yaw_deg'], meta['pitch_std_deg'], meta.get('views', 1))
        for j in range(b):
            if s + j in need:
                out[s + j] = (z[j], yaw[j], pitch[j])
        if s + b > top:
            break
    return out


def cmd_render512(a):
    '''full 512 renders (+ projected 5 landmarks) of items of an EG3D dataset, for refine_faces.py'''
    dev = torch.device('cuda')
    meta = json.load(open(os.path.join(a.src, 'meta.json')))
    idx = np.load(a.idx) if a.idx else np.arange(meta['n'] if a.n <= 0 else a.n)
    pose_ref = np.load(os.path.join(a.src, 'pose.npy'))
    rep = replay(meta, idx, meta.get('bs', 8))
    zs = torch.stack([rep[int(i)][0] for i in idx]); yaw = torch.stack([rep[int(i)][1] for i in idx])
    pitch = torch.stack([rep[int(i)][2] for i in idx])
    assert np.allclose(yaw.numpy(), pose_ref[idx, 0], atol=1e-6), 'RNG replay does not match the dataset'
    E = EG3D(dev)
    X3 = torch.as_tensor(np.load(a.lmk3d), device=dev)
    os.makedirs(a.out, exist_ok=True)
    IMG = np.lib.format.open_memmap(os.path.join(a.out, 'images512.npy'), mode='w+', dtype=np.uint8,
                                    shape=(len(idx), 3, 512, 512))
    LMK = np.zeros((len(idx), 5, 2), np.float32)
    t0 = time.time()
    for s in range(0, len(idx), a.bs):
        e = min(s + a.bs, len(idx))
        ws = E.mapping(zs[s:e].to(dev), meta['psi'])
        cam = E.cams(yaw[s:e], pitch[s:e])
        img, _ = E.render(ws, cam)
        IMG[s:e] = (img * 255).round().byte().cpu().numpy()
        LMK[s:e] = project(cam, X3).cpu().numpy()
        if (s // a.bs) % 200 == 0:
            print(f'   {e}/{len(idx)}  {e / (time.time() - t0):.1f} img/s', flush=True)
    IMG.flush()
    np.save(os.path.join(a.out, 'lmk512.npy'), LMK)
    np.save(os.path.join(a.out, 'src_idx.npy'), idx)
    print(f'{len(idx)} 512 renders -> {a.out}')


def cmd_wsample(a):
    '''frontal aligned crops + the w that made them (cached-dataset layout), for attribute labelling'''
    dev = torch.device('cuda')
    E = EG3D(dev)
    X3 = torch.as_tensor(np.load(a.lmk3d), device=dev)
    os.makedirs(a.out, exist_ok=True)
    IMG = np.lib.format.open_memmap(os.path.join(a.out, 'images.npy'), mode='w+', dtype=np.uint8, shape=(a.n, 3, 112, 112))
    W = np.zeros((a.n, 512), np.float32)
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    for s in range(0, a.n, a.bs):
        b = min(a.bs, a.n - s)
        ws = E.mapping(torch.randn(b, 512, generator=g).to(dev), a.psi)
        cam = E.cams(torch.zeros(b), torch.zeros(b))
        img, _ = E.render(ws, cam)
        IMG[s:s + b] = (align(img, project(cam, X3)) * 255).round().clamp(0, 255).byte().cpu().numpy()
        W[s:s + b] = ws[:, 0].cpu().numpy()
        if (s // a.bs) % 250 == 0:
            print(f'   {s + b}/{a.n}  {(s + b) / (time.time() - t0):.1f} img/s', flush=True)
    IMG.flush()
    np.save(os.path.join(a.out, 'w.npy'), W)
    json.dump({'source': 'eg3d_wsample', 'n': a.n, 'psi': a.psi, 'seed': a.seed, 'pkl': EG3D_PKL, 'yaw': 0, 'pitch': 0},
              open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(f'{a.n} frontal EG3D faces + w -> {a.out}')


def cmd_agegrid(a):
    '''age sweep along the EG3D age direction, rendered at several yaws; teacher identity vs the unedited face'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev = torch.device('cuda')
    E = EG3D(dev)
    X3 = torch.as_tensor(np.load(a.lmk3d), device=dev)
    T = teacher(dev)
    D = np.load(a.dirs)
    d = torch.as_tensor(D['age_dir'], dtype=torch.float32, device=dev)
    step = 1.5 * float(D['age_std']) / float(D['age_gain'])                  # W units for 1.5 std of age
    ts = [-2, -1, 0, 1, 2]
    yaws = [0, 35, 60]
    g = torch.Generator().manual_seed(a.seed)
    w0 = E.mapping(torch.randn(a.ids, 512, generator=g).to(dev), a.psi)    # (ids, num_ws, 512)
    rows, cosr = [], {t: [] for t in ts}
    for i in range(a.ids):
        for yd in yaws:
            ws = torch.stack([w0[i] + t * step * d for t in ts])
            cam = E.cams(torch.full((len(ts),), math.radians(yd)), torch.zeros(len(ts)))
            img, _ = E.render(ws, cam)
            crop = align(img, project(cam, X3))
            rows.append((f'id {i}, yaw {yd}', crop.cpu()))
            if yd == 0:
                with torch.no_grad():
                    e = F.normalize(T.transform((crop * 255).round()), dim=1)
                for k, t in enumerate(ts):
                    cosr[t].append(float((e[k] * e[ts.index(0)]).sum()))
    print(f'age step = {step:.2f} W units per 1.5 std ({1.5 * float(D["age_std"]):.1f} years of CLIP age)')
    print('teacher cos to the unedited frontal face, by edit:', {t: round(np.mean(v), 3) for t, v in cosr.items()})
    fig, ax = plt.subplots(len(rows), len(ts), figsize=(1.3 * len(ts), 1.3 * len(rows)))
    for r, (lab, im) in enumerate(rows):
        for c in range(len(ts)):
            ax[r, c].imshow(im[c].permute(1, 2, 0).numpy()); ax[r, c].axis('off')
            if r == 0:
                ax[r, c].set_title(f'age {ts[c]:+d}', fontsize=7)
        ax[r, 0].text(-5, 56, lab, fontsize=6, ha='right', va='center')
    fig.tight_layout(pad=0.1)
    out = os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'age_grid.png')
    fig.savefig(out, dpi=100)
    print('grid ->', out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('frontal'); s.add_argument('--n', type=int, default=300); s.add_argument('--bs', type=int, default=8)
    s.add_argument('--psi', type=float, default=0.7); s.add_argument('--seed', type=int, default=123)
    s.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'frontal.npz'))
    s = sub.add_parser('landmarks'); s.add_argument('--inp', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'frontal.npz'))
    s = sub.add_parser('lift'); s.add_argument('--inp', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'frontal.npz'))
    for name in ('preview', 'generate'):
        s = sub.add_parser(name)
        s.add_argument('--lmk3d', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'lmk3d.npy'))
        s.add_argument('--psi', type=float, default=1.0)
        s.add_argument('--bs', type=int, default=8)
    s = sub.choices['preview']; s.add_argument('--ids', type=int, default=6)
    s.add_argument('--outdir', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d'))
    s = sub.choices['generate']
    s.add_argument('--n', type=int, default=64000); s.add_argument('--out', required=True)
    s.add_argument('--max_yaw', type=float, default=70.0, help='yaw ~ U(-max, max) degrees')
    s.add_argument('--pitch_std', type=float, default=8.0)
    s.add_argument('--seed', type=int, default=0); s.add_argument('--teacher_fp16', action='store_true')
    s.add_argument('--views', type=int, default=1, help='4: each identity at 4 yaws (VIEW_BINS), consecutive rows')
    s = sub.add_parser('wsample'); s.add_argument('--n', type=int, default=20000); s.add_argument('--out', required=True)
    s.add_argument('--psi', type=float, default=1.0); s.add_argument('--seed', type=int, default=7)
    s.add_argument('--bs', type=int, default=8)
    s.add_argument('--lmk3d', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'lmk3d.npy'))
    s = sub.add_parser('agegrid'); s.add_argument('--dirs', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'attr_dirs.npz'))
    s.add_argument('--ids', type=int, default=4); s.add_argument('--psi', type=float, default=1.0)
    s.add_argument('--seed', type=int, default=11)
    s.add_argument('--lmk3d', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'lmk3d.npy'))
    s = sub.add_parser('render512'); s.add_argument('--src', required=True); s.add_argument('--out', required=True)
    s.add_argument('--idx', default=None); s.add_argument('--n', type=int, default=0); s.add_argument('--bs', type=int, default=8)
    s.add_argument('--lmk3d', default=os.path.join(SCRIPT_DIR, 'results', 'eg3d', 'lmk3d.npy'))
    a = p.parse_args()
    {'render512': cmd_render512, 'frontal': cmd_frontal, 'landmarks': cmd_landmarks, 'lift': cmd_lift,
     'preview': cmd_preview, 'generate': cmd_generate, 'wsample': cmd_wsample, 'agegrid': cmd_agegrid}[a.cmd](a)


if __name__ == '__main__':
    main()
