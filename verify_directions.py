'''Check the W-space attribute directions (results/attr_dirs.npz) by walking faces along them and measuring.
  render (.venv)       : N identities x steps along yaw and along age (in attribute-std units, as train uses them),
                         teacher identity cosine to the unedited face
  label  (.venv-label) : MediaPipe yaw ratio + CLIP age on every image (same labellers as find_attr_directions.py);
                         also labels EG3D renders with known camera yaw -> ratio-to-degrees calibration
  report (.venv)       : table + grid
    python verify_directions.py render ; .venv-label/bin/python verify_directions.py label ; python verify_directions.py report
'''
import os, sys, json
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import numpy as np
OUT = os.path.join(SCRIPT_DIR, 'results', 'verify_dirs'); os.makedirs(OUT, exist_ok=True)
STEPS = np.array([-3, -2, -1, 0, 1, 2, 3], np.float32); N = 300
mode = sys.argv[1]

if mode == 'render':
    import torch, torch.nn.functional as F
    from src.stylegan_utils import load_stylegan, synthesize
    from src.ArcFace import get_FaceRecognition_transformer
    dev = torch.device('cuda')
    G = load_stylegan(os.path.join(SCRIPT_DIR, 'stylegan3'), os.path.join(SCRIPT_DIR, 'stylegan2-ffhq-256x256.pkl'), dev)
    T = get_FaceRecognition_transformer(dev, checkpoint_path=os.path.expanduser('~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth'))
    a = np.load(os.path.join(SCRIPT_DIR, 'results', 'attr_dirs.npz'))
    g = torch.Generator(device=dev).manual_seed(0)
    with torch.no_grad():
        w = G.mapping(torch.randn(N, G.z_dim, device=dev, generator=g), None, truncation_psi=1.0)[:, 0]
        imgs = np.zeros((2, len(STEPS), N, 112, 112, 3), np.uint8); idc = np.zeros((2, len(STEPS), N), np.float32)
        for ai, k in enumerate(['yaw', 'age']):
            d = torch.as_tensor(a[f'{k}_dir'], dtype=torch.float32, device=dev)
            step = float(a[f'{k}_std']) / float(a[f'{k}_gain'])
            e0 = None
            for si in [3, 0, 1, 2, 4, 5, 6]:
                ws = w + STEPS[si] * step * d
                x = torch.cat([synthesize(G.synthesis, ws[i:i + 50, None].repeat(1, G.num_ws, 1)) for i in range(0, N, 50)])
                e = F.normalize(T.transform(x * 255.).float(), dim=1)
                if e0 is None: e0 = e
                idc[ai, si] = (e * e0).sum(1).cpu().numpy()
                imgs[ai, si] = (x * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    np.savez(os.path.join(OUT, 'sweeps.npz'), imgs=imgs, idc=idc, steps=STEPS)
    print('rendered', imgs.shape)

elif mode == 'label':
    from label_attributes import pose_labels, age_labels
    d = np.load(os.path.join(OUT, 'sweeps.npz')); imgs = d['imgs']
    flat = imgs.reshape(-1, 112, 112, 3)
    yaw, _ = pose_labels(flat, quiet=True); age = age_labels(flat)
    # calibration: EG3D raw renders with known camera yaw (radians, column 0 of pose.npy)
    E = np.load(os.path.join(SCRIPT_DIR, 'data', 'eg3d_64k', 'images.npy'), mmap_mode='r')[:3000]
    P = np.load(os.path.join(SCRIPT_DIR, 'data', 'eg3d_64k', 'pose.npy'))[:3000]
    eyaw, _ = pose_labels(np.ascontiguousarray(E.transpose(0, 2, 3, 1)), quiet=True)
    np.savez(os.path.join(OUT, 'labels.npz'), yaw=yaw.reshape(imgs.shape[:3]), age=age.reshape(imgs.shape[:3]),
             eg3d_ratio=eyaw, eg3d_deg=np.degrees(P[:, 0]))
    print('labelled')

elif mode == 'report':
    d = np.load(os.path.join(OUT, 'sweeps.npz')); L = np.load(os.path.join(OUT, 'labels.npz'))
    r, deg = L['eg3d_ratio'], L['eg3d_deg']; ok = np.isfinite(r) & (np.abs(deg) < 50)
    k = np.polyfit(r[ok], deg[ok], 1); rr = np.corrcoef(r[ok], deg[ok])[0, 1]
    # sign convention may differ between EG3D yaw and the ratio: report magnitude in degrees
    todeg = lambda x: np.polyval(k, x) - np.polyval(k, 0)
    print(f'calibration: deg = {k[0]:.1f} * ratio + {k[1]:.1f}  (r={rr:.3f}, n={ok.sum()}; detection on EG3D {np.isfinite(r).mean()*100:.0f}%)')
    rep = {'calib_deg_per_ratio': float(k[0]), 'calib_r': float(rr), 'steps': d['steps'].tolist()}
    for ai, kname in enumerate(['yaw', 'age']):
        y, a, idc = L['yaw'][ai], L['age'][ai], d['idc'][ai]
        y0, a0 = y[3], a[3]
        rows = []
        print(f'\nwalk along {kname} direction (steps in attribute stds):')
        print(' step |  |yaw| deg  d|yaw| deg | age   d age |  identity cos | face found')
        for si, s in enumerate(d['steps']):
            m = np.isfinite(y[si]) & np.isfinite(y0)
            ay = np.abs(todeg(y[si][m])); ay0 = np.abs(todeg(y0[m]))
            row = dict(step=float(s), abs_yaw_deg=float(ay.mean()), d_abs_yaw_deg=float((ay - ay0).mean()),
                       yaw_signed_change_deg=float(todeg(y[si][m]).mean() - todeg(y0[m]).mean()),
                       age=float(a[si].mean()), d_age=float((a[si] - a0).mean()), id_cos=float(idc[si].mean()),
                       face_found=float(np.isfinite(y[si]).mean()))
            rows.append(row)
            print(f' {s:+.0f}   | {row["abs_yaw_deg"]:6.1f}  {row["yaw_signed_change_deg"]:+7.1f}   | {row["age"]:5.1f} {row["d_age"]:+6.1f} |   {row["id_cos"]:.3f}      | {row["face_found"]*100:.0f}%')
        rep[kname] = rows
    json.dump(rep, open(os.path.join(OUT, 'report.json'), 'w'), indent=1)
    from PIL import Image
    im = d['imgs'][:, :, :6]                        # 2 attrs x 7 steps x 6 ids
    g = np.concatenate([np.concatenate([np.concatenate(list(im[ai, :, j]), 1) for j in range(6)], 0) for ai in range(2)], 0)
    Image.fromarray(g).save(os.path.join(OUT, 'grid.png')); print('grid ->', os.path.join(OUT, 'grid.png'))
