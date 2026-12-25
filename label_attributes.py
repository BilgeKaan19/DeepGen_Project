'''
Label head pose (yaw, pitch) and apparent age of the faces in a cached dataset, for finding
attribute directions in W (find_attr_directions.py).

Runs in a separate environment so the training environment stays as in the paper:
    uv venv --python 3.10 .venv-label && source .venv-label/bin/activate
    uv pip install --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu \
        "torch==2.3.1+cpu" "torchvision==0.18.1+cpu" open_clip_torch==2.24.0 mediapipe==0.10.14 "numpy<2"
    python label_attributes.py --dataset data/synth_256k --n 30000
    python label_attributes.py --dataset data/casia_real --n 0 --pose_only --workers 24     # all, pose only

  yaw/pitch : MediaPipe FaceMesh landmarks; yaw = horizontal offset of the nose tip from the eye midpoint
              divided by the eye distance (signed, ~0 frontal); pitch analogously, vertical
  age       : CLIP ViT-B/32 zero-shot, expected value over age prompts
Output: <dataset>/attributes.npz  (idx, yaw, pitch, age, ok)
'''
import argparse
import os

import numpy as np
import torch


AGE_PROMPTS = [(5, 'a photo of the face of a small child'), (12, 'a photo of the face of a child'),
               (17, 'a photo of the face of a teenager'), (25, 'a photo of the face of a young adult'),
               (35, 'a photo of the face of an adult in their thirties'),
               (45, 'a photo of the face of a middle-aged person'),
               (60, 'a photo of the face of an older person'), (75, 'a photo of the face of an elderly person')]


def _pose_chunk(job):
    path, lo, hi = job
    imgs = np.load(path, mmap_mode='r')
    return lo, pose_labels(np.ascontiguousarray(imgs[lo:hi].transpose(0, 2, 3, 1)), quiet=True)


def pose_labels_parallel(path, n, workers, chunk=2000):
    from multiprocessing import Pool
    yaw = np.full(n, np.nan, np.float32)
    pitch = np.full(n, np.nan, np.float32)
    jobs = [(path, lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]
    with Pool(workers) as pool:
        for k, (lo, (y, p)) in enumerate(pool.imap_unordered(_pose_chunk, jobs)):
            yaw[lo:lo + len(y)], pitch[lo:lo + len(p)] = y, p
            if k % 20 == 0:
                print(f'   pose chunks {k + 1}/{len(jobs)}', flush=True)
    return yaw, pitch


def pose_labels(imgs, quiet=False):
    import cv2  # noqa: F401  (bundled with mediapipe)
    import mediapipe as mp
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False,
                                           min_detection_confidence=0.3)
    yaw = np.full(len(imgs), np.nan, np.float32)
    pitch = np.full(len(imgs), np.nan, np.float32)
    for i, im in enumerate(imgs):
        big = np.ascontiguousarray(np.pad(np.repeat(np.repeat(im, 2, 0), 2, 1), ((48, 48), (48, 48), (0, 0)), mode='edge'))
        r = mesh.process(big)
        if not r.multi_face_landmarks:
            continue
        L = r.multi_face_landmarks[0].landmark
        nose = np.array([L[1].x, L[1].y])
        le, re = np.array([L[33].x, L[33].y]), np.array([L[263].x, L[263].y])
        mouth = np.array([(L[61].x + L[291].x) / 2, (L[61].y + L[291].y) / 2])
        mid = (le + re) / 2
        d = np.linalg.norm(re - le)
        yaw[i] = (nose[0] - mid[0]) / d
        # pitch: where the nose sits between eye line and mouth (0.5 ~ neutral)
        pitch[i] = (nose[1] - mid[1]) / max(mouth[1] - mid[1], 1e-6)
        if i % 2000 == 0 and not quiet:
            print(f'   pose {i}/{len(imgs)}', flush=True)
    return yaw, pitch


@torch.no_grad()
def age_labels(imgs, bs=256):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai')
    tok = open_clip.get_tokenizer('ViT-B-32')
    model.eval()
    t = model.encode_text(tok([p for _, p in AGE_PROMPTS]))
    t = t / t.norm(dim=-1, keepdim=True)
    ages = torch.tensor([a for a, _ in AGE_PROMPTS], dtype=torch.float32)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    out = []
    for s in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[s:s+bs]).permute(0, 3, 1, 2).float() / 255.
        x = torch.nn.functional.interpolate(x, size=224, mode='bicubic', align_corners=False).clamp(0, 1)
        f = model.encode_image((x - mean) / std)
        f = f / f.norm(dim=-1, keepdim=True)
        p = (100. * f @ t.T).softmax(-1)
        out.append(p @ ages)
        if (s // bs) % 20 == 0:
            print(f'   age {s}/{len(imgs)}', flush=True)
    return torch.cat(out).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--n', type=int, default=30000)
    p.add_argument('--threads', type=int, default=32)
    p.add_argument('--pose_only', action='store_true', help='skip CLIP age (age = NaN)')
    p.add_argument('--workers', type=int, default=1, help='parallel MediaPipe processes')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    path = os.path.join(args.dataset, 'images.npy')
    imgs_all = np.load(path, mmap_mode='r')
    n = len(imgs_all) if args.n <= 0 else min(args.n, len(imgs_all))
    idx = np.arange(n)
    if args.workers > 1:
        yaw, pitch = pose_labels_parallel(path, n, args.workers)
    else:
        yaw, pitch = pose_labels(np.ascontiguousarray(imgs_all[idx].transpose(0, 2, 3, 1)))
    if args.pose_only:
        age = np.full(n, np.nan, np.float32)
    else:
        age = age_labels(np.ascontiguousarray(imgs_all[idx].transpose(0, 2, 3, 1)))
    ok = np.isfinite(yaw) & np.isfinite(pitch)
    out = os.path.join(args.dataset, 'attributes.npz')
    np.savez(out, idx=idx, yaw=yaw, pitch=pitch, age=age, ok=ok)
    print(f'{ok.mean()*100:.1f}% faces with landmarks; yaw std {np.nanstd(yaw):.3f}, age mean {np.nanmean(age):.1f} '
          f'-> {out}')


if __name__ == '__main__':
    main()
