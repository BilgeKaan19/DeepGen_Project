'''Mouth-opening label from MediaPipe FaceMesh (run in .venv-label):
  mouth = |inner upper lip (13) - inner lower lip (14)| / |eye midpoint - inner upper lip (13)|
Both distances are roughly vertical, so the ratio is insensitive to yaw (a width-normalised MAR is not), and the
denominator does not move when the jaw drops. NaN where no face is found.
    .venv-label/bin/python results/balanced_mapper/mouth/label_mouth.py <images.npy> <n> <out.npy> [--workers 24]'''
import sys, argparse
import numpy as np


def chunk(job):
    import mediapipe as mp
    path, lo, hi = job
    imgs = np.load(path, mmap_mode='r')
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.3)
    out = np.full(hi - lo, np.nan, np.float32)
    for i in range(lo, hi):
        im = np.ascontiguousarray(imgs[i].transpose(1, 2, 0))
        big = np.ascontiguousarray(np.pad(np.repeat(np.repeat(im, 2, 0), 2, 1), ((48, 48), (48, 48), (0, 0)), mode='edge'))
        r = mesh.process(big)
        if not r.multi_face_landmarks: continue
        P = lambda j: np.array([r.multi_face_landmarks[0].landmark[j].x, r.multi_face_landmarks[0].landmark[j].y])
        eye = (P(33) + P(263)) / 2
        out[i - lo] = np.linalg.norm(P(13) - P(14)) / max(np.linalg.norm(eye - P(13)), 1e-6)
    return lo, out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('path'); p.add_argument('n', type=int); p.add_argument('out')
    p.add_argument('--workers', type=int, default=24); a = p.parse_args()
    from multiprocessing import Pool
    n = min(a.n, len(np.load(a.path, mmap_mode='r'))); y = np.full(n, np.nan, np.float32)
    jobs = [(a.path, lo, min(lo + 1000, n)) for lo in range(0, n, 1000)]
    with Pool(a.workers) as pool:
        for k, (lo, v) in enumerate(pool.imap_unordered(chunk, jobs)):
            y[lo:lo + len(v)] = v
            if k % 10 == 0: print(f'{k + 1}/{len(jobs)}', flush=True)
    np.save(a.out, y); print('ok', np.isfinite(y).mean(), 'median', np.nanmedian(y), 'p90', np.nanpercentile(y, 90))
