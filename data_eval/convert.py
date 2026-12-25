'''Build InsightFace-style .bin files (list of JPEG bytes, issame) for extra evaluation-only benchmarks.
  xqlfw : LSIbabnikz/xqlfw_bin shards (already 112x112 aligned); pairs re-ordered genuine/impostor alternating
          so every contiguous 10-fold split is balanced.
  cacdvs: official CACD-VS (250x250 OpenCV crops) -> 5 landmarks from MediaPipe FaceMesh -> ArcFace 112 similarity
          alignment; official order kept (10 folds of 400 pairs, first 200 positive). Run with .venv-label.'''
import io, json, os, pickle, sys, tarfile, glob
import numpy as np
from PIL import Image
D = os.path.dirname(os.path.abspath(__file__))


def xqlfw():
    pairs = {'genuine': [], 'imposter': []}
    for t in sorted(glob.glob(f'{D}/xqlfw/s*.tar')):
        tf = tarfile.open(t); files = {m.name: m for m in tf.getmembers()}
        for n in sorted(files):
            if n.endswith('.img1'):
                k = n[:-5]; pairs[k.split('/')[0]].append((tf.extractfile(files[k + '.img1']).read(), tf.extractfile(files[k + '.img2']).read()))
    g, i = pairs['genuine'], pairs['imposter']; print('xqlfw', len(g), len(i))
    bins, same = [], []
    for a, b in zip(g, i):
        bins += [a[0], a[1], b[0], b[1]]; same += [True, False]
    pickle.dump((bins, same), open(f'{D}/xqlfw.bin', 'wb'))


ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def cacdvs():
    import cv2, mediapipe as mp
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.2)
    bins, same, fail = [], [], 0
    for p in range(4000):
        for s in (0, 1):
            im = np.asarray(Image.open(f'{D}/cacdvs/CACD_VS/{p:04d}_{s}.jpg').convert('RGB'))
            r = mesh.process(im)
            if r.multi_face_landmarks:
                L = r.multi_face_landmarks[0].landmark; P = lambda i: np.array([L[i].x * im.shape[1], L[i].y * im.shape[0]])
                pts = np.stack([(P(33) + P(133)) / 2, (P(362) + P(263)) / 2, P(1), P(61), P(291)]).astype(np.float32)
                M = cv2.estimateAffinePartial2D(pts, ARC, method=cv2.LMEDS)[0]
                out = cv2.warpAffine(im, M, (112, 112), borderValue=0)
            else:                                   # fallback: centre crop resize
                fail += 1; out = np.asarray(Image.fromarray(im[25:225, 25:225]).resize((112, 112)))
            buf = io.BytesIO(); Image.fromarray(out).save(buf, format='JPEG', quality=95); bins.append(buf.getvalue())
        same.append((p % 400) < 200)
    print('cacdvs pairs', len(same), 'landmark failures', fail)
    pickle.dump((bins, same), open(f'{D}/cacdvs.bin', 'wb'))


{'xqlfw': xqlfw, 'cacdvs': cacdvs}[sys.argv[1]]()
