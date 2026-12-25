'''
Real-data ceiling test: turn an insightface-aligned RecordIO face set (e.g. CASIA-WebFace,
faces_webface_112x112: train.rec + train.idx) into the cached-dataset format of generate_dataset.py,
so train.py can distill the same teacher on REAL faces with --dataset <out> --resample none.

Identity labels are NOT used -- only images and the teacher's embeddings, exactly like SynthDistill.
This is a diagnostic (how much of the student-teacher gap any better generator could close), not a
SynthDistill result. w.npy is all zeros (unused in static mode).

    python build_real_dataset.py --rec data/casia_raw/train.rec --out data/casia_real --teacher_fp16
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import io
import json
import struct
import time

import numpy as np
import torch
from PIL import Image

MAGIC = 0xced7230a


def read_records(rec_path, idx_path, header_only=False):
    '''Yield JPEG bytes of every image record (flag == 0) of an MXNet RecordIO file, without mxnet.'''
    offsets = []
    with open(idx_path) as f:
        for line in f:
            k, off = line.split()
            offsets.append((int(k), int(off)))
    offsets.sort()
    with open(rec_path, 'rb') as f:
        for _, off in offsets:
            f.seek(off)
            magic, lrec = struct.unpack('<II', f.read(8))
            assert magic == MAGIC, f'bad magic at {off}'
            length = lrec & ((1 << 29) - 1)
            buf = f.read(24 if header_only else length)
            flag, label, id1, id2 = struct.unpack('<IfQQ', buf[:24])
            if flag != 0:          # header / identity-range records
                continue
            yield buf[24:]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rec', required=True)
    p.add_argument('--idx', default=None, help='default: <rec>.idx next to the .rec')
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=None, help='keep at most this many images')
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--teacher_fp16', action='store_true')
    p.add_argument('--teacher_checkpoint', default=os.path.expanduser(
        '~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth'))
    args = p.parse_args()
    idx = args.idx or os.path.splitext(args.rec)[0] + '.idx'

    n = sum(1 for _ in read_records(args.rec, idx, header_only=True))
    if args.n:
        n = min(n, args.n)
    print(f'decoding {n} images from', args.rec, flush=True)
    os.makedirs(args.out, exist_ok=True)
    open_mm = np.lib.format.open_memmap
    IMG = open_mm(os.path.join(args.out, 'images.npy'), mode='w+', dtype=np.uint8, shape=(n, 3, 112, 112))
    for i, jpg in enumerate(read_records(args.rec, idx)):
        if i >= n:
            break
        im = Image.open(io.BytesIO(jpg)).convert('RGB')
        if im.size != (112, 112):
            im = im.resize((112, 112), Image.BILINEAR)
        IMG[i] = np.asarray(im).transpose(2, 0, 1)
        if i % 50000 == 0:
            print(f'   {i} images', flush=True)
    W = open_mm(os.path.join(args.out, 'w.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
    W.flush(); del W

    from src.ArcFace import get_FaceRecognition_transformer
    dev = torch.device('cuda')
    teacher = get_FaceRecognition_transformer(dev, checkpoint_path=args.teacher_checkpoint)
    EMB = open_mm(os.path.join(args.out, 'teacher_emb.npy'), mode='w+', dtype=np.float32, shape=(n, 512))
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, n, args.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(IMG[s:s + args.batch_size])).to(dev)
            with torch.autocast('cuda', dtype=torch.float16, enabled=args.teacher_fp16):
                EMB[s:s + len(x)] = teacher.transform(x.float()).float().cpu().numpy()   # same call as generate_dataset.py
    IMG.flush(); EMB.flush()
    meta = {'format_version': 1, 'n': n, 'done': n, 'complete': True, 'source': 'real',
            'rec': os.path.abspath(args.rec), 'teacher_fp16': args.teacher_fp16, 'image_size': 112,
            'w_dim': 512, 'teacher_checkpoint': os.path.abspath(args.teacher_checkpoint),
            'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'teacher_seconds': round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)
    print(f'{n} real faces -> {args.out}')


if __name__ == '__main__':
    main()
