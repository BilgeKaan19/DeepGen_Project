'''
Benchmark-guided fine-tuning in rounds.

Round 0 evaluates the start model. Every round r = 1..R then
  1. sets category weights from the benchmark gaps to the teacher (where the student is worse),
  2. fine-tunes the previous round's student for one pass over a cached dataset (train.py, hybrid mode),
  3. evaluates the new student on all benchmarks.

Categories <-> benchmarks:  general: LFW   pose: CP-LFW, CFP-FP   age: CA-LFW, AgeDB-30
weight_c = floor + (1 - 3*floor) * gap_c / sum(gap),  gap_c = mean(teacher acc - student acc) over the category

To avoid tuning on the numbers we report, the pairs of every benchmark are split in two halves:
  split A (folds 1-5): used ONLY to choose the weights
  split B (folds 6-10): reported (each half uses 5-fold cross-validated thresholds)
The usual 10-fold accuracy on all pairs is reported as well.

Arms (same seeds, same data, same start model):
  adaptive : --noise categories with the weights above, re-sampled w clipped to the W training range
  control  : the original re-sampling (isotropic N(0, I), no clipping)
  gray     : control + random-grayscale augmentation (--gray_prob) for teacher and student inputs;
             tests whether the cross-age gap is a photo-domain gap (AgeDB is ~39% grayscale, StyleGAN 0%)
  real     : ceiling test -- distill the same teacher on REAL faces (--real_dataset, from build_real_dataset.py;
             no identity labels, static: no re-sampling). Shows how much of the gap any generator could close.
  static   : --dataset without re-sampling (control for mix)
  mix      : --mix_dataset without re-sampling, e.g. 75% StyleGAN + 25% EG3D faces with yaw up to 70 deg

    python finetune_rounds.py --arm adaptive
    python finetune_rounds.py --arm control
'''
import os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import argparse
import json
import subprocess

import numpy as np
import torch

from eval import load_bin, embed, verification

TARGETS = ['lfw', 'cplfw', 'calfw', 'cfp_fp', 'agedb_30']
CATS = {'general': ['lfw'], 'pose': ['cplfw', 'cfp_fp'], 'age': ['calfw', 'agedb_30']}


def scores(emb, issame):
    n = len(issame)
    h = n // 2
    full = verification(emb, issame, 10)[0]
    a = verification(emb[:2 * h], issame[:h], 5)[0]
    b = verification(emb[2 * h:], issame[h:], 5)[0]
    return {'full': 100 * full, 'A': 100 * a, 'B': 100 * b}


def evaluate(fn, data, device):
    return {t: scores(embed(fn, imgs, device, 256, True), issame) for t, (imgs, issame) in data.items()}


def student_fn(path, device):
    from src.Network import LightNetwork
    m = LightNetwork('tinynet_a', pretrained=False)
    sd = torch.load(path, map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd and 'optimizer' in sd:
        sd = sd['model']
    m.load_state_dict(sd)
    m.to(device).eval()
    return lambda x: m((x - 0.5) / 0.5)


def weights_from(acc, teacher, floor):
    gap = {c: max(0.0, float(np.mean([teacher[t]['A'] - acc[t]['A'] for t in ts]))) for c, ts in CATS.items()}
    s = sum(gap.values()) or 1.0
    w = {c: floor + (1 - len(CATS) * floor) * gap[c] / s for c in CATS}
    return w, gap


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arm', choices=['adaptive', 'control', 'gray', 'real', 'static', 'mix'], required=True)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--seed_base', type=int, default=2021, help='round r trains with seed seed_base + r (2021 = the original runs)')
    p.add_argument('--base', default=os.path.join(SCRIPT_DIR, 'checkpoints', 'SynthDistill-TinyFaR-A.pt'))
    p.add_argument('--dataset', default=os.path.join(SCRIPT_DIR, 'data', 'synth_256k'))
    p.add_argument('--out', default=os.path.join(SCRIPT_DIR, 'results', 'finetune'))
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--iters', type=int, default=None, help='iterations per round (default: one pass over --dataset)')
    p.add_argument('--real_dataset', default=os.path.join(SCRIPT_DIR, 'data', 'casia_real'), help='for --arm real')
    p.add_argument('--name', default=None, help='results sub-folder (default: the arm name)')
    p.add_argument('--mix_dataset', default=os.path.join(SCRIPT_DIR, 'data', 'mix_sg192k_eg3d64k'), help='for --arm mix')
    p.add_argument('--gray_prob', type=float, default=0.2, help='for --arm gray (or --gray)')
    p.add_argument('--gray', action='store_true', help='add the grayscale augmentation to any arm (e.g. mix)')
    p.add_argument('--floor', type=float, default=0.1, help='minimum weight of each category')
    p.add_argument('--teacher_checkpoint', default=os.path.expanduser(
        '~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth'))
    p.add_argument('--data_dir', default=os.path.join(SCRIPT_DIR, 'binaries'))
    p.add_argument('--pair_loss', type=float, default=0.0, help='opt-in relational loss weight (train.py --pair_loss)')
    p.add_argument('--pair_pos_weight', type=float, default=1.0)
    args = p.parse_args()
    args.name = args.name or args.arm

    device = torch.device('cuda')
    os.makedirs(os.path.join(args.out, args.name), exist_ok=True)
    data = {t: load_bin(os.path.join(args.data_dir, t + '.bin')) for t in TARGETS}

    tpath = os.path.join(args.out, 'teacher_eval.json')
    if os.path.isfile(tpath):
        teacher = json.load(open(tpath))
    else:
        from src.ArcFace import get_FaceRecognition_transformer
        T = get_FaceRecognition_transformer(device, checkpoint_path=args.teacher_checkpoint)
        teacher = evaluate(lambda x: T.transform(x * 255.), data, device)
        json.dump(teacher, open(tpath, 'w'), indent=1)
        del T
        torch.cuda.empty_cache()

    log_path = os.path.join(args.out, args.name, 'rounds.json')
    rounds = json.load(open(log_path)) if os.path.isfile(log_path) else []
    base_path = os.path.join(args.out, 'round0_eval.json')
    if os.path.isfile(base_path):
        acc0 = json.load(open(base_path))
    else:
        acc0 = evaluate(student_fn(args.base, device), data, device)
        json.dump(acc0, open(base_path, 'w'), indent=1)
    if not rounds:
        rounds.append({'round': 0, 'checkpoint': args.base, 'acc': acc0})

    def show(r):
        a = r['acc']
        line = ' '.join(f'{t}={a[t]["full"]:.2f}' for t in TARGETS)
        mB = np.mean([a[t]['B'] for t in TARGETS])
        mF = np.mean([a[t]['full'] for t in TARGETS])
        print(f'[{args.name}] round {r["round"]}: {line} | mean full {mF:.2f}, mean split-B {mB:.2f}'
              + (f' | weights {r["weights"]}' if 'weights' in r else ''), flush=True)

    for r in rounds:
        show(r)
    for rnd in range(len(rounds), args.rounds + 1):
        prev = rounds[-1]
        w, gap = weights_from(prev['acc'], teacher, args.floor)
        rdir = os.path.join(args.out, args.name, f'round{rnd}')
        cmd = [sys.executable, os.path.join(SCRIPT_DIR, 'train.py'), '--model', 'TinyFaR_A',
               '--teacher_checkpoint', args.teacher_checkpoint, '--teacher_fp16',
               '--dataset', {'real': args.real_dataset, 'mix': args.mix_dataset}.get(args.arm, args.dataset),
               '--resample', 'none' if args.arm in ('real', 'static', 'mix') else 'online', '--num_epochs', '1', '--lr', str(args.lr),
               '--seed', str(args.seed_base + rnd), '--init_checkpoint', prev['checkpoint'],
               '--results_path', rdir, '--overwrite']
        if args.iters:
            cmd += ['--iterations_per_epoch_train', str(args.iters)]
        if args.arm == 'adaptive':
            cmd += ['--noise', 'categories', '--w_clamp', 'pca',
                    '--category_weights', ','.join(f'{c}={v:.4f}' for c, v in w.items())]
        if args.pair_loss > 0:
            cmd += ['--pair_loss', str(args.pair_loss), '--pair_pos_weight', str(args.pair_pos_weight)]
        if args.arm == 'gray' or args.gray:
            cmd += ['--gray_prob', str(args.gray_prob)]
        print(f'[{args.arm}] round {rnd}: weights {({c: round(v, 3) for c, v in w.items()}) if args.arm == "adaptive" else "n/a (control)"}'
              f', split-A gaps to teacher {({c: round(v, 2) for c, v in gap.items()})}', flush=True)
        subprocess.run(cmd, check=True)
        ckpt = os.path.join(rdir, 'light_model_0.pt')
        acc = evaluate(student_fn(ckpt, device), data, device)
        rec = {'round': rnd, 'checkpoint': ckpt, 'acc': acc, 'gaps_A': gap}
        if args.arm == 'adaptive':
            rec['weights'] = w
        rounds.append(rec)
        json.dump(rounds, open(log_path, 'w'), indent=1)
        show(rec)


if __name__ == '__main__':
    main()
