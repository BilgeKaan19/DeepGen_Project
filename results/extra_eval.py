'''Evaluation-only extra benchmarks (never used for choosing methods): CFP-FF (frontal control), XQLFW (cross-quality),
CACD-VS (cross-age, MediaPipe-aligned), TALFW (adversarial LFW). Same 10-fold protocol / flip as the main benchmarks.
Scores teacher, original TinyFaR-A and the round-5 checkpoint of every finished run; cached in results/extra_eval.json.'''
import os, sys, json, glob
sys.path.insert(0, os.getcwd())
import torch
from finetune_rounds import scores, student_fn
from eval import load_bin, embed
dev = torch.device('cuda')
SETS = {'cfp_ff': 'binaries/cfp_ff.bin', 'xqlfw': 'data_eval/xqlfw.bin', 'cacdvs': 'data_eval/cacdvs.bin', 'talfw': 'data_eval/talfw.bin'}
data = {k: load_bin(p) for k, p in SETS.items()}
OUT = 'results/extra_eval.json'
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
def run(name, fn):
    if name in res: return
    res[name] = {k: round(scores(embed(fn, im, dev, 256, True), s)['full'], 3) for k, (im, s) in data.items()}
    print(name, res[name], flush=True); json.dump(res, open(OUT, 'w'), indent=1)
if 'TEACHER' not in res:
    from src.ArcFace import get_FaceRecognition_transformer
    T = get_FaceRecognition_transformer(dev, checkpoint_path=os.path.expanduser('~/bob_data/data/pytorch/iresnet-91a5de61/iresnet100-73e07ba7.pth'))
    run('TEACHER', lambda x: T.transform(x * 255.)); del T; torch.cuda.empty_cache()
run('ORIGINAL', student_fn('checkpoints/SynthDistill-TinyFaR-A.pt', dev))
for d in sorted(glob.glob('results/finetune/*/round5/light_model_0.pt')):
    run(d.split('/')[2], student_fn(d, dev))
