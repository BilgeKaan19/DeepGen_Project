'''Recompute the "All main trials" table of the report from the raw logs in ../results and ../c1/logs.
    python report/make_table.py'''
import csv, json, os
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); L = lambda p: json.load(open(p))
K = ('cplfw', 'cfp_fp', 'calfw', 'agedb_30')
T = {k: v['full'] for k, v in L(f'{R}/finetune/teacher_eval.json').items()}
def acc(p, i):
    r = L(p)[i]; a = r.get('acc') or r.get('eval') or r
    return [a[k]['full'] if isinstance(a[k], dict) else a[k] for k in K]
def row(proto, name, runs):
    m = [sum(c) / len(runs) for c in zip(*runs)]; d = [T[k] - v for k, v in zip(K, m)]
    print(f'{proto} {name:32s} n={len(runs)} ' + ' '.join(f'{v:6.2f}' for v in m) + f'  pose gap {(d[0] + d[1]) / 2:5.2f}  age gap {(d[2] + d[3]) / 2:5.2f}')
ft = lambda *n: [acc(f'{R}/finetune/{x}/rounds.json', -1) for x in n]
sc = lambda i, *n: [acc(f'{R}/scratch/{x}/epochs.json', i) for x in n]
S = lambda b: [f'{b}_s{s}' for s in (2021, 3021, 4021)]
S0 = lambda b: [b, f'{b}_s3021', f'{b}_s4021']
print(f'{"":35s}     ' + ' '.join(f'{k:>6s}' for k in ('CPLFW', 'CFP', 'CALFW', 'AgeDB')))
row('A', 'Published TinyFaR-A', [acc(f'{R}/finetune/control/rounds.json', 0)])
for n, r in (('Static StyleGAN set', ['static']), ('Online re-sampling', ['control']), ('Grayscale', ['gray']), ('DiscoFaceGAN 25%', S0('mix25_disco')),
             ('Raw EG3D 25%', S0('mix')), ('Raw EG3D 50% + gray', S('mix50_gray')), ('Refined EG3D 50% + gray', S0('mix50_ref_gray')),
             ('  + multi-view people', S('mix50_mv_gray')), ('  + multi-view, pair loss', S('mix50_mvpair_gray')), ('  + age mapper', S('mix50_age1_gray')),
             ('  + age shared target', S('mix50_agesh_gray')), ('Real CASIA-WebFace (reference)', ['real'])): row('A', n, ft(*r))
for n, r in (('Original algorithm', 'control'), ('Mixture, no augmentation', 'adaptive_noaug'), ('Mixture + augmentation', 'adaptive')): row('B', n, sc(11, r))
for n, r in (('Mixture, continued', 'ctrl_ft'), ('Adversarial search', 'adv_ft'), ('Conditional G(z,c)', 'c2_ft')): row('C', n, sc(15, r, r + '_s3021'))
for r in csv.DictReader(open(f'{H}/../c1/logs/benchmark_results.csv')): row('D', r['Method'], [[float(r[k]) for k in ('CPLFW', 'CFP-FP', 'CALFW', 'AgeDB-30')]])
