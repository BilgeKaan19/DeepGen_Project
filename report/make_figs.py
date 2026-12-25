'''Figures of the final report. Every bar is recomputed from the raw logs; C1 comes from the team's result table.'''
import json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, '..', 'results'); L = json.load; os.makedirs(f'{H}/figs', exist_ok=True)
T = {k: v['full'] for k, v in L(open(f'{R}/finetune/teacher_eval.json')).items()}
gap = lambda g: np.array([(T['cplfw'] - g['cplfw'] + T['cfp_fp'] - g['cfp_fp']) / 2, (T['calfw'] - g['calfw'] + T['agedb_30'] - g['agedb_30']) / 2])
def last(p, i=-1):
    r = L(open(p))[i]; a = r.get('acc') or r.get('eval') or r
    return gap({t: a[t]['full'] if isinstance(a[t], dict) else a[t] for t in T})
def ft(*n): return np.mean([last(f'{R}/finetune/{x}/rounds.json') for x in n], 0)
S = lambda b: [f'{b}_s{s}' for s in (2021, 3021, 4021)]
def sc(n, i): return last(f'{R}/scratch/{n}/epochs.json', i)
best = ['mix50_ref_gray', 'mix50_ref_gray_s3021', 'mix50_ref_gray_s4021']
c1b = dict(cplfw=86.533, cfp_fp=91.6, calfw=94.383, agedb_30=94.983); c1 = dict(cplfw=89.533, cfp_fp=94.329, calfw=94.2, agedb_30=93.75)
rows = [('Re-balanced generator fine-tune', gap(c1) - gap(c1b), '1'),
        ('Fixed pose sampling', gap(dict(cplfw=87.7, cfp_fp=92.543, calfw=94.833, agedb_30=94.883)) - gap(c1b), '1'),
        ('Adaptive pose sampling', gap(dict(cplfw=87.6, cfp_fp=92.671, calfw=94.583, agedb_30=95.05)) - gap(c1b), '1'),
        ('Generative mixture, from scratch', sc('adaptive_noaug', 11) - sc('control', 11), '1'),
        ('+ gray / low-res / blur augmentation', sc('adaptive', 11) - sc('adaptive_noaug', 11), '1'),
        ('SDXL realism on EG3D renders', ft(*best) - ft(*S('mix50_gray')), '3'),
        ('Raw EG3D, 50% share', ft(*S('mix50_gray')) - ft('gray'), '3'),
        ('Grayscale augmentation, fine-tune', ft('gray') - ft('control'), '1'),
        ('Multi-view identities', ft(*S('mix50_mv_gray')) - ft(*best), '3'),
        ('Learned age mapper', ft(*S('mix50_age1_gray')) - ft(*best), '3'),
        ('Shared targets (age edits)', ft(*S('mix50_agesh_gray')) - ft(*S('mix50_age1_gray')), '3'),
        ('Pair loss (multi-view)', ft(*S('mix50_mvpair_gray')) - ft(*S('mix50_mv_gray')), '3'),
        ('Balanced yaw/age mapper', sc('adaptive_bm3', 11) - sc('adaptive_am3_64k', 11), '1'),
        ('Adversarial latent search', (sc('adv_ft', 15) + sc('adv_ft_s3021', 15) - sc('ctrl_ft', 15) - sc('ctrl_ft_s3021', 15)) / 2, '2'),
        ('Conditional G(z,c) as source', (sc('c2_ft', 15) + sc('c2_ft_s3021', 15) - sc('ctrl_ft', 15) - sc('ctrl_ft_s3021', 15)) / 2, '2'),
        ('Relational loss, whole batch', sc('ctrl_rel_ft', 15) - sc('ctrl_ft', 15), '1')]
for n, d, s in rows: print(f'{n:42s} n={s} pose {d[0]:+.2f} age {d[1]:+.2f}')
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'pdf.fonttype': 42})
f, ax = plt.subplots(1, 2, figsize=(7.1, 3.2), sharey=True, gridspec_kw=dict(wspace=.06)); y = np.arange(len(rows))[::-1]
for k, (a, c, t) in enumerate(zip(ax, ('#257de0', '#f47230'), ('Change in pose gap (pp)', 'Change in age gap (pp)'))):
    v = np.array([r[1][k] for r in rows]); a.axvspan(-.3, .3, color='#ececec', lw=0, zorder=0); a.axvline(0, color='#666', lw=.7)
    a.barh(y, v, .62, color=c, zorder=2); a.set_title(t + ', lower is better', fontsize=8); a.set_xlim(*((-3.5, 1.1) if k == 0 else (-1.15, 1.15)))
    pad = .015 * np.ptp(a.get_xlim())
    for i, x in zip(y, v): a.text(x + (pad if x >= 0 else -pad), i, f'{x:+.2f}'.replace('-', '\u2212'), va='center', ha='left' if x >= 0 else 'right', fontsize=7, color='#191919', zorder=3)
    for s in ('top', 'right', 'left'): a.spines[s].set_visible(False)
    a.tick_params(axis='y', length=0); a.tick_params(axis='x', labelsize=7)
ax[0].set_yticks(y); ax[0].set_yticklabels([f'{n}  (n={s})' for n, _, s in rows], fontsize=7.5); ax[0].get_yticklabels()[0].set_fontweight('bold')
f.savefig(f'{H}/figs/contributions.pdf', bbox_inches='tight', pad_inches=.02); f.savefig(f'{H}/figs/contributions.png', dpi=170, bbox_inches='tight')
Image.open(f'{R}/c2/c2_ffhq500/grid_0500.png').convert('RGB').resize((1395, 776), Image.LANCZOS).save(f'{H}/figs/c2_grid.jpg', quality=90)
# per-epoch gaps, original algorithm vs adaptive mixture (with and without augmentation)
f, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw=dict(wspace=.28))
for n, lab, c, m in (('control', 'Original', '#257de0', 'o'), ('adaptive_noaug', 'Mixture', '#00b894', 's'), ('adaptive', 'Mixture + aug.', '#f47230', '^')):
    h = L(open(f'{R}/scratch/{n}/epochs.json'))[:12]; i0 = 0 if n == 'control' else 1
    for a, k in zip(ax, ('pose_gap', 'age_gap')): a.plot(range(i0, 12), [r['summary'][k] for r in h][i0:], color=c, lw=1.3, marker=m, ms=2.8, label=lab)
for a, t in zip(ax, ('Pose gap (pp)', 'Age gap (pp)')):
    a.set_title(t, fontsize=8); a.set_xlabel('epoch', fontsize=7); a.tick_params(labelsize=7); a.grid(axis='y', color='#e6e6e6', lw=.5); a.set_xticks([1, 4, 7, 10]); a.set_ylim(0)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
ax[0].legend(fontsize=6, frameon=False, loc='lower left')
f.savefig(f'{H}/figs/curves.pdf', bbox_inches='tight', pad_inches=.02)
# re-balanced generator: output distributions and same-latent pairs, from the files in report_assets
import csv
from PIL import ImageDraw, ImageFont
A = f'{H}/c1_assets'; rd = lambda n: list(csv.DictReader(open(f'{A}/{n}')))
D = rd('generator_distributions.csv'); f, ax = plt.subplots(1, 2, figsize=(3.5, 1.7), gridspec_kw=dict(wspace=.22))
for a, k, t in zip(ax, ('Yaw', 'Age'), ('|yaw| (degrees)', 'Age (years)')):
    for j, (m, lab, c) in enumerate((('Original', 'Original', '#257de0'), ('1,000 kimg', 'Re-balanced', '#f47230'))):
        r = [d for d in D if d['Model'] == m and d['Attribute'] == k]; v = [float(d['Percent of valid']) for d in r]; x = np.arange(5) + (j - .5) * .42
        a.bar(x, v, .39, color=c, label=lab)
        for p, q in zip(x, v): a.text(p, q + 1, f'{int(q + .5)}' if q >= 1 else f'{q:.1f}', ha='center', fontsize=5, color='#191919')
    a.set_xticks(range(5)); a.set_xticklabels([d['Bin'].replace('\u00b0', '') for d in r], fontsize=6, rotation=35); a.set_title(t, fontsize=8); a.set_ylim(0, 72); a.tick_params(axis='y', labelsize=6)
    for s in ('top', 'right'): a.spines[s].set_visible(False)
ax[0].set_ylabel('% of faces', fontsize=7); ax[1].legend(fontsize=6, frameon=False, loc='upper right')
f.savefig(f'{H}/figs/c1_dist.pdf', bbox_inches='tight', pad_inches=.02)
M = {(r['Model'], r['Image'][-9:-4]): r for r in rd('selected_image_manifest.csv')}
ids = '01548 00349 01703 01662 00506 00822 00874 01192'.split(); n, g, h = 256, 8, 38
C = Image.new('RGB', (8 * (n + g) - g, 2 * (n + h)), 'white'); dr = ImageDraw.Draw(C)
ft_ = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), 'fonts/ttf/DejaVuSerif.ttf'), 25)
for r_, m in enumerate(('original', 'full_1000')):
    for c_, i in enumerate(ids):
        q = M[m, i]; dr.text((c_ * (n + g) + n / 2, r_ * (n + h) + 17), f"{float(q['Estimated yaw (deg)']):+.0f}\u00b0, age {float(q['Estimated age']):.0f}".replace('-', '\u2212'), fill='black', font=ft_, anchor='mm')
        C.paste(Image.open(f"{A}/selected_images/{m}/{i}.png").convert('RGB').resize((n, n)), (c_ * (n + g), r_ * (n + h) + h))
C.save(f'{H}/figs/c1_pairs.jpg', quality=92)
