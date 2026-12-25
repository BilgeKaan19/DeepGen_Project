# combine disent.json (identity) + disent_clip.npz (CLIP age/attributes): identity at matched real age change
import json, numpy as np
r = json.load(open('results/age_diag/disent.json')); c = np.load('results/age_diag/disent_clip.npz')
S = r['steps']; z = S.index(0); out = {}
print(f'{"variant":20s} {"step":>4s} {"dAge":>6s} {"T":>5s} {"R50":>5s} {"dGlass":>6s} {"dMale":>6s} {"dBald":>6s}')
for vi, (name, v) in enumerate(r['variants'].items()):
    da = c['age'][vi].mean(1) - c['age'][vi, z].mean()
    T = np.array([x['T'] for x in v['rows']]); R = np.array([x['T50'] for x in v['rows']])
    for si, st in enumerate(S):
        g = lambda k: (c[k][vi, si] > .5).mean() - (c[k][vi, z] > .5).mean()
        print(f'{name:20s} {st:+4d} {da[si]:+6.1f} {T[si]:5.2f} {R[si]:5.2f} {g("glasses"):+6.2f} {g("male"):+6.2f} {g("bald"):+6.2f}')
    o = np.argsort(da); out[name] = {f'id_at_{t:+d}y': round(float(np.interp(t, da[o], T[o], left=np.nan, right=np.nan)), 3) for t in (-15, 10, 20, 25)}
    out[name]['max_dage'] = round(float(da.max()), 1); out[name]['min_dage'] = round(float(da.min()), 1)
print(); print('teacher identity at matched CLIP age change (interpolated):')
for k, v in out.items(): print(f'  {k:20s}', v)
json.dump(out, open('results/age_diag/report.json', 'w'), indent=1)
