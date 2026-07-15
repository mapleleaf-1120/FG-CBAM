import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from style import *
import dataio as D

df = None  # seed_data not needed; ID values are hardcoded (verified against Table 3)
ood = D.ood()

models = ['baseline','cbam','eca','ca','simam','fgcbam']

# ID overall shortfall (shortfall_best; qualified units contribute 0, so overall == deficient sum)
# Verified against paper Table 3 overall-scope shortfall column.
ID_SHORTFALL = {'baseline':0.2973,'cbam':0.2778,'eca':0.2675,
                'ca':0.2779,'simam':0.3170,'fgcbam':0.2426}
def id_overall_shortfall(m):
    return ID_SHORTFALL[m]

# OOD overall shortfall + mAP from ood_per_seed (2 classes summed per seed)
def ood_stats(m):
    sub = ood[ood['model']==m]
    # overall shortfall = sum of the 2 classes per seed, mean over seeds
    per_seed_sf = sub.groupby('seed')['shortfall'].sum()
    per_seed_map = sub.groupby('seed')['mAP50_95'].mean()
    return (per_seed_sf.mean(), per_seed_sf.std(ddof=0),
            per_seed_map.mean(), per_seed_map.std(ddof=0))

fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

# ---- (a) ID vs OOD shortfall bars, sorted by OOD shortfall ascending ----
ax = axes[0]
order = sorted(models, key=lambda m: ood_stats(m)[0])
x = np.arange(len(order))
bw = 0.38
id_vals = [id_overall_shortfall(m) for m in order]
ood_vals = [ood_stats(m)[0] for m in order]
ood_sd = [ood_stats(m)[1] for m in order]
ax.bar(x - bw/2, id_vals, bw, color=C_ID_LIGHT, zorder=3, label='In-distribution')
ax.bar(x + bw/2, ood_vals, bw, yerr=ood_sd, zorder=3,
       color=[MODEL_COLORS[m] for m in order], label='OOD (Lincoln Beet)',
       error_kw=dict(ecolor='#333', capsize=3, lw=1.0))
# custom legend (two swatches)
from matplotlib.patches import Patch
leg = [Patch(facecolor=C_ID_LIGHT, label='In-distribution'),
       Patch(facecolor=C_FGCBAM, label='OOD (Lincoln Beet)')]
ax.legend(handles=leg, loc='upper center', ncol=2, frameon=False)
ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m] for m in order], rotation=15)
ax.set_ylabel('Overall shortfall sum')
ax.set_title('In-distribution vs OOD shortfall')
ax.grid(axis='x', visible=False)
panel_label(ax, '(a)', x=-0.13, size=14)

# ---- (b) OOD shortfall vs mAP trade-off scatter ----
ax = axes[1]
# per-model label offsets (points, dx, dy, ha, va) tuned to avoid collisions
lbl_off = {
    'fgcbam':   (10, 0,  'left',  'center'),
    'cbam':     (10, 8,  'left',  'bottom'),
    'ca':       (10, -4, 'left',  'top'),
    'simam':    (0, 14,  'center','bottom'),
    'baseline': (-10, -12,'right', 'top'),
    'eca':      (0, -16, 'center','top'),
}
for m in models:
    sfm, sfs, mpm, mps = ood_stats(m)
    ax.errorbar(sfm, mpm, xerr=sfs, yerr=mps, fmt='o', color=MODEL_COLORS[m], ms=12,
                capsize=3, elinewidth=1.3, zorder=4, markeredgecolor='white',
                markeredgewidth=0.8)
    dx, dy, ha, va = lbl_off[m]
    ax.annotate(MODEL_LABEL[m], (sfm, mpm), textcoords='offset points',
                xytext=(dx,dy), fontsize=10, ha=ha, va=va, zorder=6,
                color=MODEL_COLORS[m], fontweight='bold')
ax.invert_xaxis()  # lower shortfall (better) to the right
# add margins so labels aren't clipped
ax.margins(0.16)
ax.set_xlabel('OOD shortfall sum ( \u2190 better)')
ax.set_ylabel('OOD mAP@50\u201395 (better \u2191)')
ax.set_title('OOD shortfall\u2013mAP trade-off')
panel_label(ax, '(b)', x=-0.13, size=14)

fig.tight_layout(w_pad=2.5)
save_all(fig, 'Figure10')
print("Figure 10 done")
for m in order:
    s = ood_stats(m)
    print(f"  {MODEL_LABEL[m]:9} OOD sf={s[0]:.4f}  mAP={s[2]:.3f}")
