import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from style import *
import dataio as D

m = D.morphology()

# Unit order as in original: Drone/sugarbeet, Drone/weed, GoPro/sugarbeet, GoPro/weed
units = ['Drone/sugarbeet', 'Drone/weed', 'GoPro/sugarbeet', 'GoPro/weed']
is_weed = [False, True, False, True]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

# ---- (a) Object-scale boxplot (sqrt area, P3 cells) ----
ax = axes[0]
# Build box stats from percentiles: median, IQR box (25-75), whiskers 10-90
# We have sqrt_med, sqrt_iqr, sqrt_p10, sqrt_p90; derive q1,q3 from med & iqr
box_data = []
for u in units:
    s = m[u]
    med = s['sqrt_med']
    iqr = s['sqrt_iqr']
    q1 = med - iqr/2
    q3 = med + iqr/2
    box_data.append({
        'med': med, 'q1': q1, 'q3': q3,
        'whislo': s['sqrt_p10'], 'whishi': s['sqrt_p90'],
        'fliers': [], 'label': u.replace('/', '/\n')
    })

bp = ax.bxp(box_data, showfliers=False, widths=0.55, patch_artist=True,
            medianprops=dict(color='white', linewidth=2.0),
            whiskerprops=dict(color='#555555', linewidth=1.3),
            capprops=dict(color='#555555', linewidth=1.3),
            boxprops=dict(linewidth=0))
for patch, wd in zip(bp['boxes'], is_weed):
    patch.set_facecolor(C_WEED if wd else C_SUGARBEET)
    patch.set_alpha(0.95)

ax.set_ylabel('Object scale  (\u221aarea, P3 cells)')
ax.set_ylim(0, 15)
ax.grid(axis='x', visible=False)
legend_elems = [Patch(facecolor=C_SUGARBEET, label='Sugar beet (qualified)'),
                Patch(facecolor=C_WEED, label='Weed (deficient)')]
ax.legend(handles=legend_elems, loc='upper left', frameon=False)
panel_label(ax, '(a)', x=-0.12, size=14)

# ---- (b) Coefficient of variation ----
ax = axes[1]
sources = ['Drone', 'GoPro']
cv_sb = [m[f'{s}/sugarbeet']['sqrt_cv'] for s in sources]
cv_wd = [m[f'{s}/weed']['sqrt_cv'] for s in sources]
x = np.arange(len(sources))
bw = 0.36
ax.bar(x - bw/2, cv_sb, bw, color=C_SUGARBEET, zorder=3, label='Sugar beet')
ax.bar(x + bw/2, cv_wd, bw, color=C_WEED, zorder=3, label='Weed')
# ratio annotation
for i, s in enumerate(sources):
    ratio = cv_wd[i] / cv_sb[i]
    ax.text(x[i] + bw/2, cv_wd[i] + 0.015, f'{ratio:.2f}\u00d7',
            ha='center', va='bottom', color=C_WEED, fontweight='bold', fontsize=11)
ax.set_xticks(x); ax.set_xticklabels(sources)
ax.set_ylabel('Coefficient of variation')
ax.set_ylim(0, max(cv_wd)*1.25)
ax.grid(axis='x', visible=False)
ax.legend(loc='upper right', frameon=False)
panel_label(ax, '(b)', x=-0.12, size=14)

fig.tight_layout(w_pad=2.5)
save_all(fig, 'Figure12')
print("Figure 12 done")
print("CV ratios:", [f'{cv_wd[i]/cv_sb[i]:.2f}' for i in range(2)])
