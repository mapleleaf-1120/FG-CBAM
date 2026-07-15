import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
import dataio as D

df = D.seed_df()
models = ['baseline','cbam','eca','ca','simam','fgcbam']

# Compute deficient-scope stats
sf = {}   # shortfall mean/sd
P = {}; R = {}; mAP = {}
for m in models:
    mean, sd, _ = D.deficient_shortfall_stats(df, m)
    sf[m] = (mean, sd)
    P[m] = D.deficient_metric_stats(df, m, 'P')
    R[m] = D.deficient_metric_stats(df, m, 'R')
    mAP[m] = D.deficient_metric_stats(df, m, 'mAP50_95')

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# ---- (a) Shortfall sum (horizontal bars, sorted ascending = best on top) ----
ax = axes[0,0]
order_a = sorted(models, key=lambda m: sf[m][0])  # ascending
order_a = order_a[::-1]  # so lowest ends at top in barh
y = np.arange(len(order_a))
for i, m in enumerate(order_a):
    ax.barh(y[i], sf[m][0], xerr=sf[m][1], color=MODEL_COLORS[m], height=0.62, zorder=3,
            error_kw=dict(ecolor='#333', capsize=3, lw=1.1))
ax.set_yticks(y); ax.set_yticklabels([MODEL_LABEL[m] for m in order_a])
ax.set_xlabel('Shortfall sum  (lower is better)')
ax.set_title('Deficient-unit shortfall sum')
ax.grid(axis='y', visible=False)
ax.set_xlim(0, max(sf[m][0]+sf[m][1] for m in models)*1.12)
panel_label(ax, '(a)', x=-0.16, size=14)

# ---- (b) Precision & Recall points with error bars ----
ax = axes[0,1]
order_b = sorted(models, key=lambda m: sf[m][0])  # best (lowest sf) first
x = np.arange(len(order_b))
for i, m in enumerate(order_b):
    ax.errorbar(x[i], P[m][0], yerr=P[m][1], fmt='o', color=C_CBAM, ms=9, capsize=3,
                zorder=4, label='Precision' if i==0 else None)
    ax.errorbar(x[i], R[m][0], yerr=R[m][1], fmt='s', color=C_FGCBAM, ms=8, capsize=3,
                zorder=4, label='Recall' if i==0 else None)
ax.axhline(0.90, color='#333', ls='--', lw=1.3, zorder=2)
ax.set_ylim(0.795, 0.925)
ax.text(len(order_b)-0.55, 0.9025, '0.90 threshold', ha='right', fontsize=9, color='#333')
ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m] for m in order_b])
ax.set_ylabel('Precision / Recall')
ax.set_title('Deficient-unit precision and recall')
# legend sits in the clear band (points top out ~0.857, line at 0.90)
ax.legend(loc='center left', bbox_to_anchor=(0.02, 0.72), frameon=False, ncol=2,
          handletextpad=0.4, columnspacing=1.2)
ax.grid(axis='x', visible=False)
panel_label(ax, '(b)', x=-0.13, size=14)

# ---- (c) mAP@50-95 points ----
ax = axes[1,0]
order_c = order_b
for i, m in enumerate(order_c):
    ax.errorbar(x[i], mAP[m][0], yerr=mAP[m][1], fmt='o', color=MODEL_COLORS[m], ms=11,
                capsize=4, zorder=4, elinewidth=1.4)
ax.set_xticks(x); ax.set_xticklabels([MODEL_LABEL[m] for m in order_c])
ax.set_ylabel('mAP@50\u201395')
ax.set_title('Deficient-unit localization quality')
ax.grid(axis='x', visible=False)
panel_label(ax, '(c)', x=-0.13, size=14)

# ---- (d) Unit-level shortfall heatmap ----
ax = axes[1,1]
heat_units = [('Drone','weed'), ('GoPro','weed')]
order_d = sorted(models, key=lambda m: sf[m][0])  # best first (left)
mat = np.zeros((2, len(order_d)))
for j, m in enumerate(order_d):
    for i,(src,cls) in enumerate(heat_units):
        mat[i,j] = D.unit_shortfall_by_model(df, m, src, cls)
im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=mat.max()*1.02)
ax.set_xticks(range(len(order_d))); ax.set_xticklabels([MODEL_LABEL[m] for m in order_d])
ax.set_yticks([0,1]); ax.set_yticklabels(['Drone/weed','GoPro/weed'])
ax.set_title('Unit-level shortfall heatmap')
for i in range(2):
    for j in range(len(order_d)):
        val = mat[i,j]
        color = 'white' if val > mat.max()*0.6 else '#333'
        ax.text(j, i, f'{val:.3f}', ha='center', va='center', color=color, fontsize=9)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label('Shortfall')
panel_label(ax, '(d)', x=-0.13, size=14)

fig.tight_layout(h_pad=3, w_pad=3)
save_all(fig, 'Figure6')
print("Figure 6 done")
for m in order_a[::-1]:
    print(f"  {MODEL_LABEL[m]:9} shortfall={sf[m][0]:.4f}  P={P[m][0]:.3f}  R={R[m][0]:.3f}  mAP={mAP[m][0]:.3f}")
