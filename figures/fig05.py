import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from style import *
import dataio as D

df = D.seed_df()

# Default rule = map_best. Baseline (circle) and CBAM (square).
pr_base = D.four_unit_PR(df, 'baseline', 'map_best')
pr_cbam = D.four_unit_PR(df, 'cbam', 'map_best')

units = [('Drone','sugarbeet'), ('GoPro','sugarbeet'), ('GoPro','weed'), ('Drone','weed')]
ulabel = {('Drone','sugarbeet'):'Drone/sugarbeet', ('GoPro','sugarbeet'):'GoPro/sugarbeet',
          ('GoPro','weed'):'GoPro/weed', ('Drone','weed'):'Drone/weed'}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6),
                         gridspec_kw={'width_ratios':[1, 1.1]})

# ---- (a) Precision-Recall scatter ----
ax = axes[0]
from matplotlib.patches import Rectangle
ax.set_xlim(0.70, 1.005); ax.set_ylim(0.70, 1.005)
# red deficient zone fills the plot, green qualified rectangle on top-right
ax.add_patch(Rectangle((0.70,0.70),0.305,0.305, color='#FBECEC', zorder=0))
ax.add_patch(Rectangle((0.90,0.90),0.105,0.105, color='#E4F0E4', zorder=1))

# manual label offsets to avoid overlap
label_off = {
    ('Drone','sugarbeet'): (10, 4, 'left'),
    ('GoPro','sugarbeet'): (10, -2, 'left'),
    ('GoPro','weed'):      (-10, 6, 'right'),
    ('Drone','weed'):      (10, -2, 'left'),
}
for (src,cls) in units:
    pb = pr_base[(src,cls)]; pc = pr_cbam[(src,cls)]
    ax.scatter(*pb, s=140, color=C_BASELINE, marker='o', zorder=6, edgecolor='white', linewidth=0.9)
    ax.scatter(*pc, s=125, color=C_CBAM, marker='s', zorder=6, edgecolor='white', linewidth=0.9)
    dx, dy, ha = label_off[(src,cls)]
    anchor = (min(pb[0],pc[0]), max(pb[1],pc[1])) if ha=='right' else (max(pb[0],pc[0]), (pb[1]+pc[1])/2)
    ax.annotate(ulabel[(src,cls)], anchor,
                xytext=(dx,dy), textcoords='offset points', fontsize=9.5,
                va='center', ha=ha, zorder=7)

ax.axhline(0.90, color='#E6A100', ls='--', lw=1.6, zorder=3)
ax.axvline(0.90, color='#E6A100', ls='--', lw=1.6, zorder=3)
ax.set_xlabel('Precision (3-seed mean)')
ax.set_ylabel('Recall (3-seed mean)')
ax.text(0.908, 1.0, 'Qualified\n(P \u2265 0.90 and R \u2265 0.90)', color='#3A7A3A',
        fontsize=8.5, va='top', ha='left', zorder=7)
ax.text(0.715, 0.704, 'Deficient zone (P < 0.90 or R < 0.90)', color='#B03030',
        fontsize=8.5, va='bottom', ha='left', zorder=7)
leg = [Line2D([0],[0], marker='o', color='w', markerfacecolor=C_BASELINE, markersize=11, label='YOLOv8x baseline'),
       Line2D([0],[0], marker='s', color='w', markerfacecolor=C_CBAM, markersize=10, label='YOLOv8x + CBAM')]
ax.legend(handles=leg, loc='lower right', frameon=False)
panel_label(ax, '(a)', x=-0.14, size=14)

# ---- (b) Grouped precision & recall by unit ----
ax = axes[1]
# order top->bottom: GoPro/sugarbeet, Drone/sugarbeet, GoPro/weed, Drone/weed
order = [('GoPro','sugarbeet'), ('Drone','sugarbeet'), ('GoPro','weed'), ('Drone','weed')]
y = np.arange(len(order))[::-1]
bh = 0.19
for i,(src,cls) in enumerate(order):
    pb = pr_base[(src,cls)]; pc = pr_cbam[(src,cls)]
    yy = y[i]
    ax.barh(yy+1.5*bh, pb[0], bh, color='#7F8A94', zorder=3, label='Baseline P' if i==0 else None)
    ax.barh(yy+0.5*bh, pb[1], bh, color='#B8C0C7', zorder=3, label='Baseline R' if i==0 else None)
    ax.barh(yy-0.5*bh, pc[0], bh, color=C_CBAM, zorder=3, label='CBAM P' if i==0 else None)
    ax.barh(yy-1.5*bh, pc[1], bh, color='#7EA6D4', zorder=3, label='CBAM R' if i==0 else None)

ax.axvline(0.90, color='#333333', ls='--', lw=1.4, zorder=4)
ax.set_yticks(y)
lbls = [ulabel[o] for o in order]
ax.set_yticklabels(lbls)
# bold the two weed (deficient) labels
for tick, o in zip(ax.get_yticklabels(), order):
    if o[1]=='weed':
        tick.set_color(C_FGCBAM); tick.set_fontweight('bold')
ax.set_xlim(0.70, 1.0)
ax.set_xlabel('Score')
ax.text(0.905, y[0]+2.4*bh, '0.90', fontsize=9, color='#333333')
ax.grid(axis='y', visible=False)
ax.legend(loc='lower center', bbox_to_anchor=(0.5,-0.20), ncol=4, frameon=False, fontsize=9)
panel_label(ax, '(b)', x=-0.02, size=14)

fig.tight_layout(w_pad=2.5)
save_all(fig, 'Figure5')
print("Figure 5 done")
