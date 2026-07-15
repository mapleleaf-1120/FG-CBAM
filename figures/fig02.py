import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from style import *
import dataio as D

df = D.coco()
# Order by instance count descending (as in original)
df = df.sort_values('n', ascending=False).reset_index(drop=True)

# Nice display labels
def disp(r):
    return r.replace('-sugarbeet', '-sugarbeet').replace('-weed', '-weed')
labels = [r.replace('sugarbeet','sugarbeet') for r in df['region']]
# For y-axis we want top = highest count; barh plots bottom-up so reverse
ylabels = labels[::-1]

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))

# ---- (A) Object count per unit ----
ax = axes[0]
y = np.arange(len(df))
vals = df['n'].values[::-1]
ax.barh(y, vals, color=C_CBAM, height=0.62, zorder=3)
ax.set_yticks(y); ax.set_yticklabels(ylabels)
ax.set_xlabel('Number of objects')
ax.set_title('Object count per unit')
ax.set_xlim(0, max(vals)*1.18)
for yi, v in zip(y, vals):
    ax.text(v + max(vals)*0.015, yi, f'{v:,}', va='center', ha='left', fontsize=9.5)
ax.grid(axis='y', visible=False)
panel_label(ax, '(a)', x=-0.30, size=14)

# ---- (B) Mean object area ratio per unit ----
ax = axes[1]
vals = df['mean_area_ratio_pct'].values[::-1]
ax.barh(y, vals, color=C_CBAM, height=0.62, zorder=3)
ax.set_yticks(y); ax.set_yticklabels(ylabels)
ax.set_xlabel('Mean bbox area ratio (%)')
ax.set_title('Mean object area ratio per unit')
ax.set_xlim(0, max(vals)*1.20)
for yi, v in zip(y, vals):
    ax.text(v + max(vals)*0.02, yi, f'{v:.2f}', va='center', ha='left', fontsize=9.5)
ax.grid(axis='y', visible=False)
panel_label(ax, '(b)', x=-0.30, size=14)

# ---- (C) Strict COCO size-class composition ----
ax = axes[2]
small = df['small_pct'].values[::-1]
med   = df['medium_pct'].values[::-1]
large = df['large_pct'].values[::-1]
ax.barh(y, small, color=C_SIZE['Small'], height=0.62, zorder=3, label='Small')
ax.barh(y, med, left=small, color=C_SIZE['Medium'], height=0.62, zorder=3, label='Medium')
ax.barh(y, large, left=small+med, color=C_SIZE['Large'], height=0.62, zorder=3, label='Large')
ax.set_yticks(y); ax.set_yticklabels(ylabels)
ax.set_xlabel('Composition (%)')
ax.set_title('Strict COCO size-class composition')
ax.set_xlim(0, 100)
ax.grid(axis='y', visible=False)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
panel_label(ax, '(c)', x=-0.30, size=14)

fig.tight_layout(w_pad=3.0)
save_all(fig, 'Figure2')
print("Figure 2 done")
