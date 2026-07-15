import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from style import *
import dataio as D

df = D.seed_df()

# (b) overall mAP: fgcbam (3-head) vs fgcbam_nop5 (2-head)
def overall_map(m):
    sub = df[(df['model']==m) & (df['weight']=='shortfall_best')]
    per_seed = sub.groupby('seed')['mAP50_95'].mean()
    return per_seed.mean()

# (c) deficient shortfall
def defic_sf(m):
    return D.deficient_shortfall_stats(df, m)[0]

map3 = overall_map('fgcbam')
map2 = overall_map('fgcbam_nop5')
sf3 = defic_sf('fgcbam')
sf2 = defic_sf('fgcbam_nop5')

C_THREE = C_ID_LIGHT
C_TWO = C_FGCBAM

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# ---- (a) Complexity & speed (relative to three-head=100%) ----
ax = axes[0]
# From paper: params -21.06% -> 79%, FPS +13.87% -> 114%; latency ~ 1/FPS -> ~88%
cats = ['Params','Latency','FPS']
three = [100, 100, 100]
two = [78.94, 87.83, 113.87]   # 100-21.06, 100/1.1387*100~87.8, 100+13.87
x = np.arange(len(cats))
bw = 0.36
ax.bar(x - bw/2, three, bw, color=C_THREE, zorder=3, label='Three-head')
ax.bar(x + bw/2, two, bw, color=C_TWO, zorder=3, label='Two-head')
ax.axhline(100, color='#999', ls=':', lw=1.2, zorder=2)
for xi, v in zip(x, two):
    ax.annotate(f'{v:.0f}', (xi+bw/2, v), textcoords='offset points', xytext=(0,4),
                ha='center', color=C_TWO, fontsize=10, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(cats)
ax.set_ylabel('Relative to three-head (%)')
ax.set_title('Complexity & speed')
ax.set_ylim(0, 140)
ax.legend(loc='upper left', frameon=False)
ax.grid(axis='x', visible=False)
panel_label(ax, '(a)', x=-0.20, size=14)

# ---- (b) Accuracy (overall mAP) ----
ax = axes[1]
vals = [map3, map2]
ax.bar([0,1], vals, color=[C_THREE, C_TWO], width=0.55, zorder=3)
for xi, v in zip([0,1], vals):
    ax.annotate(f'{v:.3f}', (xi, v), textcoords='offset points', xytext=(0,4),
                ha='center', fontsize=10.5)
ax.set_xticks([0,1]); ax.set_xticklabels(['Three-head','Two-head'])
ax.set_ylabel('Overall mAP@50\u201395')
ax.set_title('Accuracy')
ax.set_ylim(0.70, 0.76)
ax.grid(axis='x', visible=False)
panel_label(ax, '(b)', x=-0.20, size=14)

# ---- (c) Operational metric (deficient shortfall) ----
ax = axes[2]
vals = [sf3, sf2]
ax.bar([0,1], vals, color=[C_THREE, C_TWO], width=0.55, zorder=3)
for xi, v in zip([0,1], vals):
    ax.annotate(f'{v:.3f}', (xi, v), textcoords='offset points', xytext=(0,4),
                ha='center', fontsize=10.5)
ax.set_xticks([0,1]); ax.set_xticklabels(['Three-head','Two-head'])
ax.set_ylabel('Deficient shortfall')
ax.set_title('Operational metric')
ax.set_ylim(0, max(vals)*1.2)
ax.grid(axis='x', visible=False)
panel_label(ax, '(c)', x=-0.20, size=14)

fig.tight_layout(w_pad=3)
save_all(fig, 'Figure11')
print("Figure 11 done")
print(f"  3-head mAP={map3:.3f}, 2-head mAP={map2:.3f} (paper 0.744, 0.740)")
print(f"  3-head sf={sf3:.3f}, 2-head sf={sf2:.3f} (paper 0.243, 0.230)")
