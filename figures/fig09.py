import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from style import *
import dataio as D

otr = D.otr()
# Overall rows
def get(group, metric, model):
    row = otr[(otr['Group']==group) & (otr['Metric']==metric)]
    return D.parse_pm(row[model].values[0])

quant = ['bottom-20', 'mean', 'top-20']
metrics = ['bottom-20 OTR', 'mean OTR', 'top-20 OTR']
models = ['baseline','cbam','fgcbam']
mlabels = ['Baseline','CBAM','FG-CBAM']

fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

# ---- (a) OTR bars at 3 quantiles ----
ax = axes[0]
x = np.arange(3)
bw = 0.26
for i, m in enumerate(models):
    means = [get('Overall', met, m)[0] for met in metrics]
    sds   = [get('Overall', met, m)[1] for met in metrics]
    ax.bar(x + (i-1)*bw, means, bw, yerr=sds, color=C_TRIO[m], zorder=3,
           label=mlabels[i], error_kw=dict(ecolor='#333', capsize=3, lw=1.0))
ax.set_xticks(x); ax.set_xticklabels(quant)
ax.set_ylabel('Object attention ratio')
ax.legend(loc='upper left', frameon=False)
ax.grid(axis='x', visible=False)
panel_label(ax, '(a)', x=-0.12, size=14)

# ---- (b) Relative OTR gain of FG-CBAM ----
ax = axes[1]
gains_base = []
gains_cbam = []
for met in metrics:
    fg = get('Overall', met, 'fgcbam')[0]
    bl = get('Overall', met, 'baseline')[0]
    cb = get('Overall', met, 'cbam')[0]
    gains_base.append((fg-bl)/bl*100)
    gains_cbam.append((fg-cb)/cb*100)
ax.plot(x, gains_base, 'o-', color=C_ECA, ms=10, lw=2.2, label='vs Baseline', zorder=4)
ax.plot(x, gains_cbam, 's-', color=C_FGCBAM, ms=9, lw=2.2, label='vs CBAM', zorder=4)
for xi, g in zip(x, gains_base):
    ax.annotate(f'{g:.0f}%', (xi, g), textcoords='offset points', xytext=(0,10),
                ha='center', color=C_ECA, fontsize=10.5, fontweight='bold')
for xi, g in zip(x, gains_cbam):
    ax.annotate(f'{g:.0f}%', (xi, g), textcoords='offset points', xytext=(0,-16),
                ha='center', color=C_FGCBAM, fontsize=10.5, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(quant)
ax.set_ylabel('Relative OTR gain of FG-CBAM (%)')
ax.set_ylim(0, max(gains_base)*1.2)
ax.legend(loc='upper right', frameon=False)
ax.grid(axis='x', visible=False)
panel_label(ax, '(b)', x=-0.12, size=14)

fig.tight_layout(w_pad=2.5)
save_all(fig, 'Figure9')
print("Figure 9 done")
print(f"  bottom-20 gain vs baseline: {gains_base[0]:.0f}% (paper 111%)")
print(f"  top-20 gain vs baseline: {gains_base[2]:.0f}% (paper 43%)")
