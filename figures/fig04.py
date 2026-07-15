import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from style import *
import dataio as D

df = D.p3_sizes()
w = df['w_p3'].values
h = df['h_p3'].values

med_w = np.median(w)
med_h = np.median(h)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))

bins = np.arange(0, 14.25, 0.25)

handles_labels = None
for ax, data, med, xlab, letter in [
    (axes[0], w, med_w, 'Object width on P3 (cells)', None),
    (axes[1], h, med_h, 'Object height on P3 (cells)', None),
]:
    counts, _, _ = ax.hist(data, bins=bins, color=C_HIST, edgecolor='white', linewidth=0.3, zorder=3)
    ax.axvline(3, color=C_KERNEL3, ls='--', lw=2.0, zorder=5,
               label='3\u00d73 base kernel (3 cells)')
    ax.axvline(9, color=C_KERNEL9, ls='--', lw=2.0, zorder=5,
               label='1\u00d79 / 9\u00d71 strip kernel (9 cells)')
    ax.axvline(med, color=C_MEDIAN, ls=':', lw=2.0, zorder=6,
               label=f'median = {med:.1f}')
    ax.set_xlabel(xlab)
    ax.set_ylabel('Count')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, counts.max()*1.06)
    ax.grid(axis='x', visible=False)
    if handles_labels is None:
        handles_labels = ax.get_legend_handles_labels()

# Single shared legend above both subplots, outside the axes.
# Median differs per panel (5.5 vs 5.4), so drop the per-panel median entry from the shared
# legend and instead annotate each median inline near its line.
h_all, l_all = handles_labels
# keep only the two kernel entries in the shared legend
keep = [(hh, ll) for hh, ll in zip(h_all, l_all) if 'kernel' in ll]
fig.legend([k[0] for k in keep], [k[1] for k in keep],
           loc='upper center', bbox_to_anchor=(0.5, 1.06), ncol=2,
           frameon=False, fontsize=10.5)

# annotate median inline on each panel (near top of the dotted line)
for ax, med in [(axes[0], med_w), (axes[1], med_h)]:
    ytop = ax.get_ylim()[1]
    ax.annotate(f'median = {med:.1f}', xy=(med, ytop*0.97),
                xytext=(4, 0), textcoords='offset points',
                fontsize=9.5, color=C_MEDIAN, va='top', ha='left')

fig.tight_layout(w_pad=2.5)
save_all(fig, 'Figure4')
print(f"Figure 4 done (median w={med_w:.2f}, h={med_h:.2f})")
