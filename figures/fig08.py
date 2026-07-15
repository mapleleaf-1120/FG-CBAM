import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import *
import dataio as D

df = D.seed_df()

def defic_sf(model):
    return D.deficient_shortfall_stats(df, model)[:2]
def defic_map(model):
    return D.deficient_metric_stats(df, model, 'mAP50_95')

# Incremental: baseline -> +CBAM -> +Dual-Branch -> +gamma Residual
# +Dual-Branch (no residual) = fgcbam_no_residual ; +gamma = fgcbam (full)
inc_models = ['baseline','cbam','fgcbam_no_residual','fgcbam']
inc_labels = ['Baseline','+CBAM','+Dual-Branch','+\u03b3 Residual']
inc_colors = C_STACK

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# ---- (a) Incremental stacking: shortfall (bars) ----
ax = axes[0,0]
x = np.arange(len(inc_models))
means = [defic_sf(m)[0] for m in inc_models]
sds   = [defic_sf(m)[1] for m in inc_models]
ax.bar(x, means, yerr=sds, color=inc_colors, width=0.62, zorder=3,
       error_kw=dict(ecolor='#333', capsize=4, lw=1.2))
ax.set_xticks(x); ax.set_xticklabels(inc_labels, rotation=15)
ax.set_ylabel('Shortfall sum')
ax.set_title('Incremental stacking: shortfall')
ax.grid(axis='x', visible=False)
panel_label(ax, '(a)', x=-0.14, size=14)

# ---- (b) Incremental stacking: mAP (line) ----
ax = axes[0,1]
mmeans = [defic_map(m)[0] for m in inc_models]
msds   = [defic_map(m)[1] for m in inc_models]
ax.errorbar(x, mmeans, yerr=msds, fmt='o-', color=C_CBAM, ms=10, lw=2, capsize=4,
            elinewidth=1.4, zorder=4)
ax.set_xticks(x); ax.set_xticklabels(inc_labels, rotation=15)
ax.set_ylabel('mAP@50\u201395')
ax.set_title('Incremental stacking: mAP')
ax.grid(axis='x', visible=False)
panel_label(ax, '(b)', x=-0.14, size=14)

# ---- (c) Leave-one-out shortfall (bars) ----
ax = axes[1,0]
loo_models = ['fgcbam','fgcbam_no_detail','fgcbam_no_context']
loo_labels = ['Full','\u2212 Detail','\u2212 Context']
loo_colors = [C_FGCBAM, C_DETAIL, C_CONTEXT]
xl = np.arange(len(loo_models))
lm = [defic_sf(m)[0] for m in loo_models]
ls = [defic_sf(m)[1] for m in loo_models]
ax.bar(xl, lm, yerr=ls, color=loo_colors, width=0.60, zorder=3,
       error_kw=dict(ecolor='#333', capsize=4, lw=1.2))
cbam_sf = defic_sf('cbam')[0]
ax.axhline(cbam_sf, color='#555', ls='--', lw=1.4, zorder=4)
ax.text(len(loo_models)-0.55, cbam_sf+0.004, 'CBAM', fontsize=9.5, color='#555', ha='left')
ax.set_xticks(xl); ax.set_xticklabels(loo_labels)
ax.set_ylabel('Shortfall sum')
ax.set_title('Leave-one-out')
ax.grid(axis='x', visible=False)
panel_label(ax, '(c)', x=-0.14, size=14)

# ---- (d) Seed-wise stability (lines per seed) ----
ax = axes[1,1]
stab_models = ['fgcbam','fgcbam_no_detail','fgcbam_no_context']
stab_labels = ['Full','\u2212 Detail','\u2212 Context']
stab_colors = [C_FGCBAM, C_DETAIL, C_CONTEXT]
seeds = [0,1,2]
for m, lab, col in zip(stab_models, stab_labels, stab_colors):
    # per-seed deficient shortfall (sum over 2 weed units)
    _, _, per_seed = D.deficient_shortfall_stats(df, m)
    ax.plot(seeds, [per_seed.loc[s] for s in seeds], 'o-', color=col, ms=9, lw=2,
            label=lab, zorder=4)
ax.set_xticks(seeds); ax.set_xticklabels([f'seed {s}' for s in seeds])
ax.set_ylabel('Deficient shortfall')
ax.set_title('Seed-wise stability')
ax.legend(loc='upper left', frameon=False)
ax.grid(axis='x', visible=False)
panel_label(ax, '(d)', x=-0.14, size=14)

fig.tight_layout(h_pad=3, w_pad=3)
save_all(fig, 'Figure8')

# print incremental reductions to verify against paper (6.6, 7.4, 5.7%)
print("Figure 8 done")
for i in range(1,len(inc_models)):
    red = (means[i-1]-means[i])/means[i-1]*100
    print(f"  {inc_labels[i-1]}->{inc_labels[i]}: {red:.1f}%")
