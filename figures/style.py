"""Shared plotting style to match the original FG-CBAM figures.
All figures render at 1000+ dpi with consistent colors, fonts, and layout.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- Global rcParams ----
DPI = 1000

mpl.rcParams.update({
    'figure.dpi': 150,          # working dpi; export dpi set per-save
    'savefig.dpi': DPI,
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11.5,
    'axes.linewidth': 0.9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.color': '#dddddd',
    'grid.linewidth': 0.7,
    'grid.alpha': 0.8,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.bbox': 'tight',
    'svg.fonttype': 'none',     # keep text as text in SVG
    'pdf.fonttype': 42,         # embed TrueType in PDF (editable text)
    'ps.fonttype': 42,
})

# ---- Color palette (matched to the original renders) ----
# Model colors used in Figure 6 / 8 / 10
C_FGCBAM   = '#C0392B'   # red
C_ECA      = '#E1A100'   # amber/gold
C_CBAM     = '#2E6DB4'   # blue
C_CA       = '#159A8C'   # teal
C_BASELINE = '#95A2AD'   # grey
C_SIMAM    = '#8E6FB6'   # purple

MODEL_COLORS = {
    'fgcbam':   C_FGCBAM,
    'FG-CBAM':  C_FGCBAM,
    'eca':      C_ECA,
    'ECA':      C_ECA,
    'cbam':     C_CBAM,
    'CBAM':     C_CBAM,
    'ca':       C_CA,
    'CA':       C_CA,
    'baseline': C_BASELINE,
    'Baseline': C_BASELINE,
    'simam':    C_SIMAM,
    'SimAM':    C_SIMAM,
}

MODEL_LABEL = {
    'baseline': 'Baseline', 'cbam': 'CBAM', 'eca': 'ECA',
    'ca': 'CA', 'simam': 'SimAM', 'fgcbam': 'FG-CBAM',
}

# Three-model attention comparison (Fig 9): baseline / cbam / fgcbam
C_TRIO = {'baseline': C_BASELINE, 'cbam': C_CBAM, 'fgcbam': C_FGCBAM}

# Detail/Context branch colors (Fig 8 leave-one-out reuses these)
C_DETAIL  = '#E1A100'
C_CONTEXT = '#8E6FB6'

# Incremental-stacking blues (Fig 8 a/b) + baseline grey + final red
C_STACK = [C_BASELINE, C_CBAM, '#8FB4DD', C_FGCBAM]

# Small/Medium/Large for COCO composition (Fig 2C)
C_SIZE = {'Small': '#5BA3D0', 'Medium': '#C0392B', 'Large': '#4E9A4E'}

# Two-class colors (Fig 12): sugarbeet grey, weed red
C_SUGARBEET = '#95A2AD'
C_WEED      = '#C0392B'

# Histogram bar + kernel guide lines (Fig 4)
C_HIST     = '#6C8EBF'
C_KERNEL3  = '#4E9A4E'   # 3x3 base kernel (green dashed)
C_KERNEL9  = '#C0392B'   # 1x9/9x1 strip kernel (red dashed)
C_MEDIAN   = '#111111'   # median (black dotted)

# In-distribution vs OOD (Fig 10a): light grey vs model color
C_ID_LIGHT = '#C7CDD3'


def save_all(fig, path_noext):
    """Save a figure as high-res PNG (1000 dpi), plus PDF and SVG vector versions."""
    fig.savefig(path_noext + '.png', dpi=DPI)
    fig.savefig(path_noext + '.pdf')
    fig.savefig(path_noext + '.svg')
    plt.close(fig)


def panel_label(ax, letter, x=-0.14, y=1.06, size=16):
    """Bold panel letter (A, B, C...) at top-left of an axis."""
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=size, fontweight='bold', va='bottom', ha='right')
