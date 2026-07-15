import os
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
import numpy as np

# (a) = Drone patch (has beet/weed text labels), (b) = action-camera patch
img_a = mpimg.imread('inputs/fig7_drone_patch.png')   # place the Drone qualitative patch here
img_b = mpimg.imread('inputs/fig7_actioncam_patch.png')  # place the action-camera patch here

ha, wa = img_a.shape[:2]
hb, wb = img_b.shape[:2]

# Figure width in inches; height keeps each strip's aspect ratio.
FIG_W = 14.0
# left margin (in inches) for the (a)/(b) labels
LEFT = 0.42
img_w_in = FIG_W - LEFT
# each strip drawn at the same width -> its height in inches
h_a_in = img_w_in * ha / wa
h_b_in = img_w_in * hb / wb
GAP = 0.10  # small gap between rows (inches)
FIG_H = h_a_in + h_b_in + GAP

fig = plt.figure(figsize=(FIG_W, FIG_H))

# axes for (a): top row
left_frac = LEFT / FIG_W
w_frac = img_w_in / FIG_W
a_h_frac = h_a_in / FIG_H
b_h_frac = h_b_in / FIG_H
gap_frac = GAP / FIG_H

ax_a = fig.add_axes([left_frac, b_h_frac + gap_frac, w_frac, a_h_frac])
ax_a.imshow(img_a)
ax_a.axis('off')

ax_b = fig.add_axes([left_frac, 0.0, w_frac, b_h_frac])
ax_b.imshow(img_b)
ax_b.axis('off')

# (a)/(b) labels at the left of each row, vertically centered, MDPI style: lowercase + parens
lab_x = left_frac * 0.42
fig.text(lab_x, b_h_frac + gap_frac + a_h_frac/2, '(a)',
         fontsize=17, fontweight='bold', va='center', ha='center', family='DejaVu Sans')
fig.text(lab_x, b_h_frac/2, '(b)',
         fontsize=17, fontweight='bold', va='center', ha='center', family='DejaVu Sans')

# Export
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['svg.fonttype'] = 'none'
out = 'Figure7'
fig.savefig(out + '.png', dpi=1000, facecolor='white')
fig.savefig(out + '.pdf', facecolor='white')
fig.savefig(out + '.svg', facecolor='white')
plt.close(fig)

# report
im = Image.open(out + '.png')
print(f"Figure 7 done: {im.size[0]}x{im.size[1]} px, {im.info.get('dpi',('?',))[0]:.0f} dpi")
