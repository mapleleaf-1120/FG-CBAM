import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

img = mpimg.imread('inputs/fig13_gradcam_strip.png')  # place the Grad-CAM strip here
h, w = img.shape[:2]

# Draw the image edge-to-edge (it already contains the Baseline/CBAM/FG-CBAM titles).
FIG_W = 14.0
FIG_H = FIG_W * h / w
fig = plt.figure(figsize=(FIG_W, FIG_H))
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(img)
ax.axis('off')

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['svg.fonttype'] = 'none'
out = 'out/Figure13'
fig.savefig(out + '.png', dpi=1000, facecolor='white')
fig.savefig(out + '.pdf', facecolor='white')
fig.savefig(out + '.svg', facecolor='white')
plt.close(fig)

im = Image.open(out + '.png')
print(f"Figure 13 done: {im.size[0]}x{im.size[1]} px, {im.info.get('dpi',('?',))[0]:.0f} dpi")
