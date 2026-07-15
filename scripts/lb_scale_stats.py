#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lincoln Beet object-scale statistics (run locally).
==========================================
Usage:
    python lb_scale_stats.py "/path/to/lincoln_beet"
or set DATA_DIR below and run directly.

Output:
    1) MS COCO three-bucket composition (small/medium/large fractions) under two conventions:
       (A) raw pixel domain (using each image's true width/height)
       (B) letterbox-to-imgsz=640 pixel domain (matches the training input and
           is comparable with the main dataset, Section 2.2)
    2) sqrt(area): median / quartiles / 90th percentile (both conventions)
    3) total instance count, split by class (0=sugar beet, 1=weed)
    4) width/height median on the P3 feature map (stride 8, letterbox domain;
       corresponds to Supplementary Section S2)

Dependencies: standard library + Pillow (to read image sizes). Without Pillow:
pip install pillow. If all images share one size (LB nominally 1920x1080), the
script skips per-image reads and uses the nominal size for speed.
"""
import os, sys, glob, statistics as st

# ============ CONFIG ============
DATA_DIR = r"/path/to/lincoln_beet"
IMGSZ = 640            # training input long side (letterbox target)
P3_STRIDE = 8          # P3 downsample
NOMINAL_W, NOMINAL_H = 1920, 1080   # LB nominal resolution; per-image reads override this
COCO_SMALL = 32**2     # <32^2  small
COCO_LARGE = 96**2     # >=96^2 large ; medium in between
CLASS_NAMES = {0: "sugar beet", 1: "weed"}
# ================================

if len(sys.argv) > 1:
    DATA_DIR = sys.argv[1]

try:
    from PIL import Image
    HAVE_PIL = True
except Exception:
    HAVE_PIL = False
    print("[warn] Pillow not installed; assuming all images are the nominal size %dx%d. Install Pillow for per-image reads: pip install pillow" % (NOMINAL_W, NOMINAL_H))


def img_size(png_path):
    """Return (w,h). Fall back to nominal size if Pillow is missing or the read fails."""
    if HAVE_PIL:
        try:
            with Image.open(png_path) as im:
                return im.size  # (w,h)
        except Exception:
            pass
    return (NOMINAL_W, NOMINAL_H)


def letterbox_scale(w, h, imgsz=IMGSZ):
    """Ultralytics letterbox: scale the long side to imgsz, preserving aspect ratio. Returns scale r."""
    return min(imgsz / w, imgsz / h)


def coco_bucket(area_px):
    if area_px < COCO_SMALL:
        return "small"
    elif area_px >= COCO_LARGE:
        return "large"
    return "medium"


def main():
    txts = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    if not txts:
        print("[error] no .txt labels found in:", DATA_DIR)
        sys.exit(1)
    print("label files:", len(txts))

    n_box = 0
    per_class = {0: 0, 1: 0}
    # collect sqrt(area) in the raw-pixel domain and the letterbox domain
    sqrt_orig, sqrt_lb = [], []
    bucket_orig = {"small": 0, "medium": 0, "large": 0}
    bucket_lb = {"small": 0, "medium": 0, "large": 0}
    # P3 cell width/height (letterbox domain / stride)
    p3_w, p3_h = [], []

    n_files_missing_img = 0
    for t in txts:
        stem = os.path.splitext(os.path.basename(t))[0]
        png = os.path.join(DATA_DIR, stem + ".png")
        if not os.path.exists(png):
            # try .jpg
            alt = os.path.join(DATA_DIR, stem + ".jpg")
            png = alt if os.path.exists(alt) else png
        if os.path.exists(png):
            W, H = img_size(png)
        else:
            W, H = NOMINAL_W, NOMINAL_H
            n_files_missing_img += 1
        r = letterbox_scale(W, H)

        try:
            with open(t, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except Exception as e:
            print("[skip] cannot read label file:", t, "(", e, ")")
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
                _, _, ww, hh = map(float, parts[1:5])  # normalized w,h
            except ValueError:
                continue  # skip non-numeric lines (headers/dirty rows)
            if ww <= 0 or hh <= 0:
                continue
            # raw pixel domain
            w_px, h_px = ww * W, hh * H
            a_orig = w_px * h_px
            # letterbox domain
            w_lb, h_lb = w_px * r, h_px * r
            a_lb = w_lb * h_lb

            n_box += 1
            per_class[cls] = per_class.get(cls, 0) + 1
            sqrt_orig.append(a_orig ** 0.5)
            sqrt_lb.append(a_lb ** 0.5)
            bucket_orig[coco_bucket(a_orig)] += 1
            bucket_lb[coco_bucket(a_lb)] += 1
            # P3 cells
            p3_w.append(w_lb / P3_STRIDE)
            p3_h.append(h_lb / P3_STRIDE)

    def pct(d, tot):
        return {k: 100.0 * v / tot for k, v in d.items()}

    def q(x, p):
        xs = sorted(x)
        i = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
        return xs[i]

    print("\n================= Lincoln Beet scale statistics =================")
    print("total instances:", n_box)
    print("by class:", {CLASS_NAMES.get(k, k): v for k, v in per_class.items()})
    if n_files_missing_img:
        print("[note] %d labels had no matching image; used nominal size %dx%d as fallback" % (n_files_missing_img, NOMINAL_W, NOMINAL_H))

    print("\n--- Convention A: raw pixel domain (each image's true size) ---")
    po = pct(bucket_orig, n_box)
    print("COCO composition: small %.2f%% | medium %.2f%% | large %.2f%%" % (po["small"], po["medium"], po["large"]))
    print("sqrt(area) px: median %.1f | Q1 %.1f | Q3 %.1f | P90 %.1f"
          % (q(sqrt_orig, .5), q(sqrt_orig, .25), q(sqrt_orig, .75), q(sqrt_orig, .90)))

    print("\n--- Convention B: letterbox to %d (matches training input, comparable to Section 2.2) ---" % IMGSZ)
    pb = pct(bucket_lb, n_box)
    print("COCO composition: small %.2f%% | medium %.2f%% | large %.2f%%" % (pb["small"], pb["medium"], pb["large"]))
    print("sqrt(area) px: median %.1f | Q1 %.1f | Q3 %.1f | P90 %.1f"
          % (q(sqrt_lb, .5), q(sqrt_lb, .25), q(sqrt_lb, .75), q(sqrt_lb, .90)))

    print("\n--- P3 feature map (stride %d, letterbox domain) ---" % P3_STRIDE)
    print("width  median %.2f cell (Q1 %.2f, Q3 %.2f, P90 %.2f)"
          % (q(p3_w, .5), q(p3_w, .25), q(p3_w, .75), q(p3_w, .90)))
    print("height median %.2f cell (Q1 %.2f, Q3 %.2f, P90 %.2f)"
          % (q(p3_h, .5), q(p3_h, .25), q(p3_h, .75), q(p3_h, .90)))
    print("========================================================")
    print("\n[reference] Main dataset (PSB2023) Section 2.2: small <=6.87%, large objects dominate;")
    print("            Supplementary S2: P3 main-dataset median width/height ~ 5.50 / 5.38 cell.")


if __name__ == "__main__":
    main()
