#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PSB2023 object-morphology statistics -- evidence for the "weed has larger
intra-class variance" hypothesis (key support for the Section 4.2 argument).
=========================================================================
What it computes:
  For each of the four units (Drone/GoPro x sugarbeet/weed), per-object:
    - size: sqrt(area) (in P3 cells, i.e. letterbox to 640 then / stride 8)
    - aspect ratio = w/h
    - per-unit: median, IQR, standard deviation, coefficient of variation (CV), P10/P90
  Focus: whether the weed dispersion (IQR / CV / P90-P10) is markedly larger
  than sugarbeet.

Why it matters:
  Section 3.1 already shows that median scale does NOT explain the
  deficient/qualified split. If the weed VARIANCE is markedly larger, this
  supports "weed is an open category with highly variable intra-class shape"
  -> direct quantitative evidence for the Section 4.2 "intrinsic class
  difficulty" argument (and consistent with Section 3.1).

Usage: set DATA_DIR to the PSB2023 label directory (.txt YOLO labels), then:
    python intraclass_variance.py
Output is printed and saved to data/psb_morphology.json (read by figures/dataio.py).
"""
import os, glob, json, math
from pathlib import Path
import statistics as st

# ============ CONFIG ============
DATA_DIR = r"/path/to/PaimioSB2023/labels_clean"   # <- your PSB2023 label directory
PATCH = 1280          # original patch side length
IMGSZ = 640           # training input
P3_STRIDE = 8
# filename prefix -> source
PREFIX = {'P': 'Drone', 'G': 'GoPro'}
CLASS = {0: 'sugarbeet', 1: 'weed'}
# ================================

r_lb = IMGSZ / PATCH          # letterbox scale (1280->640 square, r=0.5)
CELL = P3_STRIDE / r_lb       # px per P3 cell in the original image = 8/0.5 = 16 px


def q(xs, p):
    s = sorted(xs)
    i = min(len(s) - 1, max(0, int(round(p * (len(s) - 1)))))
    return s[i]


def main():
    txts = glob.glob(os.path.join(DATA_DIR, "*.txt"))
    if not txts:
        print("[error] no .txt labels found:", DATA_DIR); return
    print("label files:", len(txts))

    # unit -> list of (sqrt_area_cells, aspect_ratio)
    data = {}
    n_skip = 0
    for t in txts:
        stem = os.path.basename(t)
        src = PREFIX.get(stem[0].upper())
        if src is None:
            n_skip += 1
            continue
        try:
            with open(t, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
        except Exception:
            n_skip += 1
            continue
        for ln in lines:
            p = ln.split()
            if len(p) < 5:
                continue
            try:
                c = int(float(p[0])); _, _, w, h = map(float, p[1:5])
            except ValueError:
                continue
            if w <= 0 or h <= 0:
                continue
            cls = CLASS.get(c)
            if cls is None:
                continue
            # original-image pixels
            w_px, h_px = w * PATCH, h * PATCH
            # P3 cells
            w_c, h_c = w_px / CELL, h_px / CELL
            sq = math.sqrt(w_c * h_c)
            ar = w_c / h_c if h_c > 0 else None
            if ar is None:
                continue
            key = f"{src}/{cls}"
            data.setdefault(key, {'sqrt': [], 'ar': []})
            data[key]['sqrt'].append(sq)
            data[key]['ar'].append(ar)

    print(f"skipped {n_skip} files (unknown prefix or read failure)\n")

    out = {}
    print(f"{'unit':20} {'n':>7} | {'sqrt(area) (P3 cells)':^38} | {'aspect ratio':^28}")
    print(f"{'':20} {'':>7} | {'med':>6} {'IQR':>6} {'SD':>6} {'CV':>6} {'P10-P90':>10} | {'med':>6} {'IQR':>6} {'CV':>6}")
    print("-" * 100)
    for k in sorted(data.keys()):
        s = data[k]['sqrt']; a = data[k]['ar']
        n = len(s)
        med = q(s, .5); iqr = q(s, .75) - q(s, .25)
        sd = st.pstdev(s); cv = sd / st.mean(s)
        p10, p90 = q(s, .10), q(s, .90)
        amed = q(a, .5); aiqr = q(a, .75) - q(a, .25)
        asd = st.pstdev(a); acv = asd / st.mean(a)
        print(f"{k:20} {n:7d} | {med:6.2f} {iqr:6.2f} {sd:6.2f} {cv:6.3f} {p10:4.1f}-{p90:<5.1f} | "
              f"{amed:6.2f} {aiqr:6.2f} {acv:6.3f}")
        out[k] = dict(n=n, sqrt_med=med, sqrt_iqr=iqr, sqrt_sd=sd, sqrt_cv=cv,
                      sqrt_p10=p10, sqrt_p90=p90,
                      ar_med=amed, ar_iqr=aiqr, ar_cv=acv,
                      sqrt_raw=s, ar_raw=a)   # raw values used for distribution plots

    print()
    print("=== Key comparison: weed vs sugarbeet dispersion ===")
    for src in ['Drone', 'GoPro']:
        sb = out.get(f'{src}/sugarbeet'); wd = out.get(f'{src}/weed')
        if not (sb and wd):
            continue
        print(f"\n{src}:")
        print(f"  sqrt(area) CV : sugarbeet {sb['sqrt_cv']:.3f}  vs  weed {wd['sqrt_cv']:.3f}   "
              f"(weed/beet = {wd['sqrt_cv']/sb['sqrt_cv']:.2f}x)")
        print(f"  sqrt(area) IQR: sugarbeet {sb['sqrt_iqr']:.2f}  vs  weed {wd['sqrt_iqr']:.2f}   "
              f"(weed/beet = {wd['sqrt_iqr']/sb['sqrt_iqr']:.2f}x)")
        print(f"  aspect CV     : sugarbeet {sb['ar_cv']:.3f}  vs  weed {wd['ar_cv']:.3f}   "
              f"(weed/beet = {wd['ar_cv']/sb['ar_cv']:.2f}x)")
        print(f"  median scale  : sugarbeet {sb['sqrt_med']:.2f}  vs  weed {wd['sqrt_med']:.2f} cells "
              f"(Section 3.1 notes similar medians; check whether it holds here)")

    # save json (raw values used for distribution plots)
    out_path = Path(__file__).resolve().parent.parent / 'data' / 'psb_morphology.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(out, f)
    print(f"\nwrote {out_path} (includes raw distributions for plotting)")


if __name__ == "__main__":
    main()
