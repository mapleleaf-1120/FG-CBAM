#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Determine FG-CBAM kernel parameters from the paper's kernel-design rationale.
================================================================
Design logic (extracted from Sections 2.4.2 + 2.4.5 of the paper):
  Logic 1  Anchor the module's target receptive field (RF) to CBAM's 7x7
           (to avoid RF degradation).
  Logic 2  detail = 3x3 base + 1xK/Kx1 strip; effective RF = 3 + (K-1) = K+2.
  Logic 3  K is back-solved from "effective RF = target RF": K = RF - 3 + 1 = RF - 2.
           Coverage is used only to VALIDATE that K suits the data scale,
           not to DECIDE K.
  Logic 4  base kernel J = 3 (isotropic LOCAL base, providing a local isotropic
           response only; object extent is covered by the strip kernel K, so J
           does not grow with object scale).
  Logic 5  context = a single 3x3 dilated conv, RF slightly smaller than detail;
           in the paper detail 7x7 / context 5x5 (d=2), ratio RF_ctx/RF_det = 5/7.

Two theoretical conventions when transferring to new data (both "follow the
theory"; the script reports both):
  Convention A  Keep RF=7 fixed (strictly match CBAM's original 7x7)
                -> K is always 5, independent of data. Risk: coverage may be
                   insufficient once objects grow larger.
  Convention B  Scale RF proportionally to object size (match CBAM's RF ratio
                relative to the object)
                paper RF/median object = 7/3.8 ~ 1.84
                new RF = 1.84 x new median object -> K = RF - 2
                -> RF scales with object size, a natural extension of the
                   receptive-field rationale.

Output: for both conventions, K/J/d, effective RF, coverage validation, and
        parameter count vs CBAM (98).

Usage: edit CONFIG, then  python kernel_analysis.py
"""

import os
import re
import statistics
from collections import defaultdict

# ============================================================
# CONFIG
# ============================================================
LBL_DIR = r"/path/to/PaimioSB2023/labels_clean"
IMG_W, IMG_H = 1280, 1280
IMGSZ = 640          # training input size (letterbox target side length)
STRIDE = 8           # P3

PATCH_RE = re.compile(r"^([A-Za-z]+)(\d+)(?:_[a-z])?_(\d+)_(\d+)$")
PREFIX_TO_SOURCE = {"G": "GoPro", "P": "Drone"}

# the paper's two "theoretical anchors" (used for the proportional scaling in convention B)
PAPER_RF = 7.0            # paper's detail effective RF
PAPER_MEDIAN = 3.65       # paper's maize-seedling P3 median (mean of width 3.8 / height 3.5 ~ 3.65)
PAPER_CTX_RATIO = 5.0/7.0 # context/detail RF ratio

BASE_J = 3               # isotropic local base, fixed at 3x3 (see Logic 4)

# ============================================================
def collect():
    scale = IMGSZ / max(IMG_W, IMG_H)
    W, H = [], []
    per_src = defaultdict(lambda: {"w": [], "h": []})
    for f in os.listdir(LBL_DIR):
        if not f.endswith(".txt") or f in ("labels.txt", "classes.txt"):
            continue
        m = PATCH_RE.match(f[:-4])
        if not m:
            continue
        src = PREFIX_TO_SOURCE.get(m.group(1))
        try:
            with open(os.path.join(LBL_DIR, f)) as fh:
                for line in fh:
                    p = line.split()
                    if len(p) < 5:
                        continue
                    wpx = float(p[3]) * IMG_W
                    hpx = float(p[4]) * IMG_H
                    if wpx < 1 or hpx < 1:
                        continue
                    w = wpx * scale / STRIDE
                    h = hpx * scale / STRIDE
                    W.append(w); H.append(h)
                    if src:
                        per_src[src]["w"].append(w); per_src[src]["h"].append(h)
        except (ValueError, FileNotFoundError):
            pass
    return W, H, per_src, scale

def cover(sorted_vals, K):
    return sum(1 for v in sorted_vals if v <= K) / len(sorted_vals) * 100

def odd(x):
    """round to the nearest odd integer"""
    r = int(round(x))
    return r if r % 2 == 1 else r + 1

def detail_params(J, K):   # depthwise, 2 channels: JxJ + 1xK + Kx1
    return (J*J + 2*K) * 2
def ctx_params():
    return (3*3) * 2

def report_kind(name, K, J, d):
    rf_det = J + (K - 1)
    rf_ctx = 1 + 2*d
    pd = detail_params(J, K)
    pc = ctx_params()
    tot = pd + pc
    print(f"\n  [{name}]")
    print(f"    base square kernel JxJ  = {J}x{J}")
    print(f"    strip kernel 1xK / Kx1  = 1x{K} / {K}x1")
    print(f"    context dilation d      = {d}  (3x3 dilated, RF {rf_ctx}x{rf_ctx})")
    print(f"    detail effective RF     = J+(K-1) = {rf_det}x{rf_det}")
    print(f"    params: detail {pd} + context {pc} = {tot}   (CBAM=98, {'fewer' if tot<98 else 'more'} by {abs(100-round(100*tot/98))}%)")
    return tot

def main():
    W, H, per_src, scale = collect()
    W.sort(); H.sort()
    alld = sorted(W + H)
    med_w = statistics.median(W)
    med_h = statistics.median(H)
    med = (med_w + med_h) / 2

    print("=" * 64)
    print(f"valid boxes {len(W)}  |  letterbox scale {scale:.3f}  |  P3 stride {STRIDE}")
    print("=" * 64)
    print(f"P3 object scale (cells):  width median {med_w:.2f}  height median {med_h:.2f}  combined {med:.2f}")
    for src in sorted(per_src):
        w = per_src[src]["w"]; h = per_src[src]["h"]
        print(f"    {src}: width median {statistics.median(w):.2f}  height median {statistics.median(h):.2f}")

    print("\n" + "=" * 64)
    print("Paper logic: K back-solved from the RF anchor; coverage is validation only")
    print("=" * 64)

    # ---- Convention A: keep RF=7 ----
    K_A = odd(PAPER_RF - BASE_J + 1)     # = 7-3+1 = 5
    rf_det_A = BASE_J + (K_A - 1)
    d_A = max(1, round(((rf_det_A * PAPER_CTX_RATIO) - 1) / 2))
    print("\nConvention A: strictly match CBAM's original 7x7 (RF fixed = 7, data-independent)")
    print(f"    K = RF - J + 1 = {PAPER_RF:.0f} - {BASE_J} + 1 = {K_A}")
    print(f"    coverage check: K={K_A} covers width {cover(W,K_A):.0f}% / height {cover(H,K_A):.0f}%")
    if cover(alld, K_A) < 60:
        print(f"    [!] coverage only {cover(alld,K_A):.0f}% -- objects are clearly larger than in the paper; RF=7 is small, consider Convention B")
    report_kind("Convention A result", K_A, BASE_J, d_A)

    # ---- Convention B: scale RF proportionally to object size ----
    ratio = PAPER_RF / PAPER_MEDIAN                 # ~1.92
    RF_B = ratio * med                              # new RF
    K_B = odd(RF_B - BASE_J + 1)
    rf_det_B = BASE_J + (K_B - 1)
    d_B = max(1, round(((rf_det_B * PAPER_CTX_RATIO) - 1) / 2))
    print("\n" + "-" * 64)
    print("Convention B: scale RF proportionally to object size (match CBAM's RF-to-object ratio)")
    print(f"    paper ratio RF/median = {PAPER_RF:.0f}/{PAPER_MEDIAN:.2f} = {ratio:.2f}")
    print(f"    new RF = {ratio:.2f} x {med:.2f} = {RF_B:.1f}")
    print(f"    K = RF - J + 1 = {RF_B:.1f} - {BASE_J} + 1 ~ {K_B}")
    print(f"    coverage check: K={K_B} covers width {cover(W,K_B):.0f}% / height {cover(H,K_B):.0f}%")
    report_kind("Convention B result", K_B, BASE_J, d_B)

    # ---- full coverage table (for your own judgement) ----
    print("\n" + "=" * 64)
    print("Full coverage table (reference): fraction of object width/height covered by each K")
    print(f"  {'K':>3}{'width%':>8}{'height%':>9}{'comb%':>8}   paper K=5 on maize seedlings ~85/89%")
    for K in [3,5,7,9,11,13]:
        print(f"  {K:>3}{cover(W,K):>7.0f}%{cover(H,K):>8.0f}%{cover(alld,K):>7.0f}%")

    print("\n" + "=" * 64)
    print("Notes:")
    print("  - Both conventions 'follow the RF theory'; they differ only in whether RF scales with object size.")
    print("  - Objects larger than in the paper -> Convention A (RF=7) under-covers; Convention B scales proportionally and fits the theory better.")
    print("  - J=3 is the isotropic local base; object extent is carried by the strip kernel K, so J does not grow.")
    print("  - Once chosen, the paper argues via 'RF matching + proportional scaling', which is self-consistent and does not require copying the original values.")
    print("=" * 64)

if __name__ == "__main__":
    main()
