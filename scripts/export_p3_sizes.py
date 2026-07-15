#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
export_p3_sizes.py
==================
Export each GT box's width/height on the P3 feature map (in cells) for the
Figure 4 histograms.

Output: per_box_p3_sizes.csv   two columns w_p3, h_p3
        (also prints the median and the K=9 / K=5 coverage; these should match
         kernel_analysis.py)

Convention identical to kernel_analysis.py:
  P3 cell size = box pixel size x (IMGSZ / max(IMG_W, IMG_H)) / STRIDE
  i.e. letterbox to 640, then divide by the P3 stride of 8.

Usage:
  python export_p3_sizes.py --labels "/path/to/PaimioSB2023/labels_clean"
  # or point at the split labels (same result; scale depends only on the box):
  python export_p3_sizes.py --labels "/path/to/psb2023_yolo" --recursive
"""
import argparse
import csv
import statistics
from pathlib import Path

# ---- consistent with kernel_analysis.py ----
IMG_W, IMG_H = 1280, 1280
IMGSZ = 640      # training input size (letterbox target side length)
STRIDE = 8       # P3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, type=Path,
                    help="label directory (YOLO txt)")
    ap.add_argument("--recursive", action="store_true",
                    help="recurse into subdirs (use for split labels/{train,val,test})")
    ap.add_argument("--out", type=Path, default=Path("per_box_p3_sizes.csv"))
    args = ap.parse_args()

    if not args.labels.is_dir():
        raise SystemExit(f"directory not found: {args.labels}")

    scale = IMGSZ / max(IMG_W, IMG_H)   # 640/1280 = 0.5
    txts = (args.labels.rglob("*.txt") if args.recursive
            else args.labels.glob("*.txt"))

    W, H = [], []
    n_files = 0
    for txt in txts:
        if txt.name.lower() in ("labels.txt", "classes.txt"):
            continue
        n_files += 1
        for line in txt.read_text(errors="replace").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            try:
                wpx = float(p[3]) * IMG_W
                hpx = float(p[4]) * IMG_H
            except ValueError:
                continue
            if wpx < 1 or hpx < 1:          # skip degenerate boxes (matches cleaning)
                continue
            W.append(wpx * scale / STRIDE)
            H.append(hpx * scale / STRIDE)

    if not W:
        raise SystemExit("no boxes read; check the path/format")

    # write CSV
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["w_p3", "h_p3"])
        for a, b in zip(W, H):
            w.writerow([round(a, 5), round(b, 5)])

    # self-check print (should match kernel_analysis.py)
    def cover(vals, K):
        return sum(1 for v in vals if v <= K) / len(vals) * 100
    med_w, med_h = statistics.median(W), statistics.median(H)
    print(f"files {n_files} | boxes {len(W)}")
    print(f"P3 median: width {med_w:.2f}  height {med_h:.2f}  combined {(med_w+med_h)/2:.2f}")
    print(f"K=9 coverage: width {cover(W,9):.0f}% / height {cover(H,9):.0f}%")
    print(f"K=5 coverage: width {cover(W,5):.0f}% / height {cover(H,5):.0f}%")
    print(f"-> should match kernel_analysis: median ~5.50/5.38, K=9 ~83%, K=5 ~44/45%")
    print(f"written: {args.out}  ({len(W)} rows)")


if __name__ == "__main__":
    main()
