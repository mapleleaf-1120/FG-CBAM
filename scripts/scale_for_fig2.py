#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
scale_for_fig2.py
=================
Produces, for Section 2.2 and Figure 2:
  (1) coco_summary_by_unit.csv -- four units x {instance count n, mean area ratio
                                   mean_area_ratio_pct, small_pct, medium_pct, large_pct} [whole dataset]
       -> feeds figure2.py directly (column names are aligned)
  (2) terminal print: scale composition of each subset (train/val/test)
       -> computes the max per-size-class spread across subsets, supporting the
          "no scale bias between subsets" sentence

Usage
-----
  python scale_for_fig2.py --root "/path/to/psb2023_yolo" --csv coco_summary_by_unit.csv

Assumptions
-----------
  labels/{train,val,test}/*.txt, YOLO normalized; images 1280x1280
  source: {split}_with_source.txt if present, else prefix P->Drone, G00->GoPro
  classes: 0=sugarbeet, 1=weed
  COCO: small<32^2, medium in [32^2,96^2), large>=96^2 (pixel area)
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

CLASS_NAMES = {0: "sugarbeet", 1: "weed"}
IMG = 1280
SMALL_TH = 32 * 32
LARGE_TH = 96 * 96
SPLITS = ["train", "val", "test"]
IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def load_source_map(root: Path):
    smap = {}
    for sp in SPLITS:
        f = root / f"{sp}_with_source.txt"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = re.split(r"[,\t ]+", line.strip())
            if len(parts) < 2:
                continue
            path_tok = src_tok = None
            for p in parts:
                if re.fullmatch(r"(?i)(drone|gopro|phonecam|phone)", p):
                    src_tok = p
                elif path_tok is None:
                    path_tok = p
            if path_tok and src_tok:
                stem = Path(path_tok.replace("\\", "/")).stem
                s = src_tok.lower()
                smap[stem] = "Drone" if s == "drone" else ("GoPro" if s == "gopro" else "PhoneCam")
    return smap


def infer(stem):
    if re.match(r"^G00", stem):
        return "GoPro"
    if re.match(r"^P", stem):
        return "Drone"
    return "UNKNOWN"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--csv", type=Path, default=Path("coco_summary_by_unit.csv"))
    args = ap.parse_args()

    labels_root = args.root / "labels"
    if not labels_root.is_dir():
        sys.exit(f"not found: {labels_root}")
    smap = load_source_map(args.root)

    # whole dataset: unit -> [n, sum_area_ratio, small, medium, large]
    U = defaultdict(lambda: [0, 0.0, 0, 0, 0])
    # per subset: (split, size) -> n ; (split) -> total
    S = defaultdict(int)
    Stot = defaultdict(int)

    for split in SPLITS:
        ldir = labels_root / split
        if not ldir.is_dir():
            print(f"[warn] missing {ldir}", file=sys.stderr)
            continue
        for txt in ldir.glob("*.txt"):
            stem = txt.stem
            src = smap.get(stem) or infer(stem)
            for line in txt.read_text(errors="replace").splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                try:
                    cid = int(float(p[0]))
                    w = float(p[3]) * IMG
                    h = float(p[4]) * IMG
                except ValueError:
                    continue
                area = w * h
                if area <= 0:
                    continue
                cname = CLASS_NAMES.get(cid, f"cls{cid}")
                unit = f"{src}-{cname}"
                band = 0 if area < SMALL_TH else (2 if area >= LARGE_TH else 1)

                rec = U[unit]
                rec[0] += 1
                rec[1] += area / (IMG * IMG) * 100.0   # area ratio (%)
                rec[2 + band] += 1

                S[(split, band)] += 1
                Stot[split] += 1

    # ---------- CSV for Figure 2 ----------
    order = ["Drone-sugarbeet", "Drone-weed", "GoPro-sugarbeet", "GoPro-weed"]
    with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["region", "n", "mean_area_ratio_pct",
                    "small_pct", "medium_pct", "large_pct"])
        # note: the column name 'region' is kept to match figure2.py; values are unit names
        for unit in order:
            if unit not in U:
                continue
            n, sar, sm, md, lg = U[unit]
            if n == 0:
                continue
            w.writerow([unit, n, round(sar / n, 4),
                        round(100 * sm / n, 2),
                        round(100 * md / n, 2),
                        round(100 * lg / n, 2)])
    print(f"[ok] wrote {args.csv}  (feeds figure2.py; point read_csv at it, columns aligned)")

    # ---------- print four-unit summary ----------
    print("\n=== Four-unit scale composition (whole dataset) ===")
    print(f"{'unit':<20}{'n':>9}{'areaRatio%':>12}{'small%':>9}{'medium%':>9}{'large%':>9}")
    for unit in order:
        if unit not in U:
            continue
        n, sar, sm, md, lg = U[unit]
        print(f"{unit:<20}{n:>9,}{sar/n:>12.4f}{100*sm/n:>9.2f}"
              f"{100*md/n:>9.2f}{100*lg/n:>9.2f}")

    # ---------- three-subset scale spread ----------
    print("\n=== Three-subset scale composition (supports the 'no scale bias' sentence) ===")
    print(f"{'split':<8}{'small%':>9}{'medium%':>9}{'large%':>9}{'total':>10}")
    comp = {}
    for split in SPLITS:
        t = Stot[split]
        if t == 0:
            continue
        sm = 100 * S[(split, 0)] / t
        md = 100 * S[(split, 1)] / t
        lg = 100 * S[(split, 2)] / t
        comp[split] = (sm, md, lg)
        print(f"{split:<8}{sm:>9.2f}{md:>9.2f}{lg:>9.2f}{t:>10,}")

    if len(comp) == 3:
        for i, name in enumerate(["small", "medium", "large"]):
            vals = [comp[s][i] for s in SPLITS]
            spread = max(vals) - min(vals)
            print(f"  {name:<8} max spread across subsets = {spread:.2f} pp  "
                  f"(min {min(vals):.2f}, max {max(vals):.2f})")
        max_spread = max(max(comp[s][i] for s in SPLITS) - min(comp[s][i] for s in SPLITS)
                         for i in range(3))
        print(f"\n  -> fill in the text: {max_spread:.2f}  "
              f"(i.e. 'each size class varied by no more than {max_spread:.2f} pp between subsets')")


if __name__ == "__main__":
    main()
