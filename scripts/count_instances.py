#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
count_instances.py
==================
Produces two tables:
  Table 1     : main dataset PSB2023, instance counts + fractions for the four
                units (source x class) x split
                (matches the "unit x split" structure of Table 1 in the paper)
  Table S1-2  : image counts for the same data, source x split (supplementary)
  LB summary  : total beet / weed instances of the external Lincoln Beet set
                (goes in S1.3, not split-wise)

Usage
-----
  # main dataset only
  python count_instances.py --root "/path/to/psb2023_yolo"

  # also count the external set (point at LB's labels dir; YOLO txt)
  python count_instances.py --root "/path/to/psb2023_yolo" ^
                            --lb-labels "/path/to/lincoln_beet/labels"

  # export CSV
  python count_instances.py --root ".../psb2023_yolo" --csv out.csv

Assumptions
-----------
  * PSB2023: labels/{train,val,test}/*.txt, YOLO format "cls cx cy w h"
  * source is read from {split}_with_source.txt first; otherwise inferred from the
    filename prefix P->Drone, G00->GoPro
  * class ids: 0=sugarbeet, 1=weed  (matches data.yaml; swap CLASS_NAMES if reversed)
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

CLASS_NAMES = {0: "sugarbeet", 1: "weed"}
IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
SPLITS = ["train", "val", "test"]


def load_source_map(root: Path):
    """Read {split}_with_source.txt -> {stem: source}. Tolerant of separators/column order."""
    smap = {}
    for sp in SPLITS:
        f = root / f"{sp}_with_source.txt"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"[,\t ]+", line)
            path_tok = src_tok = None
            for p in parts:
                low = p.lower()
                if re.fullmatch(r"(?i)(drone|gopro|phonecam|phone)", p):
                    src_tok = p
                elif any(low.endswith(e.lower()) for e in IMG_EXTS) or "/" in p or "\\" in p or p:
                    if path_tok is None:
                        path_tok = p
            if path_tok and src_tok:
                stem = Path(path_tok.replace("\\", "/")).stem
                s = src_tok.lower()
                smap[stem] = "Drone" if s == "drone" else ("GoPro" if s == "gopro" else "PhoneCam")
    return smap


def infer_source(stem: str) -> str:
    if re.match(r"^G00", stem):
        return "GoPro"
    if re.match(r"^P", stem):
        return "Drone"
    return "UNKNOWN"


def count_labels(txt: Path):
    """Return {class_id: n}."""
    out = defaultdict(int)
    for line in txt.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            out[int(float(parts[0]))] += 1
        except ValueError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--lb-labels", type=Path, default=None,
                    help="Lincoln Beet YOLO txt directory (optional)")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    labels_root = args.root / "labels"
    if not labels_root.is_dir():
        sys.exit(f"not found: {labels_root}")

    source_map = load_source_map(args.root)
    print(f"[info] source_map entries: {len(source_map)}", file=sys.stderr)

    # inst[(source, class)][split] = n
    inst = defaultdict(lambda: defaultdict(int))
    # imgs[source][split] = n
    imgs = defaultdict(lambda: defaultdict(int))
    n_map = n_prefix = n_unknown = 0

    for split in SPLITS:
        ldir = labels_root / split
        if not ldir.is_dir():
            print(f"[warn] missing {ldir}, skipping", file=sys.stderr)
            continue
        for txt in ldir.glob("*.txt"):
            stem = txt.stem
            src = source_map.get(stem)
            if src:
                n_map += 1
            else:
                src = infer_source(stem)
                if src == "UNKNOWN":
                    n_unknown += 1
                else:
                    n_prefix += 1
            imgs[src][split] += 1
            for cid, n in count_labels(txt).items():
                cname = CLASS_NAMES.get(cid, f"cls{cid}")
                inst[(src, cname)][split] += n

    print(f"[info] source resolution: {n_map} from with_source.txt, {n_prefix} from prefix, "
          f"{n_unknown} unknown\n", file=sys.stderr)

    sources = sorted({k[0] for k in inst})
    classes = ["sugarbeet", "weed"]

    # ---------- Table 1: four units x split instance counts ----------
    print("=" * 92)
    print("Table 1.  PSB2023 instance distribution across the four units (source x class)")
    print("=" * 92)
    hdr = (f"{'Unit':<20}{'Train':>10}{'Val':>10}{'Test':>10}{'Total':>10}"
           f"{'Train%':>9}{'Val%':>8}{'Test%':>8}")
    print(hdr)
    print("-" * 92)

    col_tot = defaultdict(int)
    grand = 0
    rows_csv = []
    for src in sources:
        for cls in classes:
            d = inst.get((src, cls))
            if not d:
                continue
            tr, va, te = d["train"], d["val"], d["test"]
            tot = tr + va + te
            if tot == 0:
                continue
            for k, v in (("train", tr), ("val", va), ("test", te), ("total", tot)):
                col_tot[k] += v
            grand += tot
            print(f"{src+'-'+cls:<20}{tr:>10,}{va:>10,}{te:>10,}{tot:>10,}"
                  f"{100*tr/tot:>8.2f}{100*va/tot:>8.2f}{100*te/tot:>8.2f}")
            rows_csv.append([f"{src}-{cls}", tr, va, te, tot])

    print("-" * 92)
    T = col_tot["total"]
    print(f"{'Total':<20}{col_tot['train']:>10,}{col_tot['val']:>10,}"
          f"{col_tot['test']:>10,}{T:>10,}"
          f"{100*col_tot['train']/T:>8.2f}{100*col_tot['val']/T:>8.2f}"
          f"{100*col_tot['test']/T:>8.2f}")
    rows_csv.append(["Total", col_tot['train'], col_tot['val'], col_tot['test'], T])

    # ---------- Table S1-2: source x split image counts ----------
    print("\n" + "=" * 60)
    print("Table S1-2.  PSB2023 image (patch) counts: source x split")
    print("=" * 60)
    print(f"{'Source':<12}{'Train':>10}{'Val':>10}{'Test':>10}{'Total':>10}")
    print("-" * 60)
    for src in sources:
        tr, va, te = imgs[src]["train"], imgs[src]["val"], imgs[src]["test"]
        tot = tr + va + te
        print(f"{src:<12}{tr:>10,}{va:>10,}{te:>10,}{tot:>10,}")
    all_tr = sum(imgs[s]["train"] for s in sources)
    all_va = sum(imgs[s]["val"] for s in sources)
    all_te = sum(imgs[s]["test"] for s in sources)
    print("-" * 60)
    print(f"{'Total':<12}{all_tr:>10,}{all_va:>10,}{all_te:>10,}"
          f"{all_tr+all_va+all_te:>10,}")

    # ---------- LB summary ----------
    if args.lb_labels:
        if not args.lb_labels.is_dir():
            print(f"\n[warn] LB directory not found: {args.lb_labels}", file=sys.stderr)
        else:
            lb = defaultdict(int)
            n_files = n_empty = 0
            for txt in args.lb_labels.rglob("*.txt"):
                if txt.name.lower() in {"classes.txt", "labels.txt"}:
                    continue
                n_files += 1
                c = count_labels(txt)
                if not c:
                    n_empty += 1
                for cid, n in c.items():
                    lb[CLASS_NAMES.get(cid, f"cls{cid}")] += n
            print("\n" + "=" * 60)
            print("Lincoln Beet (external set) total instances -- for S1.3, not split-wise")
            print("=" * 60)
            print(f"  label files: {n_files}  (empty files: {n_empty})")
            print(f"  sugarbeet : {lb.get('sugarbeet', 0):,}")
            print(f"  weed      : {lb.get('weed', 0):,}")
            print(f"  total     : {lb.get('sugarbeet',0)+lb.get('weed',0):,}")
            print("  * cross-check with the GitHub README's reported 16,399 beet / 22,847 weed")

    # ---------- CSV ----------
    if args.csv:
        import csv
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Unit", "Train", "Val", "Test", "Total"])
            w.writerows(rows_csv)
        print(f"\n[info] Table 1 written to {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
