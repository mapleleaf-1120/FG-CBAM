#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
PSB2023 two-source split script (prefix-based source assignment) -- final version
================================================================
Confirmed facts:
  - The official annotations cover only two sources: Drone and GoPro (patch labels)
  - PhoneCam has only raw timestamp-named images, not in the label set -> dropped
  - The prefix cleanly separates sources:  G prefix = GoPro,  P prefix = Drone
    (PhoneCam images are not in the labels, so the G/P prefixes cover 100% of the
     18593 annotations with zero omissions)

This script:
  1. Splits into two sources by prefix (G->GoPro, P->Drone), losing no annotation
  2. Recovers the "original image" from each patch name and splits 7:1:2 at the
     ORIGINAL-IMAGE level (prevents inter-patch leakage)
  3. Splits each source independently (so each source has matched val/test distributions)
  4. Emits a standard YOLO directory + data.yaml + source-tagged manifests
  5. Reports bbox counts per (source x class) + object-scale distribution
     (small/medium/large, COCO convention)
     -- directly supports the 4 shortfall diagnostic units + FG-CBAM kernel design

Usage:
  python split_dataset.py
"""

import os
import re
import json
import shutil
import random
from collections import defaultdict

# ============================================================
# CONFIG -- edit before running
# ============================================================
IMAGE_DIR = r"/path/to/PaimioSB2023/images"
LABEL_DIR = r"/path/to/PaimioSB2023/labels_clean"
IMAGE_EXT = ".jpg"
OUTPUT_DIR = r"/path/to/output_split"

SPLIT_RATIO = (0.7, 0.1, 0.2)     # train : val : test (at the original-image level)
SEED = 0
CLASS_NAMES = ["sugarbeet", "weed"]   # id0->sugarbeet, id1->weed (swap if reversed)
USE_SYMLINK = False               # False=copy (safest); True=symlink (saves space)

# prefix -> source  (confirmed: G=GoPro action camera, P=Drone aerial)
PREFIX_TO_SOURCE = {"G": "GoPro", "P": "Drone"}

# image side length (PSB2023 patches are 1280x1280; used to convert normalized YOLO w/h to pixels for size bucketing)
IMG_SIZE = 1280

# COCO scale thresholds (pixel area): small < 32^2, medium in [32^2,96^2), large >= 96^2
SMALL_TH = 32 * 32
LARGE_TH = 96 * 96

# local patch name -> (prefix, id, row, col); handles G#_#_# / P#_#_# / G#_b_#_# / G#_e_#_#
PATCH_RE = re.compile(r"^([A-Za-z]+)(\d+)(?:_[a-z])?_(\d+)_(\d+)$")

# ============================================================
def main():
    random.seed(SEED)

    all_txt = [f for f in os.listdir(LABEL_DIR)
               if f.endswith(".txt") and f != "labels.txt" and not f.startswith("classes")]
    print(f"local label txt: {len(all_txt)}")

    # ---- parse patch -> original image, assign source by prefix ----
    origs, unmatched, unknown_prefix = {}, [], []
    for f in all_txt:
        stem = f[:-4]
        m = PATCH_RE.match(stem)
        if not m:
            unmatched.append(f); continue
        prefix = m.group(1)
        src = PREFIX_TO_SOURCE.get(prefix)
        if src is None:
            unknown_prefix.append(stem); continue
        orig_key = f"{prefix}{m.group(2)}"
        origs.setdefault(orig_key, {"source": src, "patches": []})
        origs[orig_key]["patches"].append(stem)

    if unmatched:
        print(f"  [!] {len(unmatched)} filenames did not match PATCH_RE, e.g.: {unmatched[:5]}")
    if unknown_prefix:
        print(f"  [!] {len(unknown_prefix)} unknown prefixes (not G/P), e.g.: {unknown_prefix[:5]}")

    # ---- group original images by source ----
    src_to_origs = defaultdict(list)
    for k, v in origs.items():
        src_to_origs[v["source"]].append(k)

    print("\n=== Original-image count per source (the split unit) ===")
    total_patch = 0
    for src in sorted(src_to_origs):
        n_o = len(src_to_origs[src])
        n_p = sum(len(origs[k]["patches"]) for k in src_to_origs[src])
        total_patch += n_p
        print(f"  {src:8s}: {n_o:5d} originals / {n_p:6d} patches")
    print(f"  total patches: {total_patch} (should be near 18593; shortfall = unmatched/unknown prefixes)")

    # ---- split each source 7:1:2 at the original-image level ----
    split_assign = {}
    for src, keys in src_to_origs.items():
        keys = sorted(keys); random.shuffle(keys)
        n = len(keys)
        n_tr = int(round(n * SPLIT_RATIO[0]))
        n_va = int(round(n * SPLIT_RATIO[1]))
        parts = {"train": keys[:n_tr], "val": keys[n_tr:n_tr + n_va], "test": keys[n_tr + n_va:]}
        for split_name, ks in parts.items():
            for k in ks:
                for stem in origs[k]["patches"]:
                    split_assign[stem] = (split_name, src)

    # ---- leakage self-check ----
    orig_split, leak = {}, 0
    for stem, (sp, _) in split_assign.items():
        m = PATCH_RE.match(stem); ok = m.group(1) + m.group(2)
        if ok in orig_split and orig_split[ok] != sp:
            leak += 1
        orig_split[ok] = sp
    print(f"\n=== Leakage self-check ===  originals spanning splits: {leak} (must be 0)")

    # ---- build YOLO directories + place files ----
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

    def place(sp_, dp_):
        if os.path.exists(dp_): return True
        if not os.path.exists(sp_): return False
        if USE_SYMLINK: os.symlink(os.path.abspath(sp_), dp_)
        else: shutil.copy2(sp_, dp_)
        return True

    missing_img = 0
    for stem, (split, src) in split_assign.items():
        place(os.path.join(LABEL_DIR, stem + ".txt"),
              os.path.join(OUTPUT_DIR, "labels", split, stem + ".txt"))
        placed = False
        for c in [os.path.join(IMAGE_DIR, stem + IMAGE_EXT),
                  os.path.join(IMAGE_DIR, stem + IMAGE_EXT.upper())]:
            if os.path.exists(c):
                place(c, os.path.join(OUTPUT_DIR, "images", split, os.path.basename(c)))
                placed = True; break
        if not placed:
            missing_img += 1
    if missing_img:
        print(f"  [!] {missing_img} labels had no matching image (check IMAGE_DIR / extension)")

    # ---- data.yaml ----
    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"# PSB2023 two-source detection dataset (prefix split + 7:1:2 by original image, seed={SEED})\n")
        f.write(f"# G=GoPro (ground action camera), P=Drone (aerial); PhoneCam has no labels and is excluded\n")
        f.write(f"path: {os.path.abspath(OUTPUT_DIR)}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n\n")
        f.write(f"nc: {len(CLASS_NAMES)}\nnames:\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"  {i}: {name}\n")

    # ---- manifest (records the exact split for reproducibility) ----
    manifest = {"seed": SEED, "split_ratio": list(SPLIT_RATIO),
                "prefix_to_source": PREFIX_TO_SOURCE, "items": []}
    for stem, (split, src) in sorted(split_assign.items()):
        manifest["items"].append({"stem": stem, "split": split, "source": src})
    with open(os.path.join(OUTPUT_DIR, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    for split in ["train", "val", "test"]:
        with open(os.path.join(OUTPUT_DIR, f"{split}_with_source.txt"), "w", encoding="utf-8") as f:
            for stem, (sp, src) in sorted(split_assign.items()):
                if sp == split:
                    f.write(f"{stem}\t{src}\n")

    # ---- stats: bbox counts per (source x class) + size bucketing ----
    # scale_stat[src][cls] = [small, medium, large]
    scale_stat = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    # split_cls_stat[src][split][cls] = bbox count
    split_cls_stat = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    orig_counted = defaultdict(set)
    patch_counted = defaultdict(int)

    for stem, (split, src) in split_assign.items():
        m = PATCH_RE.match(stem); ok = m.group(1) + m.group(2)
        if ok not in orig_counted[(src, split)]:
            orig_counted[(src, split)].add(ok)
        patch_counted[(src, split)] += 1
        try:
            with open(os.path.join(LABEL_DIR, stem + ".txt")) as fh:
                for line in fh:
                    p = line.split()
                    if len(p) < 5: continue
                    cid = int(p[0])
                    w = float(p[3]) * IMG_SIZE
                    h = float(p[4]) * IMG_SIZE
                    area = w * h
                    cls_name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
                    split_cls_stat[src][split][cls_name] += 1
                    band = 0 if area < SMALL_TH else (2 if area >= LARGE_TH else 1)
                    scale_stat[src][cls_name][band] += 1
        except (FileNotFoundError, ValueError):
            pass

    print("\n=== Split stats (source x split: originals / patches / beet bbox / weed bbox) ===")
    head = f"  {'source':8s}{'split':6s}{'orig':>6s}{'patch':>7s}{'beet':>8s}{'weed':>8s}"
    print(head); print("  " + "-" * (len(head) - 2))
    for src in sorted(split_cls_stat):
        for split in ["train", "val", "test"]:
            o = len(orig_counted[(src, split)])
            p = patch_counted[(src, split)]
            sb = split_cls_stat[src][split].get("sugarbeet", 0)
            wd = split_cls_stat[src][split].get("weed", 0)
            print(f"  {src:8s}{split:6s}{o:6d}{p:7d}{sb:8d}{wd:8d}")

    print("\n=== Object-scale distribution (source x class: small/medium/large %, COCO convention) ===")
    print("    -- used to set FG-CBAM kernel params J/K/d; watch whether the two classes differ in scale")
    head2 = f"  {'source':8s}{'class':10s}{'small%':>8s}{'medium%':>9s}{'large%':>8s}{'total':>8s}"
    print(head2); print("  " + "-" * (len(head2) - 2))
    for src in sorted(scale_stat):
        for cls in CLASS_NAMES:
            s, mmed, l = scale_stat[src][cls]
            tot = s + mmed + l
            if tot == 0:
                print(f"  {src:8s}{cls:10s}{'-':>8s}{'-':>9s}{'-':>8s}{0:>8d}")
            else:
                print(f"  {src:8s}{cls:10s}{100*s/tot:8.1f}{100*mmed/tot:9.1f}{100*l/tot:8.1f}{tot:>8d}")

    print(f"\n[done] output directory: {OUTPUT_DIR}")
    print("  - data.yaml / split_manifest.json / {train,val,test}_with_source.txt")
    print("  4 shortfall diagnostic units: Drone x beet/weed, GoPro x beet/weed")

if __name__ == "__main__":
    main()
