#!/usr/bin/env python3
"""
audit_gt_boxes.py  (v2 -- adapted to the psb2023_yolo directory structure)
=====================================================
Audit PSB2023 ground-truth boxes, stratified by source x class.

Answers two questions:
  Q1  Are anomalous boxes (giant / extreme aspect ratio / duplicate-nested) concentrated in the Drone source?
      -> If so, "Drone-weed is hard" is confounded with "Drone labels are poor"; must go into Limitations.
  Q2  Does the Drone-weed unit actually contain any COCO-large objects?
      -> If almost none, "removing P5 improves results" is not anomalous, and Section 3.6 must be rewritten.

Directory structure
---------------
    psb2023_yolo/
        images/{train,val,test}/*.png|jpg
        labels/{train,val,test}/*.txt
        data.yaml                          <- read names: for the class mapping
        {train,val,test}_with_source.txt   <- authoritative source (preferred over filename prefix)
        split_manifest.json

Usage
----
    # audit only the test split (recommended -- shortfall is computed on test)
    python audit_gt_boxes.py --root "/path/to/psb2023_yolo" --split test

    # audit all splits
    python audit_gt_boxes.py --root .../psb2023_yolo --split all

    # read true image sizes (needs Pillow); otherwise use --img-size
    python audit_gt_boxes.py --root .../psb2023_yolo --split test --read-image-size

    # export per-box details
    python audit_gt_boxes.py --root .../psb2023_yolo --split test --csv gt_test.csv

Source-assignment priority
--------------
    1. {split}_with_source.txt   (if a stem -> source mapping can be parsed)
    2. filename prefix P* -> Drone, G00* -> GoPro
On conflict, prefer #1 and report the conflict count to stderr.
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
FALLBACK_CLASS_NAMES = {0: "sugarbeet", 1: "weed"}   # used only when data.yaml is unreadable

COCO_SMALL_MAX = 32 ** 2      # < 1024 px^2 -> small
COCO_MEDIUM_MAX = 96 ** 2     # < 9216 px^2 -> medium, else large

GIANT_AREA_FRAC = 0.05        # box area > 5% of image area   -> giant box
HUGE_AREA_FRAC = 0.25         # box area > 25% of image area  -> huge box
EXTREME_AR = 3.0              # aspect ratio > 3:1 or < 1:3
DUP_IOU = 0.5                 # same-class IoU > 0.5 -> suspected duplicate/nested

IMG_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


# ----------------------------------------------------------------------
# read config file
# ----------------------------------------------------------------------
def load_class_names(root: Path):
    """Read names: from data.yaml. Supports dict / list / multi-line forms."""
    y = root / "data.yaml"
    if not y.exists():
        print(f"[warn] {y} not found, using default class mapping {FALLBACK_CLASS_NAMES}", file=sys.stderr)
        return dict(FALLBACK_CLASS_NAMES)

    text = y.read_text(encoding="utf-8", errors="replace")

    try:
        import yaml
        data = yaml.safe_load(text)
        names = data.get("names") if isinstance(data, dict) else None
        if isinstance(names, dict):
            return {int(k): str(v) for k, v in names.items()}
        if isinstance(names, list):
            return {i: str(v) for i, v in enumerate(names)}
    except ImportError:
        pass
    except Exception as e:
        print(f"[warn] PyYAML failed to parse data.yaml ({e}), falling back to regex", file=sys.stderr)

    m = re.search(r"names\s*:\s*\{([^}]*)\}", text)
    if m:
        out = {}
        for pair in m.group(1).split(","):
            if ":" in pair:
                k, v = pair.split(":", 1)
                try:
                    out[int(k.strip())] = v.strip().strip("'\"")
                except ValueError:
                    pass
        if out:
            return out

    m = re.search(r"names\s*:\s*\[([^\]]*)\]", text)
    if m:
        items = [v.strip().strip("'\"") for v in m.group(1).split(",") if v.strip()]
        if items:
            return {i: v for i, v in enumerate(items)}

    m = re.search(r"names\s*:\s*\n((?:[ \t]+\d+\s*:\s*.+\n?)+)", text)
    if m:
        out = {}
        for line in m.group(1).splitlines():
            mm = re.match(r"\s*(\d+)\s*:\s*(.+)", line)
            if mm:
                out[int(mm.group(1))] = mm.group(2).strip().strip("'\"")
        if out:
            return out

    print(f"[warn] could not parse names from data.yaml, using default {FALLBACK_CLASS_NAMES}", file=sys.stderr)
    return dict(FALLBACK_CLASS_NAMES)


def load_source_map(root: Path, splits):
    """Read {split}_with_source.txt -> {stem: source}. Tolerant of separators/column order."""
    smap = {}
    for sp in splits:
        f = root / f"{sp}_with_source.txt"
        if not f.exists():
            print(f"[warn] {f.name} not found; this split falls back to filename-prefix source", file=sys.stderr)
            continue

        n_ok = 0
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = re.split(r"[,\t ]+", line)
            if len(parts) < 2:
                continue

            path_tok, src_tok = None, None
            for p in parts:
                low = p.lower()
                if any(low.endswith(e.lower()) for e in IMG_EXTS) or "/" in p or "\\" in p:
                    path_tok = p
                elif re.fullmatch(r"(?i)(drone|gopro|phonecam|phone)", p):
                    src_tok = p
            if path_tok is None or src_tok is None:
                continue

            stem = Path(path_tok.replace("\\", "/")).stem
            s = src_tok.lower()
            src = "Drone" if s == "drone" else ("GoPro" if s == "gopro" else "PhoneCam")
            smap[stem] = src
            n_ok += 1

        print(f"[info] {f.name}: parsed {n_ok} source mappings", file=sys.stderr)

    return smap


def infer_source_from_name(stem: str) -> str:
    if re.match(r"^G00", stem):
        return "GoPro"
    if re.match(r"^P", stem):
        return "Drone"
    return "UNKNOWN"


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------
def read_yolo_label(path: Path):
    boxes = []
    for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            print(f"  [warn] {path.name}:{lineno} field count {len(parts)} < 5, skipping", file=sys.stderr)
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            print(f"  [warn] {path.name}:{lineno} unparseable, skipping", file=sys.stderr)
            continue
        boxes.append((cls, cx, cy, w, h))
    return boxes


def to_xyxy(cx, cy, w, h, W, H):
    bw, bh = w * W, h * H
    x1 = cx * W - bw / 2.0
    y1 = cy * H - bh / 2.0
    return x1, y1, x1 + bw, y1 + bh


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    u = aa + ab - inter
    return inter / u if u > 0 else 0.0


def find_image(images_root: Path, split: str, stem: str):
    for ext in IMG_EXTS:
        p = images_root / split / (stem + ext)
        if p.exists():
            return p
    return None


def get_image_size(images_root, split, stem, default_wh, cache):
    if images_root is None:
        return default_wh
    if stem in cache:
        return cache[stem]
    p = find_image(images_root, split, stem)
    if p is None:
        cache[stem] = default_wh
        return default_wh
    try:
        from PIL import Image
        with Image.open(p) as im:
            cache[stem] = im.size
            return im.size
    except ImportError:
        print("[warn] Pillow not installed, falling back to --img-size everywhere", file=sys.stderr)
        cache[stem] = default_wh
        return default_wh
    except Exception as e:
        print(f"[warn] failed to read {p.name} ({e})", file=sys.stderr)
        cache[stem] = default_wh
        return default_wh


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="psb2023_yolo directory")
    ap.add_argument("--split", default="test",
                    choices=["train", "val", "test", "all"],
                    help="which split to audit (default test)")
    ap.add_argument("--read-image-size", action="store_true",
                    help="read true per-image sizes (needs Pillow); otherwise use --img-size")
    ap.add_argument("--img-size", nargs=2, type=int, default=[1280, 1280],
                    metavar=("W", "H"))
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    root = args.root
    if not root.is_dir():
        sys.exit(f"directory not found: {root}")

    labels_root = root / "labels"
    images_root = root / "images"
    if not labels_root.is_dir():
        sys.exit(f"not found: {labels_root}")

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    default_wh = tuple(args.img_size)
    img_root_or_none = images_root if args.read_image_size else None

    class_names = load_class_names(root)
    print(f"[info] class mapping: {class_names}", file=sys.stderr)
    print("[info] >>> confirm 0/1 are not swapped <<<\n", file=sys.stderr)

    source_map = load_source_map(root, splits)

    stat = defaultdict(lambda: {
        "n_boxes": 0, "n_images": 0,
        "small": 0, "medium": 0, "large": 0,
        "giant": 0, "huge": 0, "extreme_ar": 0,
        "large_clean": 0,          # large excluding giant
    })
    dup_pairs = defaultdict(int)
    size_cache = {}
    rows = []
    n_from_map = n_from_prefix = n_unknown = n_conflict = 0

    for split in splits:
        ldir = labels_root / split
        if not ldir.is_dir():
            print(f"[warn] {ldir} not found, skipping", file=sys.stderr)
            continue

        txts = sorted(ldir.glob("*.txt"))
        print(f"[info] {split}: {len(txts)} label files", file=sys.stderr)

        for txt in txts:
            stem = txt.stem

            src_map = source_map.get(stem)
            src_pre = infer_source_from_name(stem)
            if src_map:
                if src_pre != "UNKNOWN" and src_pre != src_map:
                    n_conflict += 1
                src = src_map
                n_from_map += 1
            else:
                src = src_pre
                if src == "UNKNOWN":
                    n_unknown += 1
                else:
                    n_from_prefix += 1

            W, H = get_image_size(img_root_or_none, split, stem, default_wh, size_cache)
            img_area = float(W * H)

            boxes = read_yolo_label(txt)
            by_cls = defaultdict(list)
            seen = set()

            for cls, cx, cy, w, h in boxes:
                cname = class_names.get(cls, f"cls{cls}")
                key = (src, cname)
                s = stat[key]
                s["n_boxes"] += 1
                seen.add(cname)

                x1, y1, x2, y2 = to_xyxy(cx, cy, w, h, W, H)
                bw, bh = x2 - x1, y2 - y1
                area = bw * bh
                frac = area / img_area if img_area > 0 else 0.0

                if area < COCO_SMALL_MAX:
                    coco = "small"
                elif area < COCO_MEDIUM_MAX:
                    coco = "medium"
                else:
                    coco = "large"
                s[coco] += 1

                is_giant = frac > GIANT_AREA_FRAC
                is_huge = frac > HUGE_AREA_FRAC
                ar = (bw / bh) if bh > 0 else float("inf")
                is_ext = (ar > EXTREME_AR) or (ar < 1.0 / EXTREME_AR)

                if is_giant:
                    s["giant"] += 1
                if is_huge:
                    s["huge"] += 1
                if is_ext:
                    s["extreme_ar"] += 1
                if coco == "large" and not is_giant:
                    s["large_clean"] += 1

                by_cls[cname].append((x1, y1, x2, y2))
                rows.append({
                    "split": split, "file": stem, "source": src, "class": cname,
                    "x1": round(x1, 1), "y1": round(y1, 1),
                    "x2": round(x2, 1), "y2": round(y2, 1),
                    "area_px": round(area, 1), "area_frac": round(frac, 5),
                    "aspect_ratio": (round(ar, 3) if ar != float("inf") else "inf"),
                    "coco_size": coco,
                    "giant": int(is_giant), "huge": int(is_huge),
                    "extreme_ar": int(is_ext),
                })

            for cname in seen:
                stat[(src, cname)]["n_images"] += 1

            for cname, bxs in by_cls.items():
                for i in range(len(bxs)):
                    for j in range(i + 1, len(bxs)):
                        if iou(bxs[i], bxs[j]) > DUP_IOU:
                            dup_pairs[(src, cname)] += 1

    print(f"\n[info] source assignment: {n_from_map} from *_with_source.txt, "
          f"{n_from_prefix} from filename prefix, {n_unknown} unknown", file=sys.stderr)
    if n_conflict:
        print(f"[warn] {n_conflict} source-vs-prefix conflicts (with_source.txt wins)",
              file=sys.stderr)
    if n_unknown:
        print(f"[warn] {n_unknown} boxes have no source -> check infer_source_from_name()", file=sys.stderr)

    if not rows:
        sys.exit("no boxes read; check the path")

    # ------------------------------------------------------------------
    W_ = 104
    print("=" * W_)
    print(f"GT-box statistics stratified by source x class   [split = {args.split}]")
    print("=" * W_)
    print(f"{'unit':<20} {'boxes':>8} {'imgs':>6} "
          f"{'small%':>8} {'medium%':>8} {'large%':>8} "
          f"{'giant%':>8} {'huge%':>8} {'extAR%':>8} {'dup_pairs':>10}")
    print("-" * W_)

    all_srcs = sorted({k[0] for k in stat})
    all_cls = sorted({k[1] for k in stat})
    for src in all_srcs:
        for cname in all_cls:
            key = (src, cname)
            if key not in stat or stat[key]["n_boxes"] == 0:
                continue
            s = stat[key]
            n = s["n_boxes"]
            p = lambda k: 100.0 * s[k] / n
            print(f"{src + '-' + cname:<20} {n:>8} {s['n_images']:>6} "
                  f"{p('small'):>8.2f} {p('medium'):>8.2f} {p('large'):>8.2f} "
                  f"{p('giant'):>8.2f} {p('huge'):>8.2f} {p('extreme_ar'):>8.2f} "
                  f"{dup_pairs[key]:>10}")

    print("-" * W_)
    print(f"giant%    = box area > {GIANT_AREA_FRAC:.0%} of image area")
    print(f"huge%     = box area > {HUGE_AREA_FRAC:.0%} of image area   (image-spanning boxes like P0704)")
    print(f"extAR%    = aspect ratio > {EXTREME_AR:.0f}:1 or < 1:{EXTREME_AR:.0f}")
    print(f"dup_pairs = count of same-class box pairs with IoU > {DUP_IOU} (suspected duplicate/nested)")

    # ---- Q1 ----
    print("\n" + "=" * W_)
    print("Q1  Are anomalous boxes concentrated in the Drone source?")
    print("=" * W_)
    for cname in all_cls:
        d, g = stat.get(("Drone", cname)), stat.get(("GoPro", cname))
        if not d or not g or d["n_boxes"] == 0 or g["n_boxes"] == 0:
            continue
        dg = 100.0 * d["giant"] / d["n_boxes"]
        gg = 100.0 * g["giant"] / g["n_boxes"]

        if dg == 0.0 and gg == 0.0:
            rs, verdict = "n/a", "neither source has giant boxes -> label geometry is clean, argument is safe"
        elif gg == 0.0:
            rs, verdict = "inf", ("giant boxes only in Drone -> confounded with 'Drone-weed is hard', "
                                  "must go into Limitations")
        else:
            r = dg / gg
            rs = f"{r:.2f}"
            verdict = ("anomalous boxes concentrated in Drone -> confounded with 'Drone-weed is hard', must go into Limitations"
                       if r > 2.0 else
                       "sources comparable -> common-mode noise, does not change model ranking, argument is safe")
        print(f"  {cname:<12} Drone giant% = {dg:6.2f}   GoPro giant% = {gg:6.2f}   "
              f"ratio = {rs:>6}")
        print(f"  {'':12} -> {verdict}")

    # ---- Q2 ----
    print("\n" + "=" * W_)
    print("Q2  Does Drone-weed contain COCO-large objects?  (decides whether Section 3.6 holds)")
    print("=" * W_)
    dw = stat.get(("Drone", "weed"))
    if dw and dw["n_boxes"] > 0:
        n = dw["n_boxes"]
        raw = 100.0 * dw["large"] / n
        clean_n = n - dw["giant"]
        clean = (100.0 * dw["large_clean"] / clean_n) if clean_n > 0 else 0.0
        print(f"  Drone-weed large fraction       = {raw:6.2f}%   ({dw['large']} / {n})")
        print(f"  large fraction after removing giant = {clean:6.2f}%   "
              f"({dw['large_clean']} / {clean_n})   <- exact value")
        print()
        if clean < 2.0:
            print("  -> Drone-weed has almost no genuine large objects.")
            print("     the P5 head is idle on this hard unit; 'removing P5 improves results' is not anomalous.")
            print("     Section 3.6 should revert to a pure efficiency conclusion, not a 'depends on high-res features' mechanism story.")
        else:
            print("  -> Drone-weed has appreciable genuine large objects, yet removing P5 still improves.")
            print("     that is genuinely anomalous; Section 3.6's 'relies on high-res features rather than scale' argument holds.")
    else:
        print("  no Drone-weed boxes -- check data.yaml names and source assignment")

    # ---- large distribution ----
    print("\n" + "=" * W_)
    print("Extra: how are COCO-large objects distributed across the two sources?")
    print("=" * W_)
    tot = sum(s["large"] for s in stat.values())
    tot_clean = sum(s["large_clean"] for s in stat.values())
    if tot > 0:
        for src in all_srcs:
            nl = sum(stat[k]["large"] for k in stat if k[0] == src)
            nlc = sum(stat[k]["large_clean"] for k in stat if k[0] == src)
            print(f"  {src:<10} large = {nl:>7} / {tot} ({100.0*nl/tot:5.2f}%)   |   "
                  f"after removing giant = {nlc:>7} / {tot_clean} "
                  f"({(100.0*nlc/tot_clean if tot_clean else 0):5.2f}%)")
        print()
        print("  if large objects come overwhelmingly from GoPro (~0.5 m above ground), the premise 'the dataset has many large objects'")
        print("  does not hold on the hard Drone-weed unit -- see Q2.")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nper-box details written to: {args.csv}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
