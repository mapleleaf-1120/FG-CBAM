# -*- coding: utf-8 -*-
"""
============================================================================
PSB2023 test split: evaluation + qualitative visualization
============================================================================
Two tasks in one script:
  [eval] Per source x class P/R/mAP/shortfall on the test split, aggregated
         over seeds as mean +/- SD.
         -> test_results_raw.csv (per-seed rows) + test_results_summary.csv
  [viz]  Inference on each test image with clean detection boxes (no
         confidence numbers), exported as SVG + PDF + PNG (>=600 dpi).

The dataset has TWO sources: GoPro (files prefixed "G") and Drone (prefixed
"P"). The four source x class combinations are the evaluation units.

Weight discovery: the script walks --weights-root recursively, collects every
best_shortfall.pt (and best.pt for the reference models), and infers the model
name and seed from the run directory two levels up:

     .../runs/train/baseline_seed0/weights/best_shortfall.pt
                    |____________|
                     run dir -> model=baseline, seed=0

Seeds of the same model are grouped even when they live under different parent
folders, so mean +/- SD is computed over whatever seeds are found.

Two best-epoch rules are evaluated:
    best_shortfall.pt -> "shortfall_best"  (all models)
    best.pt           -> "map_best"        (reference models only)

Following the Ultralytics default, precision and recall are read at the
F1-maximizing confidence of the split being evaluated; tau = 0.90 is a fixed
compliance target applied to those values, not a fixed detector confidence.

----------------------------------------------------------------------------
Environment variables (aligned with train_all.py):
  export DATASET_ROOT=/path/to/dataset
  export ULTRALYTICS_ROOT=/path/to/ultralytics_src
  export OUT_BASE=/path/to/runs
  export WEIGHTS_ROOT=/path/to/runs        # root scanned for weights

Usage:
  python eval_viz_test.py --task eval --weights-root /path/to/runs
  python eval_viz_test.py --task eval --weights-root /path/to/runs \
      --models baseline cbam fgcbam
  python eval_viz_test.py --task viz  --weights-root /path/to/runs \
      --models baseline cbam fgcbam --seed 0
  python eval_viz_test.py --task both --weights-root /path/to/runs
  python eval_viz_test.py --task list --weights-root /path/to/runs
============================================================================
"""

import argparse
import os
import re
import csv
import sys
from pathlib import Path
from collections import defaultdict

# ---- ultralytics source path handling, aligned with train_all.py ----
ULTRALYTICS_ROOT_FIXED = os.environ.get("ULTRALYTICS_ROOT", "/path/to/ultralytics_src")
if ULTRALYTICS_ROOT_FIXED not in sys.path:
    sys.path.insert(0, ULTRALYTICS_ROOT_FIXED)
os.environ["ULTRALYTICS_ROOT"] = ULTRALYTICS_ROOT_FIXED
os.environ.setdefault("YOLO_CONFIG_DIR", "/path/to/.ultralytics_config")

# Heavy imports are deferred: the list task only walks directories and needs no torch/ultralytics/matplotlib.
#   They are imported only when evaluating or rendering (see _lazy_import_heavy).
import numpy as np

# =========================================================
# CONFIG (aligned with train_all.py)
# =========================================================
DATASET_ROOT = Path(os.environ.get("DATASET_ROOT", "/path/to/dataset"))
TEST_IMAGES  = DATASET_ROOT / "images" / "test"
OUT_BASE     = Path(os.environ.get("OUT_BASE", "/path/to/runs"))
# Weights root: WEIGHTS_ROOT env var, else --weights-root, else OUT_BASE
WEIGHTS_ROOT_ENV = os.environ.get("WEIGHTS_ROOT", "")

CLASS_NAMES = ["sugarbeet", "weed"]           # id0 = sugar beet, id1 = weed
# Source mapping by filename prefix: G=GoPro, P=Drone
PREFIX_TO_SOURCE = {"G": "GoPro", "P": "Drone"}
SOURCES = ["GoPro", "Drone"]                  # the two acquisition sources

SHORTFALL_THRESHOLD = 0.90                     # tau, same as training
IMGSZ  = 640
VAL_CONF = 0.001                               # detection floor, same as training val
VAL_IOU  = 0.6
BATCH   = int(os.environ.get("BATCH", 24))

# rendering
CLASS_COLORS = {0: "#00E5A0", 1: "#FF3B6B"}   # sugar beet = teal, weed = magenta
VIZ_CONF = 0.25                                # YOLOv8 default, rendering only
LINEWIDTH_FACTOR = 0.004
SAVE_DPI = 600
DEFAULT_SCALE = 3                              # PNG upscaling factor

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# ★ Weight filename -> label written in the CSV 'weight' column
#   best_shortfall.pt = chosen by the shortfall rule (per source x class shortfall)
#   best.pt           = chosen by the Ultralytics default (overall mAP)
WEIGHT_FILES = {
    "best_shortfall.pt": "shortfall_best",
    "best.pt":           "map_best",
}
# which rule the viz task uses: shortfall only
VIZ_WEIGHT_FILE = "best_shortfall.pt"
# ★ best.pt (map_best) is evaluated only for the reference models; best_shortfall.pt for all
MAP_BEST_MODELS = {"baseline", "cbam", "fgcbam"}

# run directory two levels up -> (model, seed), matching "<model>_seed<N>"
SEED_RE = re.compile(r"^(?P<model>.+?)_seed(?P<seed>\d+)$", re.IGNORECASE)

# Lazy-import placeholders, assigned in _lazy_import_heavy()
torch = None
YOLO = None
plt = None
Rectangle = None
Image = None
yaml = None
DEVICE = "cpu"


def _lazy_import_heavy():
    """Import heavy dependencies only when actually needed."""
    global torch, YOLO, plt, Rectangle, Image, yaml, DEVICE
    if YOLO is not None:      # already imported
        return
    import yaml as _yaml
    import matplotlib as _mpl
    _mpl.use("Agg")
    import matplotlib.pyplot as _plt
    from matplotlib.patches import Rectangle as _Rectangle
    from PIL import Image as _Image
    import torch as _torch
    from ultralytics import YOLO as _YOLO
    yaml = _yaml
    plt = _plt
    Rectangle = _Rectangle
    Image = _Image
    torch = _torch
    YOLO = _YOLO
    DEVICE = 0 if _torch.cuda.is_available() else "cpu"


# =========================================================
# helpers
# =========================================================
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def source_of(stem):
    """Infer the source from the filename prefix, as in train_all.py."""
    m = re.match(r"^([A-Za-z]+)\d+", stem)
    if not m:
        return "UNKNOWN"
    return PREFIX_TO_SOURCE.get(m.group(1)[0].upper(), "UNKNOWN")


def calc_shortfall(p, r, thr=SHORTFALL_THRESHOLD):
    return max(0.0, thr - p) + max(0.0, thr - r)


# ---------------------------------------------------------
# Weight discovery: walk the tree, infer model / seed from the run directory two levels up
# ---------------------------------------------------------
def parse_run_dirname(run_name):
    """'baseline_seed0' -> ('baseline', 0); returns (None, None) if unmatched."""
    m = SEED_RE.match(run_name)
    if not m:
        return None, None
    return m.group("model"), int(m.group("seed"))


def discover_weights(search_root, weight_files=None,
                     models_filter=None, seeds_filter=None,
                     map_best_models=MAP_BEST_MODELS):
    """
    Walk search_root and collect every target weight file (two best-epoch rules).
    Model name = the run directory two levels up, with the _seed{N} suffix removed:
        .../train/baseline_seed0/weights/best_shortfall.pt
        weights_dir = weights ; run_dir (two levels up) = baseline_seed0 -> baseline / 0

    weight_files: {filename: weight label}; defaults to WEIGHT_FILES:
        best_shortfall.pt -> shortfall_best   (all models)
        best.pt           -> map_best         (only models listed in map_best_models)
    map_best_models: keep best.pt only for these models; ignore it for the others.
    models_filter / seeds_filter: optional extra filtering (None = no filter).

    Returns:
      found:   [{"model","seed","weight","weight_file","run_dir","path"} ...] sorted
      skipped: [(path, reason) ...]                     structure not matched / unparsable
      dups:    [(model, seed, weight, path_a, path_b) ...]  duplicate model+seed+weight
    """
    if weight_files is None:
        weight_files = WEIGHT_FILES
    search_root = Path(search_root)
    if not search_root.exists():
        raise FileNotFoundError(f"weights root not found: {search_root}")

    models_filter = set(models_filter) if models_filter else None
    seeds_filter = set(seeds_filter) if seeds_filter else None
    map_best_models = set(map_best_models) if map_best_models else None

    raw, skipped = [], []
    for weight_file, weight_tag in weight_files.items():
        for wp in search_root.rglob(weight_file):
            if not wp.is_file():
                continue
            run_dir = wp.parent.parent            # two levels up
            model, seed = parse_run_dirname(run_dir.name)
            if model is None:
                skipped.append((str(wp),
                                f"the run directory two levels up '{run_dir.name}' does not match '<model>_seed<N>', skipped"))
                continue
            # ★ map_best keeps only the reference models; shortfall_best keeps all
            if weight_tag == "map_best" and map_best_models is not None \
                    and model not in map_best_models:
                continue
            if models_filter and model not in models_filter:
                continue
            if seeds_filter and seed not in seeds_filter:
                continue
            raw.append({"model": model, "seed": seed,
                        "weight": weight_tag, "weight_file": weight_file,
                        "run_dir": str(run_dir), "path": str(wp)})

    # De-duplicate and record duplicates (same model+seed+weight under several backups)
    seen = {}
    found, dups = [], []
    for rec in raw:
        k = (rec["model"], rec["seed"], rec["weight"])
        if k in seen:
            dups.append((rec["model"], rec["seed"], rec["weight"],
                         seen[k], rec["path"]))
            continue                          # keep the first occurrence
        seen[k] = rec["path"]
        found.append(rec)

    found.sort(key=lambda d: (d["weight"], d["model"], d["seed"]))
    return found, skipped, dups


def group_by_weight_model(found):
    """found -> {weight: {model: {seed: path}}}, grouped by rule then model."""
    grp = defaultdict(lambda: defaultdict(dict))
    for f in found:
        grp[f["weight"]][f["model"]][f["seed"]] = f["path"]
    return grp


def print_discovery_report(found, skipped, dups, grp):
    total = len(found)
    print(f"[SCAN] found {total} weights, grouped by best-epoch rule:")
    # Fixed order: shortfall_best first, then map_best
    order = [w for w in ("shortfall_best", "map_best") if w in grp] + \
            [w for w in grp if w not in ("shortfall_best", "map_best")]
    for w in order:
        by_model = grp[w]
        n_w = sum(len(sd) for sd in by_model.values())
        print(f"  [{w}] {len(by_model)} models / {n_w} weights:")
        for m in sorted(by_model):
            seeds = sorted(by_model[m])
            flag = "" if len(seeds) == 3 else f"  (note: {len(seeds)} seed(s) found, 3 expected)"
            print(f"       {m:<18} seeds={seeds}{flag}")
    if dups:
        print(f"[SCAN][warn] {len(dups)} duplicate(s); the first occurrence is used:")
        for m, s, w, a, b in dups:
            print(f"       {m} seed{s} [{w}]: using {a}\n                          ignoring {b}")
    if skipped:
        print(f"[SCAN][info] {len(skipped)} weight(s) skipped, structure not matched:")
        for p, why in skipped:
            print(f"       {p}\n           {why}")


def write_discovered_csv(path, found, grp):
    rows = []
    for f in found:
        n_seed = len(grp[f["weight"]][f["model"]])
        rows.append({"weight": f["weight"], "model": f["model"], "seed": f["seed"],
                     "n_seed_for_model": n_seed, "weight_file": f["weight_file"],
                     "run_dir": f["run_dir"], "weight_path": f["path"]})
    write_csv(path, rows, fieldnames=["weight", "model", "seed", "n_seed_for_model",
                                      "weight_file", "run_dir", "weight_path"])


# ---------------------------------------------------------
# test image lists / per-source yaml
# ---------------------------------------------------------
def list_test_images(sources_filter=None):
    """List test images, grouped by source."""
    if not TEST_IMAGES.exists():
        raise FileNotFoundError(f"test image directory not found: {TEST_IMAGES}")
    groups = {}
    for img in sorted(TEST_IMAGES.iterdir()):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        src = source_of(img.stem)
        if src == "UNKNOWN":
            continue
        if sources_filter and src not in sources_filter:
            continue
        groups.setdefault(src, []).append(img)
    return groups


def build_test_source_lists(out_dir, sources_filter=None):
    """Split the test set into {source}.txt image lists for per-source val."""
    ensure_dir(out_dir)
    groups = list_test_images(sources_filter)
    lists = {}
    for src, imgs in groups.items():
        p = Path(out_dir) / f"{src}.txt"
        p.write_text("\n".join(str(x.resolve()) for x in imgs), encoding="utf-8")
        lists[src] = p
    return lists


def make_src_yaml(list_file, out_yaml):
    """Build a per-source yaml; train/val both point at that source's test list."""
    cfg = {"path": str(DATASET_ROOT.resolve()),
           "train": str(Path(list_file).resolve()),
           "val": str(Path(list_file).resolve()),
           "nc": len(CLASS_NAMES),
           "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def count_source_stats(sources_filter=None):
    """Count patches and bboxes per source, reported as-is."""
    groups = list_test_images(sources_filter)
    stats = {}
    for src, imgs in groups.items():
        n_patch = len(imgs)
        n_bbox = 0
        for img in imgs:
            lbl = DATASET_ROOT / "labels" / "test" / (img.stem + ".txt")
            if lbl.exists():
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        n_bbox += 1
        stats[src] = {"patch": n_patch, "bbox": n_bbox}
    return stats


# =========================================================
# Evaluation: P/R/mAP/shortfall per source x class
# =========================================================
def eval_one_weight(model_key, seed, weight_path, weight_label,
                    test_src_lists, work_dir):
    """Evaluate a single weight (weight_label = shortfall_best / map_best).
    Returns rows: [{model,seed,weight,source,class,P,R,mAP50,mAP5095,shortfall}, ...]"""
    weight_path = Path(weight_path)
    if not weight_path.exists():
        print(f"[SKIP-eval] weight not found: {weight_path}")
        return []

    print(f"[EVAL] {model_key} seed{seed} [{weight_label}] <- {weight_path}")
    model = YOLO(str(weight_path))
    ensure_dir(work_dir)

    rows = []
    for src, lf in test_src_lists.items():
        # initialize every source x class unit to 0/0 so a missing class is still penalized
        unit = {c: {"P": 0.0, "R": 0.0, "mAP50": 0.0, "mAP5095": 0.0}
                for c in range(len(CLASS_NAMES))}

        # include weight_label in the tmp yaml/name so that, for the same model+seed+src,
        # best and best_shortfall do not overwrite each other
        tmp_yaml = Path(work_dir) / f"{model_key}_seed{seed}_{weight_label}_{src}.yaml"
        make_src_yaml(lf, tmp_yaml)
        try:
            metrics = model.val(
                data=str(tmp_yaml), split="val", imgsz=IMGSZ,
                batch=BATCH, workers=0, device=DEVICE,
                conf=VAL_CONF, iou=VAL_IOU,
                project=str(work_dir), name=f"tmp_{model_key}_{seed}_{weight_label}_{src}",
                exist_ok=True, plots=False, save_json=False, verbose=False,
            )
            box = metrics.box
            cls_idx = list(box.ap_class_index) if hasattr(box, "ap_class_index") \
                      else list(range(len(CLASS_NAMES)))
            for pos, c in enumerate(cls_idx):
                c = int(c)
                if c >= len(CLASS_NAMES):
                    continue
                unit[c]["P"]       = float(box.p[pos])
                unit[c]["R"]       = float(box.r[pos])
                unit[c]["mAP50"]   = float(box.ap50[pos]) if hasattr(box, "ap50") else 0.0
                unit[c]["mAP5095"] = float(box.ap[pos]) if hasattr(box, "ap") else 0.0
        except Exception as e:
            print(f"[EVAL] {model_key} seed{seed} source{src} evaluation failed: {e}")

        for c in range(len(CLASS_NAMES)):
            p, r = unit[c]["P"], unit[c]["R"]
            rows.append({
                "model": model_key, "seed": seed, "weight": weight_label,
                "source": src, "class": CLASS_NAMES[c],
                "P": round(p, 4), "R": round(r, 4),
                "mAP50": round(unit[c]["mAP50"], 4),
                "mAP50_95": round(unit[c]["mAP5095"], 4),
                "shortfall": round(calc_shortfall(p, r), 4),
            })
    return rows


def aggregate_rows(raw_rows):
    """Aggregate seeds by (model, weight, source, class) -> mean +/- SD."""
    grp = defaultdict(list)
    for row in raw_rows:
        key = (row["model"], row["weight"], row["source"], row["class"])
        grp[key].append(row)

    summary = []
    for (model, weight, src, cls), rows in sorted(grp.items()):
        arr = {k: np.array([r[k] for r in rows], dtype=float)
               for k in ("P", "R", "mAP50", "mAP50_95", "shortfall")}
        rec = {"model": model, "weight": weight, "source": src, "class": cls,
               "n_seed": len(rows)}
        for k, v in arr.items():
            rec[f"{k}_mean"] = round(float(v.mean()), 4)
            rec[f"{k}_std"]  = round(float(v.std(ddof=0)), 4)
        summary.append(rec)

    # Overall shortfall per model x weight: sum the 4 unit shortfalls within a seed, then aggregate
    ov = defaultdict(lambda: defaultdict(float))  # (model,weight) -> seed -> sum
    for row in raw_rows:
        ov[(row["model"], row["weight"])][row["seed"]] += row["shortfall"]
    overall = []
    for (model, weight), seed_sum in sorted(ov.items()):
        vals = np.array(list(seed_sum.values()), dtype=float)
        overall.append({
            "model": model, "weight": weight,
            "n_seed": len(vals),
            "overall_shortfall_mean": round(float(vals.mean()), 4),
            "overall_shortfall_std": round(float(vals.std(ddof=0)), 4),
        })
    return summary, overall


def write_csv(path, rows, fieldnames=None):
    if not rows:
        print(f"[warn] nothing to write: {path}")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    ensure_dir(Path(path).parent)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[csv] wrote: {path}  ({len(rows)} rows)")


def run_eval(found, grp, out_tag, sources_filter):
    """Evaluate both rules together (shortfall_best for all models, map_best for the reference models).
       out_tag only names the output directory; it is unrelated to each row's weight label."""
    out_dir = OUT_BASE / "eval_test" / out_tag
    work_dir = out_dir / "_tmp"
    ensure_dir(out_dir)

    # write the discovered weight list to disk so the rule/model/seed -> file mapping can be checked
    write_discovered_csv(out_dir / "discovered_weights.csv", found, grp)

    test_src_lists = build_test_source_lists(out_dir / "_src_lists", sources_filter)
    print("[EVAL] per-source test lists: " +
          ", ".join(f"{k}={sum(1 for _ in open(v))}" for k, v in test_src_lists.items()))

    # per-source counts (images / patches / bboxes)
    stats = count_source_stats(sources_filter)
    stat_rows = [{"source": s, "patch": d["patch"], "bbox": d["bbox"]}
                 for s, d in stats.items()]
    write_csv(out_dir / "test_source_stats.csv", stat_rows)

    raw_rows = []
    # evaluate in rule -> model -> seed order; each row carries its own weight label
    for rec in found:
        raw_rows.extend(
            eval_one_weight(rec["model"], rec["seed"], rec["path"],
                            rec["weight"], test_src_lists, work_dir))

    write_csv(out_dir / "test_results_raw.csv", raw_rows)
    summary, overall = aggregate_rows(raw_rows)
    write_csv(out_dir / "test_results_summary.csv", summary)
    write_csv(out_dir / "test_overall_shortfall.csv", overall)
    print(f"[EVAL] done -> {out_dir}")
    print(f"[EVAL] compare map_best vs shortfall_best for the same model in "
          f"test_results_summary.csv.")


# =========================================================
# Rendering: clean detection boxes, exported as svg/pdf/png
# =========================================================
def draw_one(img_path, boxes_xyxy, classes, out_stem, scale=DEFAULT_SCALE):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    fig_w = (W * scale) / SAVE_DPI
    fig_h = (H * scale) / SAVE_DPI
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=SAVE_DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(im)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    lw = float(np.clip(W * LINEWIDTH_FACTOR, 0.6, 2.5))
    for (x1, y1, x2, y2), c in zip(boxes_xyxy, classes):
        c = int(c)
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                         edgecolor=CLASS_COLORS.get(c, "#FFD400"), linewidth=lw)
        ax.add_patch(rect)
    ensure_dir(Path(out_stem).parent)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{out_stem}.{ext}", dpi=SAVE_DPI,
                    bbox_inches="tight", pad_inches=0, transparent=False)
    plt.close(fig)
    # write 600 dpi into the PNG metadata
    try:
        im2 = Image.open(f"{out_stem}.png")
        im2.save(f"{out_stem}.png", dpi=(SAVE_DPI, SAVE_DPI))
    except Exception as e:
        print(f"[warn] could not set PNG dpi for {out_stem}: {e}")


def _viz_one_weight(model, model_key, use_seed, weight_tag, conf,
                    sources_filter, scale):
    """Render detections for all (or selected) test images with an already-loaded model."""
    groups = list_test_images(sources_filter)
    total = sum(len(v) for v in groups.values())
    print(f"[VIZ] {model_key} seed{use_seed} images to render {total} : " +
          ", ".join(f"{k}={len(v)}" for k, v in groups.items()))

    done = 0
    for src, imgs in groups.items():
        # ★ output path: viz_test/{weight_tag}/{model}/seed{N}/{source}/{image}
        out_dir = OUT_BASE / "viz_test" / weight_tag / model_key / f"seed{use_seed}" / src
        ensure_dir(out_dir)
        for img in imgs:
            results = model.predict(source=str(img), imgsz=IMGSZ, conf=conf,
                                    iou=VAL_IOU, device=DEVICE,
                                    verbose=False, save=False)
            r = results[0]
            if r.boxes is not None and len(r.boxes) > 0:
                boxes = r.boxes.xyxy.cpu().numpy()
                classes = r.boxes.cls.cpu().numpy().astype(int)
            else:
                boxes = np.zeros((0, 4)); classes = np.zeros((0,), dtype=int)
            draw_one(img, boxes, classes, str(out_dir / img.stem), scale=scale)
            done += 1
            if done % 50 == 0:
                print(f"  ... {done}/{total}")
    print(f"[VIZ] {model_key} seed{use_seed} done {done}  -> "
          f"{OUT_BASE / 'viz_test' / weight_tag / model_key / f'seed{use_seed}'}")


def run_viz(grp, seeds_pref, conf, sources_filter, scale, viz_models=None):
    """Render with shortfall_best weights only, one set per seed (seed in the path).
       seeds_pref=None -> use every available seed of each model (usually 0/1/2);
       seeds_pref=[..] -> only these seeds; a missing seed is skipped.
       viz_models=None -> render every shortfall_best model; otherwise only these."""
    weight_tag = "shortfall_best"               # figures always use the shortfall rule
    by_model = grp.get(weight_tag, {})
    if not by_model:
        print(f"[VIZ] no {weight_tag} weights, skipping rendering.")
        return
    model_keys = sorted(by_model)
    if viz_models:
        model_keys = [m for m in model_keys if m in set(viz_models)]
        if not model_keys:
            print(f"[VIZ] the requested render models {viz_models} were not found under {weight_tag}, skipping.")
            return

    want_seeds = set(seeds_pref) if seeds_pref else None
    for model_key in model_keys:
        seed_map = by_model[model_key]          # {seed: path}
        # seeds to render for this model
        if want_seeds is None:
            use_seeds = sorted(seed_map)        # every available seed
        else:
            use_seeds = sorted(s for s in want_seeds if s in seed_map)
            missing = sorted(want_seeds - set(seed_map))
            if missing:
                print(f"[SKIP-viz] {model_key} is missing seed{missing} (has {sorted(seed_map)}),"
                      f" those seeds are skipped")
            if not use_seeds:
                continue

        for use_seed in use_seeds:
            weight_path = Path(seed_map[use_seed])
            if not weight_path.exists():
                print(f"[SKIP-viz] weight not found: {weight_path}")
                continue
            print(f"\n[VIZ] {model_key} seed{use_seed} <- {weight_path}")
            model = YOLO(str(weight_path))
            _viz_one_weight(model, model_key, use_seed, weight_tag,
                            conf, sources_filter, scale)


# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["eval", "viz", "both", "list"], default="both",
                    help="list = only scan and group weights, no evaluation or rendering")
    ap.add_argument("--weights-root", default=None,
                    help="Root directory scanned recursively for weights. "
                         "Falls back to $WEIGHTS_ROOT, then to $OUT_BASE.")
    ap.add_argument("--map-best-models", nargs="+", default=sorted(MAP_BEST_MODELS),
                    help="Models for which best.pt (map_best) is evaluated; default baseline cbam fgcbam. "
                         "Pass --map-best-models all to evaluate best.pt for every model.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Only these models (name = run directory without the _seedN suffix). Default: all found.")
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="Only these seeds. Default: all found (usually 0 1 2).")
    ap.add_argument("--viz-seeds", nargs="+", type=int, default=None,
                    help="Seeds to render (may be several). Default: every available seed. "
                         "The seed is part of the output path.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Shorthand for a single rendering seed (same as --viz-seeds <N>). "
                         "--viz-seeds takes precedence if both are given.")
    ap.add_argument("--out-tag", default="both",
                    help="Output subdirectory name: $OUT_BASE/eval_test/{out-tag}/")
    ap.add_argument("--conf", type=float, default=VIZ_CONF,
                    help="Confidence threshold for rendering (YOLOv8 default 0.25)")
    ap.add_argument("--sources", nargs="+", default=None,
                    help="Only these sources, e.g. --sources Drone; default: both")
    ap.add_argument("--scale", type=int, default=DEFAULT_SCALE,
                    help="PNG upscaling factor; output pixels ~= original * scale")
    args = ap.parse_args()

    # Resolve the weights root: command line > env var > OUT_BASE
    weights_root = args.weights_root or WEIGHTS_ROOT_ENV or str(OUT_BASE)
    weights_root = Path(weights_root)

    # map_best list: 'all' -> no restriction (evaluate best.pt for every model)
    if len(args.map_best_models) == 1 and args.map_best_models[0].lower() == "all":
        map_best_models = None
    else:
        map_best_models = set(args.map_best_models)

    print(f"[CFG] DATASET_ROOT ={DATASET_ROOT}")
    print(f"[CFG] TEST_IMAGES  ={TEST_IMAGES}")
    print(f"[CFG] OUT_BASE     ={OUT_BASE}")
    print(f"[CFG] WEIGHTS_ROOT ={weights_root}")
    print(f"[CFG] weight files: {list(WEIGHT_FILES.keys())}  "
          f"(best.pt for: {'all' if map_best_models is None else sorted(map_best_models)})")
    print(f"[CFG] sources: {SOURCES}  classes: {CLASS_NAMES}")
    print(f"[CFG] task={args.task}")

    # ---- scan weights (every task starts here; both rules at once) ----
    try:
        found, skipped, dups = discover_weights(
            weights_root, weight_files=WEIGHT_FILES,
            models_filter=args.models, seeds_filter=args.seeds,
            map_best_models=map_best_models)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    grp = group_by_weight_model(found)          # {weight: {model: {seed: path}}}
    print_discovery_report(found, skipped, dups, grp)

    if not found:
        print(f"[ERROR] no weights under {weights_root} matching "
              f"'<model>_seed<N>/weights/(best.pt|best_shortfall.pt)'. "
              f"Check the path or pass --weights-root.")
        sys.exit(1)

    if args.task == "list":
        # list only: also write the inventory to the current directory
        write_discovered_csv(Path("discovered_weights.csv"), found, grp)
        print("[LIST] wrote ./discovered_weights.csv (scan only)")
        return

    # real work starts here; import the heavy dependencies
    _lazy_import_heavy()
    print(f"[CFG] device={DEVICE}")

    if not TEST_IMAGES.exists():
        print(f"[ERROR] test split not found: {TEST_IMAGES}")
        sys.exit(1)

    if args.task in ("eval", "both"):
        run_eval(found, grp, args.out_tag, args.sources)
    if args.task in ("viz", "both"):
        # rendering uses shortfall_best only; seeds from --viz-seeds, else --seed, else all
        if args.viz_seeds is not None:
            viz_seeds = args.viz_seeds
        elif args.seed is not None:
            viz_seeds = [args.seed]
        else:
            viz_seeds = None
        run_viz(grp, viz_seeds, args.conf, args.sources, args.scale,
                viz_models=args.models)

    print("\nDone.")


if __name__ == "__main__":
    main()
