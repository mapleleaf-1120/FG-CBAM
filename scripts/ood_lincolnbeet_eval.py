# -*- coding: utf-8 -*-
"""
============================================================================
External validation (OOD) - zero-shot transfer to Lincoln Beet
============================================================================
Takes the weights trained on PaimioSB2023 (6 models x 3 seeds = 18 weights)
and evaluates them zero-shot, without any fine-tuning, on the Lincoln Beet
test split. Per-class P/R/mAP/shortfall are computed with the same
Ultralytics validation path and the same settings as the in-distribution
test evaluation, then aggregated as mean +/- SD over seeds.

Class alignment: both datasets use 0 = sugar beet, 1 = weed, so the labels
transfer directly and no remapping is applied.

Supports: Table V, Table VI (OOD columns), and Figure 10.
Emits the per-seed rows that are published as the 'ood_per_seed' sheet of
data/FG-CBAM_results.xlsx.

Usage:
  export ULTRALYTICS_ROOT=/path/to/ultralytics_src
  export WEIGHTS_ROOT=/path/to/runs          # scanned recursively
  export LB_ROOT=/path/to/all_fields_lincolnbeet
  export OUT_BASE=/path/to/runs
  python scripts/ood_lincolnbeet_eval.py
============================================================================
"""
import os
import sys
import re
import csv
import argparse
from pathlib import Path
from collections import defaultdict

ULTRALYTICS_ROOT = os.environ.get("ULTRALYTICS_ROOT", "/path/to/ultralytics_src")
if ULTRALYTICS_ROOT not in sys.path:
    sys.path.insert(0, ULTRALYTICS_ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR",
                      os.environ.get("YOLO_CONFIG_DIR", "/path/to/.ultralytics_config"))

WEIGHTS_ROOT = Path(os.environ.get("WEIGHTS_ROOT", "/path/to/runs"))
LB_ROOT = Path(os.environ.get("LB_ROOT", "/path/to/all_fields_lincolnbeet"))
OUT_BASE = Path(os.environ.get("OUT_BASE", "/path/to/runs")) / "ood_lincolnbeet"

# Lincoln Beet classes, aligned with PaimioSB2023: 0 = sugar beet, 1 = weed
CLASS_NAMES = ["sugar beet", "weed"]
WEIGHT_FILE = "best_shortfall.pt"

# OOD line-up matches the attention comparison of the main experiment
# (6 models x 3 seeds = 18 weights)
MAIN_MODELS = ["baseline", "cbam", "eca", "ca", "simam", "fgcbam"]

SEED_RE = re.compile(r"^(?P<model>.+?)_seed(?P<seed>\d+)$", re.IGNORECASE)

IMGSZ = 640
VAL_CONF = 0.001      # same as the in-distribution evaluation
VAL_IOU = 0.6         # same as the in-distribution evaluation
SHORTFALL_THR = 0.90  # tau

torch = YOLO = np = yaml = None
DEVICE = "cpu"


def lazy_import():
    global torch, YOLO, np, yaml, DEVICE
    import torch as _t
    torch = _t
    import numpy as _np
    np = _np
    from ultralytics import YOLO as _Y
    YOLO = _Y
    import yaml as _y
    yaml = _y
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[CFG] device={DEVICE}")


def discover_weights(root):
    """Recursively find best_shortfall.pt and infer model/seed from the
    grandparent directory name, e.g. .../fgcbam_seed0/weights/best_shortfall.pt
    """
    root = Path(root)
    out = defaultdict(dict)
    seen = set()
    for wp in root.rglob(WEIGHT_FILE):
        m = SEED_RE.match(wp.parent.parent.name)
        if not m:
            continue
        model = m.group("model")
        if model not in MAIN_MODELS:
            continue
        seed = int(m.group("seed"))
        if (model, seed) in seen:
            continue
        seen.add((model, seed))
        out[model][seed] = str(wp)
    print("[WEIGHTS]")
    for m in MAIN_MODELS:
        print(f"    {m:10s} seeds={sorted(out.get(m, {}))}")
    return out


def setup_images_labels_symlinks():
    """Ultralytics locates labels by the images/ - labels/ directory
    convention. Lincoln Beet ships .png and .txt together in all/, so build
    two symlink directories and point the image list at images/.
    """
    lb_img = OUT_BASE / "lb" / "images"
    lb_lbl = OUT_BASE / "lb" / "labels"
    lb_img.mkdir(parents=True, exist_ok=True)
    lb_lbl.mkdir(parents=True, exist_ok=True)
    src_all = LB_ROOT / "all"

    n_img = n_lbl = 0
    for f in src_all.iterdir():
        if f.suffix.lower() == ".png":
            link = lb_img / f.name
            if not link.exists():
                try:
                    link.symlink_to(f)
                except FileExistsError:
                    pass
            n_img += 1
        elif f.suffix.lower() == ".txt":
            link = lb_lbl / f.name
            if not link.exists():
                try:
                    link.symlink_to(f)
                except FileExistsError:
                    pass
            n_lbl += 1
    print(f"[SETUP] symlinked images={n_img}, labels={n_lbl} -> {OUT_BASE / 'lb'}")
    return lb_img


def build_test_list_on_symlinks(lb_img):
    """Turn the dataset's own test list into absolute paths under the
    symlinked images directory."""
    test_txt = LB_ROOT / "all_fields_lincolnbeet_test_.txt"
    if not test_txt.exists():
        cands = list(LB_ROOT.glob("*test*.txt"))
        test_txt = cands[0] if cands else None
    names = []
    if test_txt:
        for line in test_txt.read_text().strip().splitlines():
            if line.strip():
                names.append(Path(line.strip()).name)
    paths = [str(lb_img / n) for n in names if (lb_img / n).exists()]
    abs_list = OUT_BASE / "lb_test_abs.txt"
    abs_list.write_text("\n".join(paths), encoding="utf-8")
    print(f"[DATA] test list: {len(paths)} images -> {abs_list}")
    return abs_list, len(paths)


def shortfall(P, R, thr=SHORTFALL_THR):
    """shortfall = max(0, tau - P) + max(0, tau - R)"""
    return max(0.0, thr - P) + max(0.0, thr - R)


def eval_one(model_path, data_yaml):
    """Run val() for one weight and return per-class P/R/mAP/shortfall."""
    model = YOLO(model_path)
    r = model.val(data=str(data_yaml), split="test", imgsz=IMGSZ,
                  conf=VAL_CONF, iou=VAL_IOU, device=DEVICE,
                  verbose=False, plots=False, save_json=False)
    out = {}
    # box.p / box.r / box.ap50 / box.ap are per-class arrays indexed by
    # ap_class_index. Following the Ultralytics default, P and R are taken at
    # the F1-maximizing confidence of the split being evaluated.
    p = r.box.p
    rc = r.box.r
    ap50 = r.box.ap50
    ap = r.box.ap
    idx = r.box.ap_class_index
    for i, c in enumerate(idx):
        cname = CLASS_NAMES[int(c)]
        P, R = float(p[i]), float(rc[i])
        out[cname] = {"P": P, "R": R, "mAP50": float(ap50[i]),
                      "mAP50_95": float(ap[i]), "shortfall": shortfall(P, R)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-root", default=str(WEIGHTS_ROOT))
    args = ap.parse_args()

    lazy_import()
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    # 1. symlink images/labels and build the test list
    lb_img = setup_images_labels_symlinks()
    abs_list, n = build_test_list_on_symlinks(lb_img)
    if n == 0:
        print("[ERR] empty test list; check LB_ROOT")
        return

    # 2. data.yaml pointing at the symlinked test list
    data = {"path": str(OUT_BASE / "lb"),
            "train": str(abs_list), "val": str(abs_list), "test": str(abs_list),
            "nc": 2, "names": {0: "sugar beet", 1: "weed"}}
    data_yaml = OUT_BASE / "lb_data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True)
    print(f"[SETUP] data.yaml -> {data_yaml}")

    # 3. zero-shot val for every discovered weight
    weights = discover_weights(args.weights_root)
    rows = []
    for m in MAIN_MODELS:
        for seed, path in sorted(weights.get(m, {}).items()):
            print(f"\n[EVAL] {m}_seed{seed} zero-shot on Lincoln Beet ...")
            try:
                res = eval_one(path, data_yaml)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"  failed: {e}")
                continue
            for cname, met in res.items():
                rows.append({"model": m, "seed": seed, "class": cname, **met})
                print(f"    {cname:10s} P={met['P']:.3f} R={met['R']:.3f} "
                      f"mAP50={met['mAP50']:.3f} shortfall={met['shortfall']:.3f}")

    # 4. per-seed rows (published as the 'ood_per_seed' sheet)
    per_seed_csv = OUT_BASE / "ood_per_seed.csv"
    with open(per_seed_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "seed", "class", "P", "R",
                                           "mAP50", "mAP50_95", "shortfall"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n[OUT] per-seed: {per_seed_csv}")

    # 5. aggregate mean +/- SD over seeds, per model x class.
    #    ddof=0 matches the in-distribution evaluation script and the SD
    #    values reported in Table V.
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in ["P", "R", "mAP50", "mAP50_95", "shortfall"]:
            agg[(r["model"], r["class"])][k].append(r[k])
    summary = []
    for (model, cls), d in agg.items():
        rec = {"model": model, "class": cls, "n_seed": len(d["P"])}
        for k in ["P", "R", "mAP50", "mAP50_95", "shortfall"]:
            arr = np.array(d[k])
            rec[f"{k}_mean"] = round(float(arr.mean()), 4)
            rec[f"{k}_std"] = round(float(arr.std(ddof=0)), 4)
        summary.append(rec)
    summary.sort(key=lambda x: (x["class"], x["model"]))

    sum_csv = OUT_BASE / "ood_summary.csv"
    cols = ["model", "class", "n_seed", "P_mean", "P_std", "R_mean", "R_std",
            "mAP50_mean", "mAP50_std", "mAP50_95_mean", "mAP50_95_std",
            "shortfall_mean", "shortfall_std"]
    with open(sum_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)
    print(f"[OUT] aggregated mean +/- SD: {sum_csv}\n")

    # 6. overall shortfall per model (sum over classes within a seed, then
    #    mean +/- SD over seeds) - the Table VI OOD column
    ov = defaultdict(lambda: defaultdict(float))
    for r in rows:
        ov[r["model"]][r["seed"]] += r["shortfall"]
    print("=" * 60)
    print("  Lincoln Beet, zero-shot overall shortfall (lower is better)")
    print("=" * 60)
    overall = []
    for model, seed_sum in ov.items():
        v = np.array(list(seed_sum.values()), dtype=float)
        overall.append((model, float(v.mean()), float(v.std(ddof=0)), len(v)))
    for model, mu, sd, ns in sorted(overall, key=lambda x: x[1]):
        print(f"    {model:10s} shortfall={mu:.4f} +/- {sd:.4f}  (n_seed={ns})")
    print("=" * 60)

    ov_csv = OUT_BASE / "ood_overall.csv"
    with open(ov_csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "n_seed", "overall_shortfall_mean",
                    "overall_shortfall_std"])
        for model, mu, sd, ns in sorted(overall, key=lambda x: x[1]):
            w.writerow([model, ns, round(mu, 4), round(sd, 4)])
    print(f"[OUT] overall: {ov_csv}")


if __name__ == "__main__":
    main()
