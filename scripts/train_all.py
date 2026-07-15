# -*- coding: utf-8 -*-
"""
PSB2023 unified training script -- one script for all experiments (15 model configs)
=================================================================
Each run produces two weights:
  - best.pt            (Ultralytics default, selected by overall mAP)
  - best_shortfall.pt  (selected by the full lexicographic shortfall criterion of
                         Supplementary S3.1: all-unit shortfall sum first, then 7 tie-breakers; tau=0.90)
  - shortfall_per_epoch.csv (per-epoch shortfall log, for review/plotting)

The FGCBAM family's alpha/gamma are set via external arguments (overriding the code default 0.5):
  main config = alpha 0.55 / gamma 0.20 (consistent with the paper)

-----------------------------------------------------------------
Model config list (--model choices):
  [main experiment, 3 seeds]
    baseline               plain YOLOv8x (mAP-selected, no FGCBAM params)
    cbam                   YOLOv8x + P3-CBAM
    eca                    YOLOv8x + P3-ECA
    ca                     YOLOv8x + P3-CoordAtt
    simam                  YOLOv8x + P3-SimAM
    fgcbam                 YOLOv8x + P3-FGCBAM (main config alpha0.55/gamma0.20)
  [structural ablation leave-one-out, 3 seeds] (params still use the main config)
    fgcbam_no_detail       remove the detail branch
    fgcbam_no_context      remove the context branch
    fgcbam_no_residual     remove the gamma-residual
  [insertion-position ablation, 1 or 3 seeds]
    fgcbam_p4              FGCBAM at P4
    fgcbam_p3p4           FGCBAM at P3+P4
  [head simplification]
    fgcbam_nop5            FGCBAM at P3, final P5 branch removed
  [parameter ablation (cross sampling; center 0.55/0.20 covered by fgcbam), 1 seed usually enough]
    fgcbam_a045            alpha=0.45, gamma=0.20
    fgcbam_a065            alpha=0.65, gamma=0.20
    fgcbam_g010            alpha=0.55, gamma=0.10
    fgcbam_g030            alpha=0.55, gamma=0.30

-----------------------------------------------------------------
Usage (single GPU):
  python train_all.py --model fgcbam --seeds 0 1 2

Multi-GPU parallel (one 8-GPU machine, select GPUs via CUDA_VISIBLE_DEVICES):
    CUDA_VISIBLE_DEVICES=0 nohup python train_all.py --model baseline          --seeds 0 1 2 > baseline.log  2>&1 &
    CUDA_VISIBLE_DEVICES=1 nohup python train_all.py --model cbam              --seeds 0 1 2 > cbam.log      2>&1 &
    CUDA_VISIBLE_DEVICES=2 nohup python train_all.py --model eca               --seeds 0 1 2 > eca.log       2>&1 &
    CUDA_VISIBLE_DEVICES=3 nohup python train_all.py --model ca                --seeds 0 1 2 > ca.log        2>&1 &
    CUDA_VISIBLE_DEVICES=4 nohup python train_all.py --model simam             --seeds 0 1 2 > simam.log     2>&1 &
    
    CUDA_VISIBLE_DEVICES=0 nohup python train_all.py --model fgcbam            --seeds 0 1 2 > fgcbam.log    2>&1 &
    CUDA_VISIBLE_DEVICES=1 nohup python train_all.py --model fgcbam_no_detail  --seeds 0 1 2 > nodetail.log  2>&1 &
    CUDA_VISIBLE_DEVICES=2 nohup python train_all.py --model fgcbam_no_context --seeds 0 1 2 > nocontext.log 2>&1 &
    CUDA_VISIBLE_DEVICES=3 nohup python train_all.py --model fgcbam_no_residual --seeds 0 1 2 > noresidual.log 2>&1 &
    CUDA_VISIBLE_DEVICES=4 nohup python train_all.py --model fgcbam_p4          --seeds 0 1 2     > p4.log         2>&1 &
    
    CUDA_VISIBLE_DEVICES=0 nohup python train_all.py --model fgcbam_p3p4        --seeds 0 1 2     > p3p4.log       2>&1 &
    CUDA_VISIBLE_DEVICES=1 nohup python train_all.py --model fgcbam_a045        --seeds 0 1 2     > a045.log       2>&1 &
    CUDA_VISIBLE_DEVICES=2 nohup python train_all.py --model fgcbam_a065        --seeds 0 1 2     > a065.log       2>&1 &
    CUDA_VISIBLE_DEVICES=3 nohup python train_all.py --model fgcbam_g010        --seeds 0 1 2     > g010.log       2>&1 &
    CUDA_VISIBLE_DEVICES=4 nohup python train_all.py --model fgcbam_g030        --seeds 0 1 2     > g030.log       2>&1 &
  (for steadier position/parameter ablations, change --seeds 0 to --seeds 0 1 2)

Set environment variables first (per machine):
  export DATASET_ROOT=/path/to/dataset
  export ULTRALYTICS_ROOT=/path/to/ultralytics_src   # the modified ultralytics (K=9 / CBAM fix / nc=2 / CA-SimAM-ECA with x scale)

Monitor progress:  tail -f fgcbam.log
"""

import argparse
import os
import re
import csv
import shutil
import sys
from pathlib import Path

# prefer the external ULTRALYTICS_ROOT; fall back to a fixed local source dir
ULTRALYTICS_ROOT_FIXED = os.environ.get("ULTRALYTICS_ROOT", "/path/to/ultralytics_src")
if ULTRALYTICS_ROOT_FIXED not in sys.path:
    sys.path.insert(0, ULTRALYTICS_ROOT_FIXED)
os.environ["ULTRALYTICS_ROOT"] = ULTRALYTICS_ROOT_FIXED

# avoid repeated warnings when the default config dir is not writable
os.environ.setdefault("YOLO_CONFIG_DIR", "/path/to/.ultralytics_config")

import yaml
import numpy as np
import torch
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================
def env_bool(name, default=False):
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}

DATASET_ROOT = Path(os.environ.get("DATASET_ROOT", "/path/to/dataset"))
DATA_YAML    = DATASET_ROOT / "data.yaml"
VAL_IMAGES   = DATASET_ROOT / "images" / "val"
ULTRALYTICS_ROOT = Path(os.environ.get("ULTRALYTICS_ROOT", "/path/to/ultralytics_src"))
PRETRAINED   = os.environ.get("PRETRAINED", "yolov8x.pt")
OUT_BASE     = Path(os.environ.get("OUT_BASE", "/path/to/runs"))

EPOCHS  = int(os.environ.get("EPOCHS", 200))
IMGSZ   = 640
BATCH   = int(os.environ.get("BATCH", 24))
WORKERS = int(os.environ.get("WORKERS", 8))
PATIENCE = int(os.environ.get("PATIENCE", 50))
CACHE = env_bool("CACHE", True)   # cache on by default; reduces repeated disk reads on high-RAM machines

# CUDA_VISIBLE_DEVICES renumbers the visible GPUs.
# e.g. with CUDA_VISIBLE_DEVICES=4, the process should use device=0, not device=4.
cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
DEVICE = 0 if torch.cuda.is_available() else "cpu"

CLASS_NAMES = ["sugarbeet", "weed"]          # id0=sugar beet, id1=weed
PREFIX_TO_SOURCE = {"G": "GoPro", "P": "Drone"}
SHORTFALL_THRESHOLD = 0.90                    # threshold 0.90

VAL_CONF = 0.001
VAL_IOU  = 0.6

CFG_DIR = ULTRALYTICS_ROOT / "ultralytics/cfg/models/v8"

# each model key -> (load kind, yaml file or None, FGCBAM switch override or None, alpha or None, gamma or None)
# load kind: "pt"=YOLO(pt) directly, "cfg"=YOLO(yaml).load(pt)
# FGCBAM switch override: [use_detail, use_context, use_residual], None=use yaml default
#   alpha/gamma = None means the model has no FGCBAM params (baseline/cbam/eca/ca/simam) or uses defaults
#   FGCBAM main config and all FGCBAM variants: alpha=0.55, gamma=0.2 (per the paper; external args override the code default 0.5)
MODEL_TABLE = {
    # ---- main-experiment baselines ----
    "baseline":            ("pt",  None,                      None,               None, None),
    "cbam":                ("cfg", "yolov8x_p3cbam.yaml",     None,               None, None),
    "eca":                 ("cfg", "yolov8x_p3ECA.yaml",      None,               None, None),
    "ca":                  ("cfg", "yolov8x_p3CA.yaml",       None,               None, None),
    "simam":               ("cfg", "yolov8x_p3SimAM.yaml",    None,               None, None),
    # ---- FGCBAM main config (alpha=0.55, gamma=0.2) ----
    "fgcbam":              ("cfg", "yolov8x_p3fgcbam.yaml",   None,               0.55, 0.20),
    # ---- structural ablation (leave-one-out); params still the main config ----
    "fgcbam_no_detail":    ("cfg", "yolov8x_p3fgcbam.yaml",   [False, True, True], 0.55, 0.20),
    "fgcbam_no_context":   ("cfg", "yolov8x_p3fgcbam.yaml",   [True, False, True], 0.55, 0.20),
    "fgcbam_no_residual":  ("cfg", "yolov8x_p3fgcbam.yaml",   [True, True, False], 0.55, 0.20),
    # ---- insertion-position ablation; params use the main config ----
    "fgcbam_p4":           ("cfg", "yolov8x_p4fgcbam.yaml",   None,               0.55, 0.20),
    "fgcbam_p3p4":         ("cfg", "yolov8x_p3p4fgcbam.yaml", None,               0.55, 0.20),
    # ---- head simplification: final P5 neck-and-detection branch removed ----
    "fgcbam_nop5":         ("cfg", "yolov8x_p3fgcbam_nop5.yaml", None,              0.55, 0.20),
    # ---- parameter ablation: cross sampling; center (0.55,0.20) already covered by fgcbam ----
    #   fix gamma=0.2, vary alpha in {0.45, 0.65}
    "fgcbam_a045":         ("cfg", "yolov8x_p3fgcbam.yaml",   None,               0.45, 0.20),
    "fgcbam_a065":         ("cfg", "yolov8x_p3fgcbam.yaml",   None,               0.65, 0.20),
    #   fix alpha=0.55, vary gamma in {0.1, 0.3}
    "fgcbam_g010":         ("cfg", "yolov8x_p3fgcbam.yaml",   None,               0.55, 0.10),
    "fgcbam_g030":         ("cfg", "yolov8x_p3fgcbam.yaml",   None,               0.55, 0.30),
}

# =========================================================
# utilities
# =========================================================
def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def source_of(stem):
    m = re.match(r"^([A-Za-z]+)\d+", stem)
    return PREFIX_TO_SOURCE.get(m.group(1)[0].upper(), "UNKNOWN") if m else "UNKNOWN"

def ensure_yaml_nc(cfg_path, nc):
    """Legacy: edits the original yaml in place. Not recommended for new code."""
    txt = cfg_path.read_text(encoding="utf-8")
    if re.search(r"^\s*nc\s*:", txt, re.M):
        txt = re.sub(r"^\s*nc\s*:.*$", f"nc: {nc}", txt, count=1, flags=re.M)
    else:
        txt = f"nc: {nc}\n" + txt
    cfg_path.write_text(txt, encoding="utf-8")

def prepare_model_yaml(model_key, cfg_path, fg_override):
    """
    Generate a temporary yaml for this run instead of editing the yaml in the
    ultralytics source, so concurrent multi-GPU/multi-process runs never modify
    the same config file.
    """
    txt = cfg_path.read_text(encoding="utf-8")

    # set the number of classes
    if re.search(r"^\s*nc\s*:", txt, re.M):
        txt = re.sub(r"^\s*nc\s*:.*$", f"nc: {len(CLASS_NAMES)}", txt, count=1, flags=re.M)
    else:
        txt = f"nc: {len(CLASS_NAMES)}\n" + txt

    # pin the model scale: once the temp yaml filename loses the "x" of yolov8x,
    # Ultralytics would default to the "n" scale.
    # e.g. yolov8x_p3cbam.yaml -> scale: x
    m_scale = re.search(r"yolov\d+([nslmx])", cfg_path.stem, re.I)
    if m_scale:
        scale = m_scale.group(1).lower()
        if re.search(r"^\s*scale\s*:", txt, re.M):
            txt = re.sub(r"^\s*scale\s*:.*$", f"scale: {scale}", txt, count=1, flags=re.M)
        else:
            txt = re.sub(r"(^\s*nc\s*:.*$)", rf"\1\nscale: {scale}", txt, count=1, flags=re.M)
        print(f"[cfg] forcing model scale={scale}, from={cfg_path.name}")

    # FGCBAM structural ablation: override use_detail / use_context / use_residual
    if fg_override is not None:
        d, c, r = fg_override

        def repl(mo):
            head = mo.group(1)
            return f"{head} {d}, {c}, {r}]"

        txt2, n = re.subn(
            r"(FGCBAM,\s*\[[^,]+,[^,]+,[^,]+,)\s*\w+,\s*\w+,\s*\w+\]",
            repl,
            txt,
        )
        if n == 0:
            print(f"[WARN] {model_key}: no FGCBAM switch line matched in yaml; structural ablation may be inactive: {cfg_path}")
        txt = txt2

    tmp_dir = OUT_BASE / "_model_cfgs"
    ensure_dir(tmp_dir)
    tmp = tmp_dir / f"{cfg_path.stem}_{model_key}_pid{os.getpid()}.yaml"
    tmp.write_text(txt, encoding="utf-8")
    return tmp

def build_val_source_lists(out_dir):
    """Split val by source into {source}.txt (lists of image paths)."""
    ensure_dir(out_dir)
    src_to_imgs = {}
    for img in sorted(VAL_IMAGES.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        src_to_imgs.setdefault(source_of(img.stem), []).append(str(img.resolve()))
    lists = {}
    for src, imgs in src_to_imgs.items():
        p = Path(out_dir) / f"{src}.txt"
        p.write_text("\n".join(imgs), encoding="utf-8")
        lists[src] = p
    return lists

def make_src_yaml(list_file, out_yaml):
    cfg = {"path": str(DATASET_ROOT.resolve()),
           "train": str(list_file.resolve()), "val": str(list_file.resolve()),
           "nc": len(CLASS_NAMES), "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

def calc_shortfall(p, r, thr=SHORTFALL_THRESHOLD):
    return max(0.0, thr - p) + max(0.0, thr - r)

# =========================================================
# Shortfall callback: each epoch computes the full lexicographic key (Supplementary S3.1)
# on val by source x class; if the key improves, save best_shortfall.pt
# =========================================================
class ShortfallSelector:
    """Select the best epoch by the full lexicographic criterion of Supplementary S3.1.

    Within each seed, every candidate epoch is described on the validation set by
    the ordered keys below; the best epoch is optimal on key 1, ties broken by
    key 2, and so on. "Qualified units" are the units outside the fixed
    deficient-unit set H = {Drone/weed, GoPro/weed}; here they are the two
    sugarbeet units. Keys (each direction noted so smaller is always better):
      1. all-unit shortfall sum                      (minimize)
      2. maximum single-unit shortfall               (minimize)
      3. qualified-unit mean min(P,R)                (maximize)
      4. qualified-unit mean (P+R)                   (maximize)
      5. qualified-unit mean F1                      (maximize)
      6. overall mAP@50                              (maximize)
      7. overall mAP@50-95                           (maximize)
      8. earlier epoch                               (prefer smaller epoch)
    """
    # units in the fixed deficient set H (everything else is "qualified")
    DEFICIENT_UNITS = {"Drone-weed", "GoPro-weed"}

    def __init__(self, save_dir, val_src_lists, work_dir):
        self.save_dir = Path(save_dir)
        self.val_src_lists = val_src_lists
        self.work_dir = Path(work_dir); ensure_dir(self.work_dir)
        self.best_key = None          # the lexicographic key tuple of the current best
        self.best_epoch = -1
        self.best_sum = float("inf")
        self.log_rows = []
        self.best_path = self.save_dir / "best_shortfall.pt"

    def on_fit_epoch_end(self, trainer):
        epoch = trainer.epoch
        # evaluate the current last.pt (the trainer saves last.pt each epoch)
        last = self.save_dir / "last.pt"
        if not last.exists():
            return
        try:
            m = YOLO(str(last))
        except Exception as e:
            print(f"[shortfall] epoch{epoch} failed to load last: {e}")
            return

        # per-unit (P, R, shortfall); overall mAP accumulated across sources
        unit_short = {}
        map50_vals, map5095_vals = [], []
        for src, lf in self.val_src_lists.items():
            # initialize each source x class unit to 0/0 so a missing class is still penalized, not skipped.
            for cname in CLASS_NAMES:
                unit_short[f"{src}-{cname}"] = (0.0, 0.0, calc_shortfall(0.0, 0.0))

            tmp_yaml = self.work_dir / f"{src}.yaml"
            make_src_yaml(lf, tmp_yaml)
            try:
                metrics = m.val(data=str(tmp_yaml), split="val", imgsz=IMGSZ,
                                batch=BATCH, workers=0, device=DEVICE,
                                conf=VAL_CONF, iou=VAL_IOU,
                                project=str(self.work_dir), name=f"tmp_{src}",
                                exist_ok=True, plots=False, save_json=False, verbose=False)
                box = metrics.box
                cls_idx = list(box.ap_class_index) if hasattr(box, "ap_class_index") else list(range(len(CLASS_NAMES)))
                for pos, c in enumerate(cls_idx):
                    c = int(c)
                    cname = CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)
                    p = float(box.p[pos]); r = float(box.r[pos])
                    sf = calc_shortfall(p, r)
                    unit_short[f"{src}-{cname}"] = (p, r, sf)
                # overall mAP for this source (averaged into the overall value below)
                map50_vals.append(float(box.map50))
                map5095_vals.append(float(box.map))
            except Exception as e:
                print(f"[shortfall] epoch{epoch} failed to evaluate {src}: {e}")
                return

        # ---- build the 8 lexicographic keys ----
        shortfalls = [sf for _, _, sf in unit_short.values()]
        all_sum = sum(shortfalls)                      # key 1
        max_single = max(shortfalls)                   # key 2

        # qualified units = units NOT in the deficient set H
        qual = [(u, p, r) for u, (p, r, sf) in unit_short.items() if u not in self.DEFICIENT_UNITS]
        n_q = len(qual) if qual else 1
        q_minPR = sum(min(p, r) for _, p, r in qual) / n_q            # key 3
        q_sumPR = sum((p + r) for _, p, r in qual) / n_q             # key 4
        q_f1 = sum((2 * p * r / (p + r) if (p + r) > 0 else 0.0)
                   for _, p, r in qual) / n_q                         # key 5
        overall_map50 = sum(map50_vals) / len(map50_vals) if map50_vals else 0.0     # key 6
        overall_map5095 = sum(map5095_vals) / len(map5095_vals) if map5095_vals else 0.0  # key 7

        # a lexicographic key tuple where SMALLER is better on every entry
        # (negate the maximize-keys; key 8 uses +epoch so earlier epochs win ties)
        key = (all_sum,            # 1 minimize
               max_single,         # 2 minimize
               -q_minPR,           # 3 maximize
               -q_sumPR,           # 4 maximize
               -q_f1,              # 5 maximize
               -overall_map50,     # 6 maximize
               -overall_map5095,   # 7 maximize
               epoch)              # 8 earlier epoch preferred

        row = {"epoch": epoch, "all_unit_shortfall_sum": all_sum,
               "max_single_shortfall": round(max_single, 4),
               "qual_min_PR": round(q_minPR, 4), "qual_sum_PR": round(q_sumPR, 4),
               "qual_F1": round(q_f1, 4),
               "overall_mAP50": round(overall_map50, 4),
               "overall_mAP50_95": round(overall_map5095, 4)}
        for u, (p, r, sf) in unit_short.items():
            row[f"{u}_P"] = round(p, 4); row[f"{u}_R"] = round(r, 4); row[f"{u}_sf"] = round(sf, 4)
        self.log_rows.append(row)

        if self.best_key is None or key < self.best_key:
            self.best_key = key
            self.best_epoch = epoch
            self.best_sum = all_sum
            shutil.copy2(last, self.best_path)
            print(f"[shortfall] epoch{epoch} new best (lexicographic) "
                  f"shortfall_sum={all_sum:.4f} -> saved best_shortfall.pt")

    def dump_log(self):
        if not self.log_rows:
            return
        keys = sorted({k for row in self.log_rows for k in row})
        keys = ["epoch", "all_unit_shortfall_sum"] + [k for k in keys if k not in ("epoch", "all_unit_shortfall_sum")]
        csv_path = self.save_dir / "shortfall_per_epoch.csv"
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in self.log_rows:
                w.writerow(r)
        print(f"[shortfall] per-epoch log: {csv_path}")
        print(f"[shortfall] best epoch={self.best_epoch}, shortfall_sum={self.best_sum:.4f}")

# =========================================================
# build model
# =========================================================
def apply_alpha_gamma(model, alpha, gamma):
    """Iterate over all FGSpatialAttention modules and override their initial alpha/gamma via set_alpha/set_gamma (per the paper)."""
    if alpha is None and gamma is None:
        return 0, 0
    n_a = n_g = 0
    for m in model.model.modules():
        if hasattr(m, "set_alpha") and alpha is not None and hasattr(m, "alpha_raw"):
            m.set_alpha(alpha); n_a += 1
        if hasattr(m, "set_gamma") and gamma is not None and hasattr(m, "gamma_raw"):
            m.set_gamma(gamma); n_g += 1
    print(f"[param] set alpha={alpha}({n_a} sites), gamma={gamma}({n_g} sites)")
    if alpha is not None and n_a == 0:
        print("[WARN] alpha was specified but no settable alpha_raw/set_alpha was found; parameter ablation may be inactive")
    if gamma is not None and n_g == 0:
        print("[WARN] gamma was specified but no settable gamma_raw/set_gamma was found; parameter ablation may be inactive")
    return n_a, n_g

def build_model(model_key):
    load_kind, yaml_name, fg_override, alpha, gamma = MODEL_TABLE[model_key]
    if load_kind == "pt":
        return YOLO(PRETRAINED)

    cfg_path = CFG_DIR / yaml_name
    if not cfg_path.exists():
        raise FileNotFoundError(f"model yaml not found: {cfg_path}")

    # generate a per-run yaml; keeps the source config clean and avoids concurrent writes to the same yaml
    run_cfg = prepare_model_yaml(model_key, cfg_path, fg_override)
    print(f"[cfg] using model config: {run_cfg}")

    model = YOLO(str(run_cfg)).load(PRETRAINED)

    # externally set alpha/gamma (per the paper; overrides the code default 0.5)
    apply_alpha_gamma(model, alpha, gamma)
    return model

# =========================================================
# train one seed
# =========================================================
def train_one(model_key, seed, val_src_lists):
    run_name = f"{model_key}_seed{seed}"
    out_dir = OUT_BASE / run_name
    print("\n" + "=" * 80)
    print(f"[TRAIN] model={model_key} seed={seed}  threshold={SHORTFALL_THRESHOLD}")
    print(f"[TRAIN] device: {DEVICE} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')})")
    print(f"[TRAIN] cache={CACHE}, workers={WORKERS}, batch={BATCH}, epochs={EPOCHS}")
    print("=" * 80)

    model = build_model(model_key)

    save_dir = OUT_BASE / "train" / run_name / "weights"
    selector = ShortfallSelector(
        save_dir=OUT_BASE / "train" / run_name / "weights",
        val_src_lists=val_src_lists,
        work_dir=OUT_BASE / "train" / run_name / "sf_tmp",
    )
    # register the callback
    model.add_callback("on_fit_epoch_end", selector.on_fit_epoch_end)

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
        workers=WORKERS, device=DEVICE, seed=seed,
        patience=PATIENCE, amp=True, cache=CACHE,
        optimizer="AdamW", lr0=0.01, lrf=0.01, momentum=0.937,
        weight_decay=0.0005, warmup_epochs=3.0, cos_lr=False, close_mosaic=10,
        project=str(OUT_BASE / "train"), name=run_name, exist_ok=True,
        plots=True, verbose=True,
    )
    selector.dump_log()

    best_map = OUT_BASE / "train" / run_name / "weights" / "best.pt"
    best_sf  = OUT_BASE / "train" / run_name / "weights" / "best_shortfall.pt"
    print(f"[DONE] {run_name}")
    print(f"  mAP-best      : {best_map} (exists={best_map.exists()})")
    print(f"  shortfall-best: {best_sf} (exists={best_sf.exists()})")

# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODEL_TABLE.keys()))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    assert DATA_YAML.exists(), f"data.yaml not found: {DATA_YAML}"
    ensure_dir(OUT_BASE)
    val_src_lists = build_val_source_lists(OUT_BASE / "_val_src_lists")
    print(f"val by source: " + ", ".join(f"{k}={sum(1 for _ in open(v))} imgs" for k, v in val_src_lists.items()))
    print(f"current device: {DEVICE}")

    for seed in args.seeds:
        train_one(args.model, seed, val_src_lists)

    print("\nall done:", args.model, "seeds", args.seeds)

if __name__ == "__main__":
    main()