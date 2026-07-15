# -*- coding: utf-8 -*-
"""
============================================================================
Quantitative mechanism-metric summary tables -- whole-sample, all-seed mean+/-SD
============================================================================
Following the S5 structure of the paper, produces two outputs:

Output 1 - detail/context Pearson r (FG-CBAM only)
  rows: Group(Overall / GoPro / Drone)
  col:  Pearson r (detail, context)  -- whole-image correlation between the two branches

Table 2 - Grad-CAM (Baseline / CBAM / FG-CBAM, three columns)
  rows: Group(Overall / Complex) x Metric(bottom-20 / mean / top-20 OTR)
  cols: Baseline | CBAM | FG-CBAM

Key settings:
  - DIR_TO_REAL maps each result directory to the model it contains
  - OTR computed only for baseline/cbam/fgcbam
  - only images with >=5 objects of the analysed class are used (Suppl. S5.5)
  - Pearson r computed only for fgcbam (detail vs context branch)
  - Group: Overall = all test; Complex = Drone source (the complex unit)
  - all 3 seeds used, aggregated to mean+/-SD by seed (no cherry-picking of images or seeds)

Usage:
  export DATASET_ROOT=/path/to/dataset
  export ULTRALYTICS_ROOT=/path/to/ultralytics_src
  export WEIGHTS_ROOT=/path/to/weights
  python mechanism_tables.py
============================================================================
"""
import os, sys, re, csv, argparse
from pathlib import Path
from collections import defaultdict

ULTRALYTICS_ROOT = os.environ.get("ULTRALYTICS_ROOT", "/path/to/ultralytics_src")
if ULTRALYTICS_ROOT not in sys.path:
    sys.path.insert(0, ULTRALYTICS_ROOT)
os.environ.setdefault("YOLO_CONFIG_DIR", "/path/to/.ultralytics_config")

DATASET_ROOT = Path(os.environ.get("DATASET_ROOT", "/path/to/dataset"))
TEST_IMAGES  = DATASET_ROOT / "images" / "test"
TEST_LABELS  = DATASET_ROOT / "labels" / "test"
WEIGHTS_ROOT = Path(os.environ.get("WEIGHTS_ROOT", "/path/to"))
OUT_BASE     = Path(os.environ.get("OUT_BASE", "/path/to/runs")) / "metrics_tables"

CLASS_NAMES = ["sugarbeet", "weed"]
WEED_CLASS = 1
PREFIX_TO_SOURCE = {"G": "GoPro", "P": "Drone"}
COMPLEX_SOURCE = "Drone"          # the complex unit = Drone source
IMGSZ = 640
WEIGHT_FILE = "best_shortfall.pt"
OTR_MODELS = ["baseline", "cbam", "fgcbam"]
# Map each result directory to the model it contains.
# Verify your run directories are named for the model they actually contain.
DIR_TO_REAL = {"fgcbam": "fgcbam", "baseline": "baseline", "cbam": "cbam"}
SEED_RE = re.compile(r"^(?P<model>.+?)_seed(?P<seed>\d+)$", re.IGNORECASE)

torch = YOLO = np = Image = Detect = FGSpatialAttention = None
DEVICE = "cpu"


def lazy_import():
    global torch, YOLO, np, Image, Detect, FGSpatialAttention, DEVICE
    import torch as _t; torch = _t
    import numpy as _np; np = _np
    from ultralytics import YOLO as _Y; YOLO = _Y
    from ultralytics.nn.modules.head import Detect as _D; Detect = _D
    from ultralytics.nn.modules.conv import FGSpatialAttention as _F; FGSpatialAttention = _F
    from PIL import Image as _I; Image = _I
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[CFG] device={DEVICE}")


def source_of(stem):
    m = re.match(r"^([A-Za-z]+)\d+", stem)
    return PREFIX_TO_SOURCE.get(m.group(1)[0].upper(), "UNKNOWN") if m else "UNKNOWN"


def read_gt(stem, W, H):
    lbl = TEST_LABELS / f"{stem}.txt"
    boxes = []
    if not lbl.exists():
        return boxes
    for line in lbl.read_text().strip().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c, xc, yc, w, h = int(float(p[0])), *map(float, p[1:5])
        boxes.append((c, (xc-w/2)*W, (yc-h/2)*H, (xc+w/2)*W, (yc+h/2)*H))
    return boxes


def discover(root):
    """Return {real_model: {seed: path}}, already remapped via DIR_TO_REAL."""
    root = Path(root)
    out = defaultdict(dict)
    seen = set()
    for wp in root.rglob(WEIGHT_FILE):
        m = SEED_RE.match(wp.parent.parent.name)
        if not m:
            continue
        dirmodel = m.group("model")
        if dirmodel not in DIR_TO_REAL:
            continue
        real = DIR_TO_REAL[dirmodel]
        seed = int(m.group("seed"))
        if (real, seed) in seen:
            continue
        seen.add((real, seed))
        out[real][seed] = str(wp)
    return out


# ===================== Grad-CAM =====================
class GradCAM:
    def __init__(self, yolo):
        self.model = yolo.model.to(DEVICE); self.model.eval()
        self.feat = self.grad = None
        self.detect = None
        for mod in self.model.modules():
            if isinstance(mod, Detect):
                self.detect = mod
        self.detect.register_forward_pre_hook(self._save)

    def _save(self, module, inp):
        p3 = inp[0][0]
        p3.requires_grad_(True); p3.retain_grad()
        self.feat = p3
        p3.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, t, target=WEED_CLASS):
        """target: which class to backprop for the CAM (weed=1, sugarbeet=0)."""
        self.feat = self.grad = None
        self.model.zero_grad()
        with torch.enable_grad():
            _ = self.model(t)
            score = self.detect.cv3[0](self.feat)[:, target].sum()
            score.backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.feat).sum(1, keepdim=True))[0, 0]
        return cam.detach().cpu().numpy()


def preprocess(img_path):
    import cv2
    im0 = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = im0.shape[:2]
    im = cv2.resize(im0, (IMGSZ, IMGSZ))
    t = torch.from_numpy(im).float().permute(2, 0, 1).unsqueeze(0).to(DEVICE) / 255.0
    return t, (W, H)


MIN_OBJ_PER_IMAGE = 5   # paper (Suppl. S5.5): only images with >=5 objects of the analysed class


def otr_metrics(cam, gt, W, H, target_cls):
    """OTR per Suppl. S5.5 / Eq. (4).

    OTR(i) = sum of CAM values inside box i / whole-map sum (floored at 1e-9).
    Returns (mean_otr, bottom20_otr, top20_otr), or (None, None, None) if the
    image has fewer than MIN_OBJ_PER_IMAGE objects of the analysed class.
    """
    ch, cw = cam.shape
    sx, sy = cw / W, ch / H
    total = float(cam.sum())            # whole-map ENERGY (sum), not mean
    total = max(total, 1e-9)            # floor per S5.5
    otrs = []
    for (c, x1, y1, x2, y2) in gt:
        if c != target_cls:
            continue
        xi1, yi1 = max(0, int(x1*sx)), max(0, int(y1*sy))
        xi2, yi2 = min(cw, int(np.ceil(x2*sx))), min(ch, int(np.ceil(y2*sy)))
        if xi2 > xi1 and yi2 > yi1:     # clipped box spans >=1 cell
            otrs.append(float(cam[yi1:yi2, xi1:xi2].sum()) / total)
    if len(otrs) < MIN_OBJ_PER_IMAGE:   # S5.5 inclusion rule
        return None, None, None
    otrs = np.array(sorted(otrs))
    k = max(1, int(np.floor(0.2 * len(otrs))))    # floor(0.2N), min 1
    return (float(otrs.mean()),
            float(otrs[:k].mean()),     # bottom-20
            float(otrs[-k:].mean()))    # top-20


# ===================== three branches =====================
def get_fg_mod(model):
    for _, mod in model.model.named_modules():
        if isinstance(mod, FGSpatialAttention):
            return mod
    return None


def fuse_map(mod, feat):
    with torch.no_grad():
        return torch.sigmoid(mod.fuse(feat))[0, 0].cpu().numpy()


def three_branch(model, img_path):
    """Return single-channel (context_map, detail_map, mixed_map)."""
    mod = get_fg_mod(model)
    if mod is None:
        return None
    mod._save_maps = True
    t, _ = preprocess(img_path)
    with torch.no_grad():
        model.model(t)
    if mod.last_context is None:
        mod._save_maps = False
        return None
    c = fuse_map(mod, mod.last_context)
    d = fuse_map(mod, mod.last_detail)
    mx = fuse_map(mod, mod.last_mixed)
    mod._save_maps = False
    return c, d, mx


def pearson(a, b):
    af, bf = a.ravel()-a.mean(), b.ravel()-b.mean()
    return float((af*bf).sum() / (np.sqrt((af**2).sum())*np.sqrt((bf**2).sum())+1e-9))


def find_fgcbam_weights(root):
    """Locate weights by module content: directly find checkpoints that
    actually contain an FGSpatialAttention module, independent of directory
    naming. Returns {seed: path}."""
    root = Path(root)
    out = {}
    for wp in root.rglob(WEIGHT_FILE):
        m = SEED_RE.match(wp.parent.parent.name)
        if not m:
            continue
        seed = int(m.group("seed"))
        if seed in out:
            continue
        try:
            model = YOLO(str(wp)).model
            has_fg = any(isinstance(mod, FGSpatialAttention) for mod in model.modules())
            del model
        except Exception:
            continue
        if has_fg:
            out[seed] = str(wp)
    return out


def agg_mean_std(vals):
    a = np.array([v for v in vals if v is not None])
    if len(a) == 0:
        return None, None
    return float(a.mean()), float(a.std(ddof=0)) if len(a) > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-root", default=str(WEIGHTS_ROOT))
    ap.add_argument("--skip-table2", action="store_true",
                    help="skip Table 2 (Grad-CAM, slow); only run the Pearson r step")
    args = ap.parse_args()
    lazy_import()
    OUT_BASE.mkdir(parents=True, exist_ok=True)

    weights = discover(args.weights_root)
    print("[WEIGHTS] (remapped to true identities)")
    for m in OTR_MODELS:
        print(f"    {m:10s} seeds={sorted(weights.get(m, {}))}")

    imgs = sorted([p for p in TEST_IMAGES.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    # read GT + source for every image (no pre-filter; Overall needs all 4 units)
    all_imgs = []
    for img in imgs:
        from PIL import Image as _I
        with _I.open(img) as im:
            W, H = im.size
        gt = read_gt(img.stem, W, H)
        src = source_of(img.stem)
        if gt and src in ("GoPro", "Drone"):
            all_imgs.append((img, gt, W, H, src))
    print(f"[DATA] usable images: {len(all_imgs)} / {len(imgs)}")

    # the 4 units: (source, class name, class id)
    UNITS = [("GoPro", "sugarbeet", 0), ("GoPro", "weed", 1),
             ("Drone", "sugarbeet", 0), ("Drone", "weed", 1)]
    UNIT_KEYS = [f"{s}-{c}" for (s, c, _) in UNITS]

    def collapse(model_seed_dict):
        seed_means = []
        for seed, vals in model_seed_dict.items():
            if vals:
                seed_means.append(np.mean(vals))
        return agg_mean_std(seed_means)

    GROUPS2 = ["Overall"] + UNIT_KEYS
    rows2 = []
    if args.skip_table2:
        print("\n[TABLE2] skipped (--skip-table2); reading the saved csv...")
        p2 = OUT_BASE / "table2_gradcam_OTR.csv"
        if p2.exists():
            import csv as _csv
            with open(p2, encoding="utf-8-sig") as fh:
                rows2 = list(_csv.DictReader(fh))
    else:
        print("\n[TABLE2] Grad-CAM OTR (baseline/cbam/fgcbam), Overall + 4 units ...")
        otr_data = {g: {mt: {m: defaultdict(list) for m in OTR_MODELS}
                        for mt in ["mean_otr", "bottom20", "top20"]}
                    for g in GROUPS2}
        for m in OTR_MODELS:
            for seed, path in sorted(weights.get(m, {}).items()):
                gc = GradCAM(YOLO(path))
                for (img, gt, W, H, src) in all_imgs:
                    t, _ = preprocess(img)
                    for cls_id in (0, 1):
                        unit_key = f"{src}-{CLASS_NAMES[cls_id]}"
                        if unit_key not in UNIT_KEYS:
                            continue
                        cam = gc(t, target=cls_id)
                        mo, b20, t20 = otr_metrics(cam, gt, W, H, cls_id)
                        if mo is None:
                            continue
                        for g in (unit_key, "Overall"):
                            otr_data[g]["mean_otr"][m][seed].append(mo)
                            otr_data[g]["bottom20"][m][seed].append(b20)
                            otr_data[g]["top20"][m][seed].append(t20)
                print(f"    {m}_seed{seed} done")

        for g in GROUPS2:
            for mt, label in [("bottom20", "bottom-20 OTR"), ("mean_otr", "mean OTR"), ("top20", "top-20 OTR")]:
                row = {"Group": g, "Metric": label}
                for m in OTR_MODELS:
                    mean, std = collapse(otr_data[g][mt][m])
                    row[m] = f"{mean:.3f}+/-{std:.3f}" if mean is not None else "-"
                rows2.append(row)
        with open(OUT_BASE / "table2_gradcam_OTR.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["Group", "Metric", "baseline", "cbam", "fgcbam"])
            w.writeheader(); w.writerows(rows2)
        print(f"[OUT] {OUT_BASE/'table2_gradcam_OTR.csv'}")

    # ========== Pearson r between the detail and context branches, by Overall + 2 sources ==========
    # attention maps are whole-image level, so they can only be split by source
    # (Drone/GoPro). Pearson r is the whole-image Context/Detail correlation.
    GROUPS1 = ["Overall", "GoPro", "Drone"]
    print("\n[PEARSON] detail/context correlation (FG-CBAM only), Overall + 2 sources ...")
    pr_data = {g: defaultdict(list) for g in GROUPS1}
    # locate weights by module content: checkpoints that truly contain the FGCBAM module
    fg_weights = find_fgcbam_weights(args.weights_root)
    print(f"    true FG-CBAM weights seeds={sorted(fg_weights)}")
    for seed, path in sorted(fg_weights.items()):
        model = YOLO(path)
        model.model.to(DEVICE)          # move to GPU to avoid cpu/cuda mismatch
        for (img, gt, W, H, src) in all_imgs:
            res = three_branch(model, img)
            if res is None:
                continue
            c, d, mx = res
            r = pearson(c, d)
            for g in ("Overall", src):
                pr_data[g][seed].append(r)
        print(f"    fgcbam_seed{seed} done")

    rows1 = []
    for g in GROUPS1:
        mean, std = collapse(pr_data[g])
        rows1.append({"Group": g,
                      "Pearson_r (detail, context)": f"{mean:.3f}+/-{std:.3f}" if mean is not None else "-"})
    with open(OUT_BASE / "branch_pearson.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["Group", "Pearson_r (detail, context)"])
        w.writeheader(); w.writerows(rows1)
    print(f"[OUT] {OUT_BASE/'branch_pearson.csv'}")

    # ---------------- print ----------------
    print("\n" + "="*60)
    print("Detail/context Pearson r (FG-CBAM) -- whole-sample mean+/-SD, Overall + 2 sources")
    print("="*60)
    print(f"{'Group':9s} {'Pearson r (detail, context)':28s}")
    for r in rows1:
        print(f"{r['Group']:9s} {r['Pearson_r (detail, context)']:28s}")
    print("\n" + "="*74)
    print("Table 2 - Grad-CAM OTR -- whole-sample mean+/-SD, Overall + 4 units")
    print("="*74)
    print(f"{'Group':18s} {'Metric':16s} {'Baseline':15s} {'CBAM':15s} {'FG-CBAM':15s}")
    for r in rows2:
        print(f"{r['Group']:18s} {r['Metric']:16s} "
              f"{r['baseline']:15s} {r['cbam']:15s} {r['fgcbam']:15s}")
    print("="*74)
    print("Note: computed over all images and all 3 seeds, no cherry-picking of images or seeds")
    print("  Table 2: each unit computes OTR over its own class; Pearson r is whole-image detail/context correlation")


if __name__ == "__main__":
    main()