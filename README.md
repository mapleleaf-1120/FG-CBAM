# FG-CBAM: Fine-Grained CBAM and a Shortfall Metric for Deployment-Oriented Weed Detection in Sugar Beet

Code and analysis scripts accompanying the paper. This repository lets you reproduce
the FG-CBAM module, the shortfall metric and its epoch-selection rule, the main
training/evaluation runs, and every statistical figure and table in the paper.

## Repository layout

```
fg-cbam/
├── ultralytics-patch/         FG-CBAM changes to Ultralytics YOLOv8 v8.4.27
│   ├── INSTALL.md             how to apply them (copy files or git apply)
│   ├── fgcbam.patch           unified diff of the 3 modified source files
│   └── modified_files/        changed files + 8 model yaml configs
│       ├── nn/modules/conv.py       >>> FGCBAM module (class FGCBAM) <<<
│       ├── nn/modules/__init__.py   FGCBAM registration
│       ├── nn/tasks.py              FGCBAM wiring into the parse graph
│       └── cfg/models/v8/*.yaml     4 FG-CBAM + 4 comparison configs
├── scripts/                   Training, evaluation, and data-analysis scripts
├── figures/                   Plotting code for all statistical figures
└── data/                      Where to put datasets and result files (see data/README.md)
```

## The core contribution

- **FG-CBAM module** — `ultralytics-patch/modified_files/nn/modules/conv.py`, `class FGCBAM`.
  Reconstructs CBAM's spatial branch: a **detail branch** (DW 3×3 → DW 1×9 → DW 9×1),
  a **context branch** (dilated DW 3×3), a **constrained α** mix, and a
  **constrained γ-residual** modulation. Channel attention is left unchanged.
- **Shortfall metric + epoch-selection rule** — `scripts/train_all.py`.
  Each run saves two weights: `best.pt` (default mAP rule) and `best_shortfall.pt`
  (per source×class shortfall sum at τ=0.90), plus `shortfall_per_epoch.csv`.
- **Test-split evaluation** — `scripts/eval_viz_test.py` (in-distribution, per
  source×class unit) and `scripts/ood_lincolnbeet_eval.py` (zero-shot external
  site). Both produce the per-seed rows behind every reported table.

## Environment

```
python >= 3.9
pip install -r requirements.txt
pip install ultralytics==8.4.27
# then apply the FG-CBAM changes (see ultralytics-patch/INSTALL.md):
#   either copy ultralytics-patch/modified_files/* over the installed package,
#   or git apply ultralytics-patch/fgcbam.patch on a v8.4.27 source checkout.
```

## Data

Two public datasets (not redistributed here — download and cite the originals):

- **PaimioSB2023** — https://doi.org/10.5281/zenodo.10716274
- **Lincoln Beet** — https://github.com/LAR/lincolnbeet_dataset

See `data/README.md` for the expected folder layout. Personal paths in the scripts
have been replaced by placeholders like `/path/to/PaimioSB2023/images`; edit them (or
pass the corresponding `--root` / `--labels` arguments) to point at your local copies.

## Reproducing the paper

**1. Prepare the dataset split**
```
python scripts/split_dataset.py            # two-source split of PaimioSB2023
python scripts/clean_boxes.py              # drop degenerate (<1 px) boxes
python scripts/audit_gt_boxes.py --root /path/to/psb2023_yolo --split test
```

**2. Train**
```
python scripts/train_all.py --model baseline --seeds 0 1 2   # YOLOv8x baseline
python scripts/train_all.py --model fgcbam   --seeds 0 1 2   # FG-CBAM main config
python scripts/train_all.py --model fgcbam_nop5 --seeds 0 1 2   # P5 head removed
python scripts/train_all.py                # all 16 configurations, 3 seeds
```
Each run writes both weight files described above plus `shortfall_per_epoch.csv`.
Training-time validation runs on the **validation** split only; the test split is
never touched during training.

**2b. Evaluate on the held-out test split** (Tables I-IV, Table VI ID columns)
```
python scripts/eval_viz_test.py --task eval --weights-root /path/to/runs
```
Scans `--weights-root` recursively, infers model and seed from the run directory
name (`fgcbam_seed0/weights/best_shortfall.pt`), and evaluates every weight per
source x class unit. All 16 configurations, including `fgcbam_nop5`, are handled
by this one script. Emits the per-seed, per-unit rows published as the
`main_per_seed` sheet of `data/FG-CBAM_results.xlsx`.

**2c. External validation** (Table V, Table VI OOD columns, Figure 10)
```
export LB_ROOT=/path/to/all_fields_lincolnbeet
python scripts/ood_lincolnbeet_eval.py --weights-root /path/to/runs
```
Zero-shot transfer of the 6 attention models x 3 seeds to the Lincoln Beet test
split, with no fine-tuning. Emits the rows published as the `ood_per_seed` sheet.

Precision and recall in all evaluations are read at the F1-maximizing confidence
of the split being evaluated (the Ultralytics default); tau = 0.90 is a fixed
compliance target applied to those values, not a fixed detector confidence.

**3. Dataset / mechanism statistics (Tables and Figure data)**
```
python scripts/count_instances.py     --root /path/to/psb2023_yolo   # Table 1
python scripts/scale_for_fig2.py      --root /path/to/psb2023_yolo   # Figure 2 data
python scripts/export_p3_sizes.py     --labels /path/to/labels       # Figure 4 data
python scripts/kernel_analysis.py                                    # kernel design (§2.4)
python scripts/intraclass_variance.py                                # §4.2 evidence
python scripts/lb_scale_stats.py      /path/to/lincoln_beet          # external scale stats
python scripts/mechanism_tables.py                                   # OTR / TBC / Pearson (S5)
```

**4. Figures**
```
cd figures
python run_all.py     # regenerates Figure 2,4,5,6,7,8,9,10,11,12,13 into figures/out/
```
`figures/dataio.py` reads the consolidated workbook `data/FG-CBAM_results.xlsx`
(sheets: main_per_seed, ood_per_seed, dataset_scale, gradcam_OTR, three_branch),
plus `data/per_box_p3_sizes.csv` and `data/psb_morphology.json`. Figures 7 and 13
additionally read their qualitative image strips from `figures/inputs/` (see the
file headers).

## Notes

- The bundled Ultralytics is a modified copy; only `conv.py`, `nn/modules/__init__.py`,
  and `nn/tasks.py` carry FG-CBAM changes, plus the four `*fgcbam*.yaml` configs.
- Figure 11's latency bar is derived as 1/FPS from the reported frame-rate change;
  see `figures/fig11.py`.


## Note on the framework changes

FG-CBAM is implemented as a small set of changes to Ultralytics YOLOv8
**v8.4.27**. The patch modifies only `nn/modules/conv.py`,
`nn/modules/__init__.py`, and `nn/tasks.py`, together with eight model YAML
configurations under `cfg/models/v8/`. See `ultralytics-patch/INSTALL.md` for
installation instructions.


## License

Code in `scripts/` and `figures/` is released under the MIT License (see `LICENSE`).
Ultralytics YOLOv8 itself is under AGPL-3.0; the files in
`ultralytics-patch/modified_files/` are derivative of it and carry that same license.
