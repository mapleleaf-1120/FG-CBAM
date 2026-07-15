# Installing the FG-CBAM changes onto Ultralytics YOLOv8

FG-CBAM is implemented as a small set of modifications to Ultralytics YOLOv8
**v8.4.27**. This folder ships only the files we changed, not the whole
framework. Reproduce the environment in either of two ways.

## What was modified

Three source files (relative to the `ultralytics/` package):

| File | Change |
|------|--------|
| `nn/modules/conv.py`     | adds `class FGCBAM` (the module) and the comparison attention blocks (ECA, SimAM, CoordAtt) |
| `nn/modules/__init__.py` | registers/exports FGCBAM, ECA, SimAM, CoordAtt |
| `nn/tasks.py`            | wires FGCBAM into the model parse graph |

Plus eight model configs under `cfg/models/v8/`:
`yolov8x_p3fgcbam.yaml`, `yolov8x_p3fgcbam_nop5.yaml`, `yolov8x_p3p4fgcbam.yaml`,
`yolov8x_p4fgcbam.yaml` (FG-CBAM placements), and `yolov8x_p3cbam.yaml`,
`yolov8x_p3ECA.yaml`, `yolov8x_p3CA.yaml`, `yolov8x_p3SimAM.yaml` (comparison models).

## Option A — copy the files (simplest)

```bash
pip install ultralytics==8.4.27
# locate the installed package
python -c "import ultralytics, os; print(os.path.dirname(ultralytics.__file__))"
# then copy the contents of modified_files/ over that ultralytics/ directory,
# preserving the sub-paths (nn/modules/conv.py -> <pkg>/nn/modules/conv.py, etc.)
cp -r modified_files/* <path-printed-above>/
```

The eight yaml configs go to `<pkg>/cfg/models/v8/`.

## Option B — apply the patch (against a source checkout)

```bash
git clone https://github.com/ultralytics/ultralytics.git
cd ultralytics
git checkout v8.4.27          # tag for 8.4.27
git apply /path/to/fgcbam.patch
pip install -e .
# copy the eight yaml configs into ultralytics/cfg/models/v8/
cp /path/to/modified_files/cfg/models/v8/*.yaml ultralytics/cfg/models/v8/
```

`fgcbam.patch` is a unified diff of the three source files against the stock
v8.4.27 sources.

## Verify

```python
from ultralytics import YOLO
from ultralytics.nn.modules.conv import FGCBAM
m = YOLO("yolov8x_p3fgcbam.yaml")
assert any(isinstance(mod, FGCBAM) for mod in m.model.modules())
print("FG-CBAM ready")
```

Training and evaluation then use the scripts in `../scripts/` (see the top-level
`README.md`).
