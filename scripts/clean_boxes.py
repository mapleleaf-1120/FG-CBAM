from pathlib import Path

# ============ Edit this to your path ============
LBL_DIR = Path(r"/path/to/PaimioSB2023/labels_clean")
IMG_W, IMG_H = 1280, 1280          # PSB2023 image size
MIN_PIXELS = 1.0                   # a box whose width or height is below this (px) is degenerate
WRITE_CLEANED = True               # set False to only report; set True to actually clean
# ================================================

lbl_files = [p for p in LBL_DIR.rglob("*.txt")
             if p.name.lower() not in {"labels.txt", "classes.txt"}]

total = 0
bad = 0
bad_examples = []
files_with_bad = 0

for lbl in lbl_files:
    lines = lbl.read_text().splitlines()
    good_lines = []
    file_had_bad = False
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            if line.strip():   # non-empty but malformed
                bad += 1; file_had_bad = True
            continue
        total += 1
        try:
            w_px = float(parts[3]) * IMG_W
            h_px = float(parts[4]) * IMG_H
        except ValueError:
            bad += 1; file_had_bad = True
            continue
        # degenerate-box test: width or height too small
        if w_px < MIN_PIXELS or h_px < MIN_PIXELS:
            bad += 1; file_had_bad = True
            if len(bad_examples) < 15:
                bad_examples.append((lbl.name, line.strip(), f"{w_px:.2f}x{h_px:.2f}px"))
            continue
        good_lines.append(line)
    if file_had_bad:
        files_with_bad += 1
    # only write back when confirmed (WRITE_CLEANED=True)
    if WRITE_CLEANED and file_had_bad:
        lbl.write_text("\n".join(good_lines) + ("\n" if good_lines else ""))

print("=" * 55)
print(f"Total boxes: {total}")
print(f"Degenerate/invalid boxes: {bad}  ({bad/total*100:.3f}%)")
print(f"Files affected: {files_with_bad}")
print("=" * 55)
print("Examples (filename | original line | actual pixel size):")
for name, line, size in bad_examples:
    print(f"  {name}: [{line}] -> {size}")
print("=" * 55)
if WRITE_CLEANED:
    print("[!] Cleaned labels written back to the original files (degenerate boxes removed).")
else:
    print("Currently in REPORT-ONLY mode. Set WRITE_CLEANED=True and re-run to actually clean.")
    print("Strongly recommended: back up the whole labels folder before cleaning!")
