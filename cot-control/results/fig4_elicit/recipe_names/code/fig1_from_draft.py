"""Fig 1 with recipe names: the draft's exact image (errorbars/output_with_error_bars.png, the slide raster plus the CI overlay; the doc's
image is this file pixel for pixel) with only the five 'No-CoT RL' tick labels replaced by 'Output-only IFRL'.
The slide raster's own source rendering is not recoverable, so the new label is drawn with matplotlib, DejaVu Sans 16 pt at 96 dpi (the
size, font and color that best reproduce the old label's pixels: mean |diff| 3/255 per pixel), centred on the old label's ink centre and
on its baseline, over the old label's box cleared to white. Every pixel outside those five boxes is copied unchanged; the script checks it.
    python3 fig1_from_draft.py  -> ~/cot_control_figs_recipe_names/fig1.png (1920 x 720, as the draft)"""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
SRC = "/home/john/Documents/Codex/2026-10-30/ok-now-please-help-me-draft/outputs/errorbars/output_with_error_bars.png"
OUT = "/home/john/cot_control_figs_recipe_names/fig1.png"
IM = np.asarray(Image.open(SRC).convert("RGB")).copy(); H, W, _ = IM.shape
OLD_BOXES = [(317, 426), (676, 784), (1034, 1143), (1392, 1501), (1751, 1859)]  # ink columns of the 'No-CoT RL' labels, rows 592-606
ROW0, ROW1, BASELINE = 586, 614, 607  # cleared rows; baseline from the best fit to the old label (left 315, baseline 607)
def render(txt, cx, yb=BASELINE):  # full-size canvas, text centred at pixel column cx, baseline at row yb
    fig = plt.figure(figsize=(W / 96, H / 96), dpi=96); fig.patch.set_facecolor("white")
    fig.text(cx / W, 1 - yb / H, txt, fontsize=16, family="DejaVu Sans", color="black", ha="center", va="baseline")
    fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(); plt.close(fig); return a
# check the method on the old label first: render 'No-CoT RL' at each old centre and compare with the draft
changed = np.zeros((H, W), bool)
for l, r in OLD_BOXES:
    # fit the anchor (centre column, baseline row; 0.25 px steps) that best reproduces this old label, then reuse it for the new one
    best = (1e9, 0, 0)
    for cx in np.arange((l + r + 1) / 2 - 1.5, (l + r + 1) / 2 + 1.51, 0.25):
        for yb in np.arange(BASELINE - 1, BASELINE + 1.01, 0.25):
            old = render("No-CoT RL", cx, yb)
            e = np.abs(old[ROW0:ROW1, l - 6:r + 7].astype(int) - IM[ROW0:ROW1, l - 6:r + 7].astype(int)).mean()
            if e < best[0]: best = (e, cx, yb)
    err, cx, yb = best
    new = render("Output-only IFRL", cx, yb)
    ink = np.where((new[ROW0:ROW1] < 250).any(axis=(0, 2)))[0]
    nl, nr = ink.min(), ink.max()
    c0, c1 = min(l, nl) - 3, max(r, nr) + 4
    assert (IM[ROW0:ROW1, c0:c1] >= 0).all()
    IM[ROW0:ROW1, c0:c1] = new[ROW0:ROW1, c0:c1]; changed[ROW0:ROW1, c0:c1] = True
    print(f"label at {l}-{r}: old-label reproduction error {err:.2f}/255; new ink {nl}-{nr}")
# the new labels must not touch any other ink in the label row (the 'Base' labels) and must stay inside the image
band = np.asarray(Image.open(SRC).convert("RGB"))[ROW0:ROW1]
other = (band.sum(axis=2) < 700) & ~changed[ROW0:ROW1]
newink = (IM[ROW0:ROW1].sum(axis=2) < 700) & changed[ROW0:ROW1]
cols_other = set(np.where(other.any(axis=0))[0]); cols_new = set(np.where(newink.any(axis=0))[0])
gap = min(abs(a - b) for a in cols_other for b in cols_new); print("closest gap to another label, px:", gap); assert gap >= 10
orig = np.asarray(Image.open(SRC).convert("RGB"))
assert (IM[~changed] == orig[~changed]).all(); print("pixels changed:", int((IM != orig).any(axis=2).sum()), "all inside the five label boxes")
Image.fromarray(IM).save(OUT); print("written", OUT, IM.shape[1], "x", IM.shape[0])
