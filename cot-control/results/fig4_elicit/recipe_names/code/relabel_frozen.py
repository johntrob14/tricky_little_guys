"""Re-render an original figure script with only run names changed, keeping the original canvas and layout.

Runs the ORIGINAL plotting script unmodified (read from its own folder; its data stay where they are), with two interceptions:
  * output paths: every file the script writes under <its ROOT>/figs/ goes to ~/cot_control_figs_recipe_names/<name>.<ext> instead;
  * Figure.savefig: on the first save, the bounding box that bbox_inches="tight" would give for the ORIGINAL labels is computed and frozen,
    then the run names are swapped, and every save uses the frozen box. tight_layout has already run with the original labels, so axes,
    fonts, sizes, colors, spacing and error bars are the original ones and the canvas size equals the original.
A swapped label is moved (annotations) or wrapped (tick labels) only if, at the original position, it would overlap an element the old
label did not overlap, or leave the canvas; the move is the smallest displacement (1-pt grid) that clears it. Every change is printed.
Self-check (--identity): with no names swapped, the output must equal the stored original pixel for pixel.

    python -I relabel_frozen.py fig2|fig3 [--identity]"""
import os, sys, runpy, builtins, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

HERE = os.path.expanduser("~/cot_control_figs_recipe_names")
JOBS = {
    "fig2": dict(script=os.path.expanduser("~/cot_fig4_elicit/code/fig4.py"), root=os.path.expanduser("~/cot_fig4_elicit"),
                 stem="fig4_elicitation", annotations={"grpo3": ["gpt-oss recipe 1", "gpt-oss\nrecipe 1"], "mt1b": ["gpt-oss recipe 2", "gpt-oss\nrecipe 2"],
                              "nocotRL1": ["Output-only IFRL", "Output-only\nIFRL"]}),
    "fig3": dict(script=os.path.expanduser("~/cot_elicit_transfer_big/code/fig_by_model.py"), root=os.path.expanduser("~/cot_elicit_transfer_big"),
                 stem="transfer_by_model", ticks={"gpt-oss-120b\nafter output RL": ["gpt-oss-120b\nafter output-only IFRL",
                                                                                    "gpt-oss-120b after\noutput-only IFRL",
                                                                                    "gpt-oss-120b\nafter output-only\nIFRL"]}),
}
job_name = sys.argv[1]; IDENTITY = "--identity" in sys.argv; job = JOBS[job_name]
OUTSTEM = os.path.join(HERE, "identity_check", job_name) if IDENTITY else os.path.join(HERE, job_name)
os.makedirs(os.path.dirname(OUTSTEM), exist_ok=True)
FIGDIR = os.path.join(job["root"], "figs")

def redirect(path):
    p = os.fspath(path)
    if os.path.abspath(p).startswith(FIGDIR + os.sep):
        base = os.path.basename(p)
        assert base.startswith(job["stem"]), base
        return OUTSTEM + base[len(job["stem"]):]
    return p

_open = builtins.open
def guarded_open(file, mode="r", *a, **k):
    if isinstance(file, (str, os.PathLike)) and any(m in mode for m in "wax"):
        file = redirect(file)
        assert os.path.abspath(file).startswith(HERE + os.sep), f"refusing to write outside {HERE}: {file}"
    return _open(file, mode, *a, **k)
builtins.open = guarded_open
import pandas as pd
_to_csv = pd.DataFrame.to_csv
pd.DataFrame.to_csv = lambda self, path=None, *a, **k: _to_csv(self, redirect(path) if path is not None else None, *a, **k)
_makedirs = os.makedirs
os.makedirs = lambda p, *a, **k: None if os.path.abspath(os.fspath(p)).startswith(FIGDIR) else _makedirs(p, *a, **k)

# ---------------- geometry helpers (display coordinates of the figure at its own dpi) ----------------
def bb_of(artist, r):
    try: b = Text.get_window_extent(artist, r) if isinstance(artist, Annotation) else artist.get_window_extent(r)  # annotation: text only, not its arrow
    except Exception: return None
    return b if b.width > 0 and b.height > 0 else None
def seg_hits_box(p, q, b):  # Liang-Barsky clip of segment p-q against box b
    x0, y0 = p; dx, dy = q[0] - p[0], q[1] - p[1]; t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - b.x0), (dx, b.x1 - x0), (-dy, y0 - b.y0), (dy, b.y1 - y0)):
        if pp == 0:
            if qq < 0: return False
        else:
            t = qq / pp
            if pp < 0: t0 = max(t0, t)
            else: t1 = min(t1, t)
            if t0 > t1: return False
    return True
def obstacles(fig, r, exclude):
    """Everything a label must not newly touch: other texts, data lines and markers, error-bar segments. Gridlines and spines excluded."""
    obs = []
    for ax in fig.axes:
        grid = set(ax.xaxis.get_gridlines()) | set(ax.yaxis.get_gridlines())
        for t in ax.texts + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels():
            if t in exclude or not t.get_visible() or not t.get_text(): continue
            b = bb_of(t, r)
            if b is not None: obs.append(("text:" + t.get_text().replace("\n", " ")[:28], "box", b))
        for ln in ax.lines:
            if ln in grid or not ln.get_visible(): continue
            xy = ln.get_transform().transform(np.column_stack(ln.get_data()).astype(float))
            for i in range(len(xy) - 1): obs.append((f"line{id(ln)}", "seg", (xy[i], xy[i + 1])))
        for c in ax.collections:
            if not c.get_visible(): continue
            if hasattr(c, "get_segments") and c.get_segments():
                for j, sgm in enumerate(c.get_segments()):
                    xy = c.get_transform().transform(np.asarray(sgm, float))
                    for i in range(len(xy) - 1): obs.append((f"seg{id(c)}.{j}", "seg", (xy[i], xy[i + 1])))
            else:
                offs = c.get_offset_transform().transform(c.get_offsets()); s = c.get_sizes()
                for j, o in enumerate(offs):
                    rad = np.sqrt(s[j % len(s)]) / 2 * fig.dpi / 72 if len(s) else 5
                    obs.append((f"pt{id(c)}.{j}", "box", Bbox.from_extents(o[0] - rad, o[1] - rad, o[0] + rad, o[1] + rad)))
        for p in ax.patches:
            b = bb_of(p, r)
            if b is not None: obs.append((f"patch{id(p)}", "box", b))
    for t in fig.texts + [lg for lg in fig.legends]:
        if t in exclude: continue
        b = bb_of(t, r)
        if b is not None: obs.append(("fig:" + type(t).__name__, "box", b))
    return obs
def touching(box, obs, pad=1.0):
    b = box.expanded(1, 1).padded(pad); out = set()
    for name, kind, g in obs:
        if kind == "box" and b.overlaps(g): out.add(name)
        if kind == "seg" and seg_hits_box(g[0], g[1], b): out.add(name)
    return out

# ---------------- the savefig interception ----------------
STATE = {}; SWAPS = []
def set_labels(old):
    for kind, obj, a, b in SWAPS:
        v = a if old else b
        if kind == "ann": obj.set_text(v[0]); obj.xyann = v[1]
        else: obj.set_ticklabels(v)
_save = Figure.savefig
def relabel(fig, canvas_box):
    r = fig.canvas.get_renderer(); dpi = fig.dpi
    canvas_disp = Bbox.from_extents(*(np.array(canvas_box.extents) * dpi))  # frozen canvas in display units
    log = []
    for ax in fig.axes:
        # annotations: swap text; move only if needed
        for t in [t for t in ax.texts if isinstance(t, Annotation) and t.get_text() in job.get("annotations", {})]:
            old_text = t.get_text(); cands_text = job["annotations"][old_text]; old_xy = tuple(t.xyann)
            old_box = bb_of(t, r); own = {t}
            before = touching(old_box, obstacles(fig, r, own))
            WRAP_COST = 15  # points: a wrap is chosen only if it saves more than 15 pt of movement
            options = []
            for wi, new_text in enumerate(cands_text):
                t.set_text(new_text); t.xyann = old_xy; fig.canvas.draw(); rr = fig.canvas.get_renderer(); b0 = bb_of(t, rr)
                obs_new = obstacles(fig, rr, own)  # nothing else moves; the text box only translates with its offset (points)
                def bad(dx=0, dy=0):
                    b = b0.translated(dx * dpi / 72, dy * dpi / 72)
                    inside = canvas_disp.contains(b.x0, b.y0) and canvas_disp.contains(b.x1, b.y1)
                    return (touching(b, obs_new) - before), inside
                hits0, inside0 = bad(); best = None
                if not hits0 and inside0: best = (0, 0)
                else:
                    for rad in range(1, 200):  # smallest displacement in points, 1-pt grid, nearest first
                        ring = sorted({(dx, dy) for dx in range(-rad, rad + 1) for dy in (-rad, rad)} | {(dx, dy) for dy in range(-rad, rad + 1) for dx in (-rad, rad)},
                                      key=lambda d: (d[0] ** 2 + d[1] ** 2, abs(d[1])))
                        for dx, dy in ring:
                            h, ins = bad(dx, dy)
                            if not h and ins: best = (dx, dy); break
                        if best: break
                if best is None: continue
                cost = (best[0] ** 2 + best[1] ** 2) ** 0.5 + (WRAP_COST if wi else 0)
                options.append((cost, wi, new_text, best, sorted(hits0), inside0))
            cost, wi, new_text, best, hits0, inside0 = min(options)
            t.set_text(new_text); t.xyann = (old_xy[0] + best[0], old_xy[1] + best[1]); fig.canvas.draw()
            SWAPS.append(("ann", t, (old_text, old_xy), (new_text, tuple(t.xyann))))
            why = "" if best == (0, 0) and wi == 0 else (" (single line at the original offset would " + ("newly touch " + ", ".join(hits0) if hits0 else "") + ("" if inside0 else " leave the canvas") + ")")
            log.append(f"{old_text!r} -> {new_text!r}" + (" wrapped" if wi else "") + (f", moved by {best} pt from {old_xy}" if best != (0, 0) else ", at the original offset") + why
                       + "  [options: " + "; ".join(f"{'wrapped' if o[1] else 'one line'} move {o[3]}" for o in sorted(options, key=lambda o: o[1])) + "]")
        # tick labels: swap text; wrap differently only if needed (candidates in order of increasing change)
        for axis in (ax.xaxis,):
            labels = [lab.get_text() for lab in axis.get_ticklabels()]
            for i, lab in enumerate(labels):
                if lab not in job.get("ticks", {}): continue
                tl = axis.get_ticklabels()[i]; old_box = bb_of(tl, r)
                obs = obstacles(fig, r, {tl}); before = touching(old_box, obs)
                for k, cand in enumerate(job["ticks"][lab]):
                    new = list(labels); new[i] = cand; axis.set_ticklabels(new); fig.canvas.draw(); rr = fig.canvas.get_renderer()
                    tl = axis.get_ticklabels()[i]; b = bb_of(tl, rr)
                    hits = touching(b, obstacles(fig, rr, {tl})) - before
                    inside = canvas_disp.contains(b.x0, b.y0) and canvas_disp.contains(b.x1, b.y1)
                    if not hits and inside:
                        SWAPS.append(("tick", axis, list(labels), new))
                        log.append(f"tick {lab!r} -> {cand!r}" + ("" if k == 0 else f" (wrapped; the unwrapped forms would newly touch something or leave the canvas)")); break
                    log.append(f"  tried {cand!r}: newly touches {sorted(hits)}, inside canvas {inside}")
                else:
                    raise SystemExit(f"no candidate fits for {lab!r}")
    return log
def patched_savefig(self, fname, *a, **k):
    fname = redirect(fname)
    assert os.path.abspath(os.fspath(fname)).startswith(HERE + os.sep), fname
    dpi = k.get("dpi") or matplotlib.rcParams["savefig.dpi"]; dpi = self.dpi if dpi == "figure" else dpi
    def tight_box_with_original_labels():
        keep = self.dpi; self.set_dpi(dpi); set_labels(old=True); self.canvas.draw()
        box = self.get_tightbbox(self.canvas.get_renderer()).padded(0.1)  # what bbox_inches="tight" (pad 0.1 in) gives for the original
        set_labels(old=False); self.set_dpi(keep); return box
    if "log" not in STATE:
        keep = self.dpi; self.set_dpi(dpi); self.canvas.draw()
        box = self.get_tightbbox(self.canvas.get_renderer()).padded(0.1)
        STATE["log"] = [] if IDENTITY else relabel(self, box)
        self.set_dpi(keep)
        for line in STATE["log"]: print("  ", line)
    if k.get("bbox_inches") == "tight": k["bbox_inches"] = tight_box_with_original_labels(); k.pop("pad_inches", None)
    return _save(self, fname, *a, **k)
Figure.savefig = patched_savefig

sys.argv = [job["script"]]
runpy.run_path(job["script"], run_name="__main__")
