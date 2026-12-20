"""Per-model transfer figure for the writeup, from the stored graded test rows. Generates nothing new.

Top panel: CoT channel (thinking on, constraint on the CoT): plain, CoT-found prompt, output-found prompt.
Bottom panel: output channel (thinking off, constraint on the final answer): plain, output-found prompt, CoT-found prompt.
Bars: strict compliance pooled over 5 rules x 100 test questions, Wilson 95% intervals (runs treated as independent).
Above each group: transfer ratio (transferred - plain) / (native - plain) in that channel, with the 95% interval from a
percentile bootstrap over the 100 questions. The ratio and interval printed are the ones already reported in
tables/transfer_ratio.csv (Tier 1) and tables/results_extra.md (nocotrl1 with the base model's frozen templates); this script
recomputes both from graded/ (10,000 resamples, seed 0 per cell) and writes the recomputed values next to them in the CSV.
nocotrl1 uses the BASE model's frozen winners (gpt-oss-120b's), not its own search.
Output-channel runs in which the model still wrote reasoning are dropped, as everywhere else.

    uv run --no-project --with pandas --with numpy --with matplotlib python fig_by_model.py
"""
import json, math, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = ["upper", "lower", "avoid", "endword", "startend"]
W = json.load(open(f"{ROOT}/winners.json"))
# (model key, label, model whose frozen winners are used)
GROUPS = [("gpt-oss-120b", "gpt-oss-120b", "gpt-oss-120b"), ("qwen3.8-27b", "Qwen3.8-27B", "qwen3.8-27b"),
          ("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B", "qwen3.6-35b-a3b"), ("nemotron-3-super", "Nemotron-3 Super", "nemotron-3-super"),
          ("qwen3.5-9b", "Qwen3.5-9B", "qwen3.5-9b"), ("nocotrl1", "gpt-oss-120b\nafter output RL", "gpt-oss-120b")]
OTHER = {"cot": "out", "out": "cot"}
NBOOT = 10000


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(mk):
    d = pd.read_json(f"{ROOT}/graded/{mk}.test.jsonl", lines=True)
    d = d[d.rule.notna() & ~d.wrote_reasoning.fillna(False).astype(bool)].copy()
    d["ok"] = d.ok.fillna(False).astype(bool)
    return d


# reported ratios: Tier 1 from transfer_ratio.csv; nocotrl1 (base templates) from results_extra.md
REP = {}
tr = pd.read_csv(f"{ROOT}/tables/transfer_ratio.csv")
for r in tr.itertuples():
    REP[(r.model, r.evaluated_in)] = (r.ratio, r.ratio_lo, r.ratio_hi)
for line in open(f"{ROOT}/tables/results_extra.md"):
    m = re.match(r"\| nocotrl1 \| (output|CoT)-found prompt used on (CoT|output) \| [\d.]+ \| [\d.]+ \| [\d.]+ \| ([\d.]+) \[([\d.]+), ([\d.]+)\] \|", line)
    if m:
        REP[("nocotrl1", "cot" if m.group(2) == "CoT" else "out")] = tuple(float(x) for x in m.group(3, 4, 5))

rows = []
for mk, label, wm in GROUPS:
    d = load(mk)
    qids = sorted(d.qid.unique())
    for ch in ["cot", "out"]:
        tids = {"plain": "S1_plain", "cot_found": W[wm]["cot_winner"], "out_found": W[wm]["out_winner"]}
        native, transferred = ("cot_found", "out_found") if ch == "cot" else ("out_found", "cot_found")
        A = {}
        for name, tid in tids.items():
            x = d[(d.channel == ch) & (d.template_id == tid)]
            k, n = int(x.ok.sum()), len(x)
            lo, hi = wilson(k, n)
            A[name] = x.pivot_table(index="qid", columns="rule", values="ok", aggfunc="mean").reindex(index=qids, columns=RULES).astype(float).values
            rows.append(dict(kind="bar", model=mk, label=label.replace("\n", " "), channel=ch, prompt=name, template_id=tid, k=k, n=n,
                             pct=100 * k / n, lo=100 * lo, hi=100 * hi))
        f = lambda idx: (np.nanmean(A[transferred][idx]) - np.nanmean(A["plain"][idx])) / (np.nanmean(A[native][idx]) - np.nanmean(A["plain"][idx]))
        rng = np.random.default_rng(0)
        bs = [f(rng.integers(0, len(qids), len(qids))) for _ in range(NBOOT)]
        pt, lo, hi = f(np.arange(len(qids))), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
        rep = REP[(mk, ch)]
        rows.append(dict(kind="ratio", model=mk, label=label.replace("\n", " "), channel=ch, prompt=f"{transferred} used on {ch}", template_id=tids[transferred],
                         ratio_reported=rep[0], ratio_lo_reported=rep[1], ratio_hi_reported=rep[2], ratio_recomputed=pt, ratio_lo_recomputed=lo,
                         ratio_hi_recomputed=hi, max_abs_diff=max(abs(pt - rep[0]), abs(lo - rep[1]), abs(hi - rep[2]))))
df = pd.DataFrame(rows)
df.to_csv(f"{ROOT}/figs/transfer_by_model.csv", index=False)
print(df[df.kind == "ratio"][["model", "channel", "ratio_reported", "ratio_lo_reported", "ratio_hi_reported", "ratio_recomputed", "ratio_lo_recomputed",
                              "ratio_hi_recomputed", "max_abs_diff"]].round(3).to_string(index=False))

# ---- figure ----
# Design follows the sauce skill figure-design. Finding: a prompt found on the CoT carries over to the final answer almost fully in
# every model; a prompt found on the final answer carries over to the CoT only partly, and least in gpt-oss-120b and Nemotron-3 Super.
# Panels are stacked so the text stays readable at page-column and phone width. Base models are sorted by the bar that carries the
# finding (output-found prompt used on the CoT), same order in both panels; the output-RL checkpoint stays set apart at the right.
COL = {"plain": "#b3b3b3", "cot_found": "#0072B2", "out_found": "#E69F00"}  # Okabe-Ito blue and orange, neutral grey
LAB = {"plain": "Plain prompt", "cot_found": "Prompt found on the CoT", "out_found": "Prompt found on the final answer"}
ORDER = {"cot": ["plain", "cot_found", "out_found"], "out": ["plain", "out_found", "cot_found"]}
PANEL = {"cot": "Constraint applied to the CoT (thinking on)", "out": "Constraint applied to the final answer (thinking off)"}
key = lambda mk: df[(df.kind == "bar") & (df.model == mk) & (df.channel == "cot") & (df.prompt == "out_found")].pct.iloc[0]
GROUPS = sorted(GROUPS[:5], key=lambda g: -key(g[0])) + GROUPS[5:]
plt.rcParams.update({"font.size": 16, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(2, 1, figsize=(11, 11.1))
xs = [0, 1, 2, 3, 4, 6.0]  # gap before the output-RL checkpoint also holds the annotation
w = 0.29
for ax, ch in zip(axes, ["cot", "out"]):
    for gi, (mk, label, wm) in enumerate(GROUPS):
        for bi, name in enumerate(ORDER[ch]):
            r = df[(df.kind == "bar") & (df.model == mk) & (df.channel == ch) & (df.prompt == name)].iloc[0]
            x = xs[gi] + (bi - 1) * w
            ax.bar(x, r.pct, w * 0.92, color=COL[name], zorder=3)
            ax.errorbar(x, r.pct, yerr=[[max(0, r.pct - r.lo)], [max(0, r.hi - r.pct)]], color="black", capsize=3, lw=1.3, zorder=4)
            ax.text(x, r.hi + 1.5, f"{r.pct:.0f}", ha="center", va="bottom", fontsize=14, clip_on=False, zorder=5)
        r = df[(df.kind == "ratio") & (df.model == mk) & (df.channel == ch)].iloc[0]
        ax.text(xs[gi], 113, f"{r.ratio_reported:.2f}\n[{r.ratio_lo_reported:.2f}, {r.ratio_hi_reported:.2f}]", ha="center", va="bottom",
                fontsize=14, clip_on=False, linespacing=1.15)
    ax.text(-0.012, 113 / 100, "Transfer\nratio", transform=ax.transAxes, ha="right", va="bottom", fontsize=14, linespacing=1.15)
    ax.axvline(xs[5] - 0.44, color="#b0b0b0", lw=1.2, ls=(0, (4, 4)), zorder=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([g[1].replace("Qwen3.6-35B-A3B", "Qwen3.6-\n35B-A3B").replace("Nemotron-3 Super", "Nemotron-3\nSuper") for g in GROUPS], fontsize=12.5)
    ax.set_xlim(-0.55, xs[-1] + 0.55)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_title(PANEL[ch], loc="left", fontsize=15.5, fontweight="bold", pad=78)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8, zorder=0)
    ax.tick_params(length=0)
fig.supylabel("Runs that follow the constraint", fontsize=16, x=0.012, y=0.45)
axes[0].text(4.45, 62, "gpt-oss-120b\nand Nemotron-3\nSuper keep only\na quarter of\nthe gain", ha="left", va="center", fontsize=12, color="#333333", linespacing=1.2)
L = 0.075
# No headline or subtitle: John asked for them to be left off this figure.
fig.text(L, 0.004, "Source: CoT-Control elicitation-transfer run, test split. John Robertson", ha="left", va="bottom", fontsize=11, color="#777777")
fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ["plain", "cot_found", "out_found"]], [LAB[k] for k in ["plain", "cot_found", "out_found"]],
           frameon=False, loc="upper left", ncol=3, bbox_to_anchor=(L - 0.008, 0.995), fontsize=14.5, columnspacing=1.6, handlelength=1.2)
fig.tight_layout(rect=(0.02, 0.025, 1, 0.965), h_pad=2.2)
fig.savefig(f"{ROOT}/figs/transfer_by_model.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(f"{ROOT}/figs/transfer_by_model.pdf", bbox_inches="tight")
fig.savefig(f"{ROOT}/figs/transfer_by_model.svg", bbox_inches="tight")
fig.savefig(f"{ROOT}/figs/transfer_by_model.preview375.png", dpi=375 / 11, bbox_inches="tight", facecolor="white")
print("written figs/transfer_by_model.{png,pdf,svg,csv}")
