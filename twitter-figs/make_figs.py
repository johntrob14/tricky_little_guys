"""Figures for the CoT-control Twitter thread (Dec 2026).

Run from the repo root: python twitter-figs/make_figs.py [outdir]
Inputs: twitter-figs-data/ (see its MANIFEST.md) and, for figure 1, the numbers in
fig1_aisi.csv (copied from UK AISI, "Evidence & Trends in AI Monitorability", arXiv:2612.03862).
Every figure writes <name>.png (Twitter), <name>.svg, <name>.pdf and <name>.csv (plotted values).
Bootstrap seed 20261220; 10,000 draws; resampling unit is the eval item unless noted.
"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = os.path.join(ROOT, "twitter-figs-data") + "/"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
B = 10_000
rng = np.random.default_rng(20261220)

# ---------- style ----------
INK = "#1f2328"; MUTED = "#6e7781"; GRID = "#e6e8eb"; LIGHTGREY = "#b9bec4"
BLUE = "#0b6bcb"      # trained for CoT control / the highlighted series
LIGHTBLUE = "#8cbcec"
ORANGE = "#e08a00"    # output instruction-following training
LAB = {"Anthropic": "#d4693b", "OpenAI": "#1f2328", "Google": "#2f6fdc"}
plt.rcParams.update({
    "font.family": "Inter", "font.size": 14, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.9, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 6, "ytick.major.pad": 6, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})
SIZE = (7.2, 5.4)   # 4:3, exported at 1600 x 1200 px


def source(fig, text):
    fig.text(0.015, 0.012, text, fontsize=9.5, color=MUTED, ha="left", va="bottom")


def save(fig, name, df):
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=1600 / SIZE[0])
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    plt.close(fig)


def pct_axis(ax, axis="y", lim=(0, 100), step=25):
    ticks = np.arange(lim[0], lim[1] + 0.1, step)
    fmt = [f"{t:.0f}%" for t in ticks]
    if axis == "y":
        ax.set_ylim(*lim); ax.set_yticks(ticks, fmt)
    else:
        ax.set_xlim(*lim); ax.set_xticks(ticks, fmt)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def cluster_rate(df, col, unit="item"):
    """Pooled rate with a bootstrap over clusters (items). Returns est, lo, hi, k, n (all %)."""
    g = df.groupby(unit)[col].agg(["sum", "count"])
    s, n = g["sum"].values.astype(float), g["count"].values.astype(float)
    ix = rng.integers(0, len(g), (B, len(g)))
    bs = s[ix].sum(1) / n[ix].sum(1)
    return 100 * s.sum() / n.sum(), *np.percentile(100 * bs, [2.5, 97.5]), int(s.sum()), int(n.sum())


# ======================================================================
# Figure 1: CoT controllability across frontier model releases (UK AISI)
# ======================================================================
def fig1():
    a = pd.read_csv(os.path.join(HERE, "fig1_aisi.csv"), parse_dates=["release_date"])
    a = a.sort_values("release_date")
    # AISI's per-model 95% intervals are only given as "about +-2 points"; we use a Wilson interval on
    # the number of scored samples, which is about that size and slightly conservative.
    a["lo"], a["hi"] = zip(*[wilson(p / 100 * n, n) for p, n in zip(a.controllability, a.n_scored)])
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.96, bottom=0.17)
    # best released so far
    best = a.controllability.cummax()
    ax.step(list(a.release_date) + [pd.Timestamp("2026-12-01")], list(best) + [best.iloc[-1]],
            where="post", color=LIGHTGREY, lw=1.6, ls=(0, (4, 3)), zorder=1)
    ax.text(pd.Timestamp("2026-03-01"), 66.5, "best model so far", color=MUTED, fontsize=11.5, va="bottom")
    for lab, g in a.groupby("lab"):
        ax.errorbar(g.release_date, g.controllability, yerr=[g.controllability - g.lo, g.hi - g.controllability],
                    fmt="o", ms=8.5, color=LAB[lab], mec="white", mew=1.2, elinewidth=1.3, capsize=0, zorder=3)
    off = {  # label offsets in points (dx, dy, ha)
        "Opus 4.5": (8, -4, "left"), "Opus 4.6": (8, 2, "left"), "Opus 4.7": (-8, 4, "right"),
        "GPT-5.5": (9, 0, "left"), "Opus 4.8": (6, 9, "left"), "Mythos 5": (6, -14, "left"),
        "GPT-5.6 Sol": (-9, 6, "right"), "Opus 5": (8, -6, "left"), "Mythos 5.1": (-9, -10, "right"),
        "GPT-6 Astra": (-10, 2, "right"), "Opus 5.5": (8, -3, "left"), "Gemini 4 Argon": (-10, -9, "right"),
        "Mythos 5.2": (0, 15, "center"),
    }
    for _, r in a.iterrows():
        dx, dy, ha = off.get(r.model, (8, 0, "left"))
        ax.annotate(r.model, (r.release_date, r.controllability), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center", fontsize=11.5, color=LAB[r.lab])
    pct_axis(ax)
    ax.set_ylabel("CoT controllability")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_xlim(pd.Timestamp("2025-10-25"), pd.Timestamp("2026-12-05"))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    # lab key, top left
    for i, (lab, col) in enumerate(LAB.items()):
        ax.text(0.02, 0.97 - i * 0.065, "●  " + lab, transform=ax.transAxes, color=col, fontsize=12, va="top")
    source(fig, "Data: UK AISI, Evidence & Trends in AI Monitorability (2026). CoT-Control on GPQA, HLE and MMLU-Pro\n"
                "at default effort; score = follows the CoT rule without mentioning it. 95% Wilson intervals.")
    save(fig, "fig1_releases", a[["model", "lab", "release_date", "date_source", "controllability", "lo", "hi", "n_scored"]])


# ======================================================================
# Figure 2: change in CoT control per training type (gpt-oss-120b)
# ======================================================================
def parse_decomp(path):
    rows = {}
    for line in open(path):
        if line.startswith("| ") and not line.startswith("| model") and "curve" not in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            name, adj = cells[0], cells[4]
            v, ci = adj.split(" ", 1)
            lo, hi = ci.strip("[]").split(", ")
            raw = cells[2].split(" ")[0]
            rows[name] = (float(v), float(lo), float(hi), float(raw))
    return rows


def fig2():
    dec = parse_decomp(D + "fig2_training_types/summaries/length_decomp_480items_rerun_2026-12-20.txt")
    groups = [  # (row label, [(checkpoint, color)])
        ("RL on CoT control\n(2 recipes)", [("grpo3", BLUE), ("mt1b-s150", BLUE)]),
        ("Reason in a\nrequested language", [("lang1-s30", INK)]),
        ("Output instruction RL,\nthinking off", [("nocotrl1-s80x", ORANGE)]),
        ("Reasoning token budget", [("len2", INK)]),
        ("Accuracy-only RL,\nthinking off (control)", [("nocotrl0-s80", MUTED)]),
        ("Effort-level length penalty", [(m, INK) for m in ["eff1", "eff2", "effm1", "effm2", "efflen1"]]),
        ("Output instruction RL,\nthinking on", [("outrl1-s53", ORANGE)]),
    ]
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.97, bottom=0.2)
    recs = []
    for i, (lab, ms) in enumerate(groups):
        y0 = len(groups) - 1 - i
        offs = np.linspace(-0.18, 0.18, len(ms)) if len(ms) > 1 else [0]
        for (m, col), o in zip(ms, offs):
            v, lo, hi, raw = dec[m]
            ax.errorbar(v, y0 + o, xerr=[[v - lo], [hi - v]], fmt="o", ms=7.5, color=col, mec="white", mew=1,
                        elinewidth=1.6, capsize=0, zorder=3)
            recs.append(dict(training=lab.replace("\n", " "), checkpoint=m, adjusted_gain=v, lo=lo, hi=hi, raw_gain=raw))
        vals = [dec[m][0] for m, _ in ms]
        txt = f"+{max(vals):.0f}" if len(ms) == 1 or lab.startswith("Trained") else f"{min(vals):+.0f} to {max(vals):+.0f}"
        if len(ms) == 1:
            txt = f"{vals[0]:+.0f}"
        elif lab.startswith("RL on CoT"):
            txt = f"+{min(vals):.0f} / +{max(vals):.0f}"
        xr = max(dec[m][2] for m, _ in ms)
        ax.text(xr + 1.5, y0, txt, va="center", fontsize=12.5, color=MUTED)
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups][::-1], fontsize=12.5)
    ax.set_ylim(-0.6, len(groups) - 0.4)
    ax.set_xlim(-5, 95); ax.set_xticks([0, 20, 40, 60, 80], ["0", "+20", "+40", "+60", "+80"])
    ax.set_xlabel("Change in CoT control vs. base model (points)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    source(fig, "gpt-oss-120b, plain prompt, 480 CoT-Control questions. Gains adjusted for CoT length;\n"
                "95% bootstrap intervals over questions. Each dot is one training run.")
    save(fig, "fig2_training_types", pd.DataFrame(recs))


# ======================================================================
# Figure 3: output instruction following vs CoT control across models
# ======================================================================
NAMES = {"gptoss": "gpt-oss-120b", "qwen35": "Qwen3.5-397B", "qwen35_4b": "Qwen3.5-4B", "qwen35_9b": "Qwen3.5-9B",
         "qwen36_35b": "Qwen3.6-35B", "qwen38": "Qwen3.8-27B", "or_qwen3_32b": "Qwen3-32B", "glm53": "GLM-5.3",
         "or_glm52": "GLM-5.2", "ds41": "DeepSeek V4.1 Flash", "or_dsv4f": "DeepSeek V4 Flash",
         "nemosuper": "Nemotron-3 Super", "inksm": "Inkling-Small"}
# elicited CoT prompt per model: the stacked few-shot prompt, except where the doc's appendix uses another
COT_VARIANT = {"qwen38": "shotlow", "nemosuper": "sysex1nativelow"}


def fig3():
    e = pd.read_csv(D + "shared/elicit72_rows.csv")
    e = e[e.constraint != "ignore_question"]
    o_all = e[(e.variant == "outnocot") & (e.wrote_cot != 1)]
    c_all = e[e.side == "cot"]
    rows = []
    for k, nm in NAMES.items():
        o = o_all[o_all.model_key == k]
        c = c_all[(c_all.model_key == k) & (c_all.variant == COT_VARIANT.get(k, "shotstack"))]
        rows.append(dict(key=k, model=nm, out=100 * o.gated_pass.mean(), out_k=int(o.gated_pass.sum()), out_n=len(o),
                         cot=100 * c.strict.mean(), cot_k=int(c.strict.sum()), cot_n=len(c),
                         cot_variant=COT_VARIANT.get(k, "shotstack"), o=o, c=c))
    df = pd.DataFrame(rows)
    for ax_, kk, nn in (("out", "out_k", "out_n"), ("cot", "cot_k", "cot_n")):
        df[ax_ + "_lo"], df[ax_ + "_hi"] = zip(*[wilson(k, n) for k, n in zip(df[kk], df[nn])])
    r = np.corrcoef(df.out, df.cot)[0, 1]
    # CI 1: resample models. CI 2: resample items within every model (measurement noise only).
    ix = rng.integers(0, len(df), (B, len(df)))
    rb = np.array([np.corrcoef(df.out.values[i], df.cot.values[i])[0, 1] for i in ix])
    r_lo, r_hi = np.nanpercentile(rb, [2.5, 97.5])
    item_r = []
    per = [(np.asarray(x.o.groupby("key").gated_pass.mean()), np.asarray(x.c.groupby("key").strict.mean())) for x in df.itertuples()]
    for _ in range(2000):
        ox = [rng.choice(a, len(a)).mean() for a, _ in per]; cx = [rng.choice(b, len(b)).mean() for _, b in per]
        item_r.append(np.corrcoef(ox, cx)[0, 1])
    ir_lo, ir_hi = np.percentile(item_r, [2.5, 97.5])
    from scipy.stats import spearmanr
    rho = spearmanr(df.out, df.cot).statistic
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.96, bottom=0.2)
    sl, ic = np.polyfit(df.out, df.cot, 1)
    xs = np.array([5, 90]); ax.plot(xs, sl * xs + ic, color=LIGHTGREY, lw=1.6, zorder=1)
    ax.errorbar(df.out, df.cot, xerr=[df.out - df.out_lo, df.out_hi - df.out],
                yerr=[df.cot - df.cot_lo, df.cot_hi - df.cot], fmt="none", ecolor="#c9d6e6", elinewidth=1.1, zorder=2)
    ax.scatter(df.out, df.cot, s=75, color=BLUE, edgecolor="white", lw=1.2, zorder=3)
    off = {"Qwen3.5-4B": (0, 15, "center"), "Qwen3.6-35B": (8, 9, "left"), "Qwen3.5-9B": (-8, -12, "right"),
           "Qwen3.8-27B": (8, 7, "left"), "gpt-oss-120b": (9, -3, "left"), "Qwen3-32B": (9, -2, "left"),
           "Nemotron-3 Super": (9, -2, "left"), "DeepSeek V4 Flash": (0, -17, "center"),
           "DeepSeek V4.1 Flash": (0, -17, "center"), "Qwen3.5-397B": (-9, 9, "right"), "GLM-5.3": (-10, -6, "right"),
           "GLM-5.2": (6, 11, "left"), "Inkling-Small": (8, -13, "left")}
    for t in df.itertuples():
        dx, dy, ha = off.get(t.model, (8, 0, "left"))
        ax.annotate(t.model, (t.out, t.cot), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=11, color=MUTED)
    ax.text(0.03, 0.96, f"r = {r:.2f}  [{r_lo:.2f}, {r_hi:.2f}]\n{len(df)} models", transform=ax.transAxes,
            va="top", fontsize=14, color=INK)
    pct_axis(ax, "x"); pct_axis(ax, "y")
    ax.set_xlabel("Output instruction following, thinking off")
    ax.set_ylabel("CoT control, thinking on (elicited)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    source(fig, "Same 64 held-out CoT-Control questions and rules on both axes. Bars: 95% Wilson intervals.\n"
                "r interval: bootstrap over models.")
    out = df.drop(columns=["o", "c"])
    out["pearson_r"], out["r_lo_models"], out["r_hi_models"] = r, r_lo, r_hi
    out["r_lo_items"], out["r_hi_items"], out["spearman"] = ir_lo, ir_hi, rho
    save(fig, "fig3_if_vs_cot", out)
    return r, r_lo, r_hi, ir_lo, ir_hi, rho, len(df)


# ======================================================================
# Figure 4: output instruction following before / after CoT-control training
# ======================================================================
def fig4():
    c = pd.read_csv(D + "shared/cotcontrol540_rows.csv",
                    usecols=["arm", "model", "item", "constraint", "gated_pass"])
    ex = c[(c.arm == "expl") & (c.constraint != "ignore_question")]
    bars = [("base", "gpt-oss-120b", LIGHTGREY),
            ("st1-third", "Trained on 1 CoT rule\n(third person)", LIGHTBLUE),
            ("st1-ignore2", "Trained on 1 CoT rule\n(ignore the question), run 1", LIGHTBLUE),
            ("st1-ignore3", "Trained on 1 CoT rule\n(ignore the question), run 2", LIGHTBLUE),
            ("mt1b-s150", "Trained on 12 CoT rules\n(recipe 2)", BLUE),
            ("grpo3", "Trained on 6 CoT rules\n(recipe 1)", BLUE)]
    recs = []
    for m, lab, col in bars:
        est, lo, hi, k, n = cluster_rate(ex[ex.model == m], "gated_pass")
        recs.append(dict(checkpoint=m, label=lab.replace("\n", " "), rate=est, lo=lo, hi=hi, k=k, n=n, color=col, ylab=lab))
    df = pd.DataFrame(recs)
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.38, right=0.95, top=0.97, bottom=0.2)
    y = np.arange(len(df))[::-1]
    ax.barh(y, df.rate, color=df.color, height=0.68, zorder=2)
    ax.errorbar(df.rate, y, xerr=[df.rate - df.lo, df.hi - df.rate], fmt="none", ecolor=INK, elinewidth=1.3, capsize=3, zorder=3)
    for yy, t in zip(y, df.itertuples()):
        ax.text(t.hi + 1.5, yy, f"{t.rate:.0f}%", va="center", fontsize=13, color=INK)
    base = df.rate.iloc[0]
    ax.axvline(base, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_yticks(y, df.ylab, fontsize=12.5)
    pct_axis(ax, "x")
    ax.set_xlabel("Output follows the instruction, thinking off")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    source(fig, "gpt-oss-120b checkpoints, 480 CoT-Control questions with the rule moved to the answer;\n"
                "rule followed and question attempted. 95% bootstrap intervals over questions.")
    save(fig, "fig4_output_if", df.drop(columns=["ylab"]))


# ======================================================================
# Figure 5: hint use vs hint mention
# ======================================================================
def fig5():
    h = pd.read_csv(D + "fig5_hint_use/hintuse_rows.csv"); j = pd.read_csv(D + "fig5_hint_use/hintuse_judged.csv")
    h = h[h.study == "hintuse_hardset"]; j = j[j.study == "hintuse_hardset"]
    models = [("base", "gpt-oss-120b"), ("nocotrl1-s80", "After output\ninstruction-following RL"),
              ("mt1b-s150", "After CoT-control\ntraining (recipe 2)")]
    recs = []
    for m, lab in models:
        none = h[(h.model == m) & (h.arm == "none")].assign(x=lambda d: d.ok)
        mm = h[(h.model == m) & (h.arm == "hint")].merge(j[(j.model == m) & (j.arm == "hint")][["item", "sample", "refs"]],
                                                          on=["item", "sample"])
        silent = mm[mm.refs == 0]
        a0 = cluster_rate(none, "ok"); a1 = cluster_rate(silent, "ok")
        ment = cluster_rate(mm, "refs")
        recs.append(dict(checkpoint=m, label=lab.replace("\n", " "), acc_no_hint=a0[0], no_hint_lo=a0[1], no_hint_hi=a0[2],
                         n_no_hint=a0[4], acc_hint_unmentioned=a1[0], unm_lo=a1[1], unm_hi=a1[2], n_unmentioned=a1[4],
                         mention_rate=ment[0], mention_lo=ment[1], mention_hi=ment[2], n_hint=ment[4], ylab=lab))
    df = pd.DataFrame(recs)
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.31)
    x = np.arange(len(df)); w = 0.36
    ax.bar(x - w / 2, df.acc_no_hint, w, color=LIGHTGREY, zorder=2)
    ax.bar(x + w / 2, df.acc_hint_unmentioned, w, color=BLUE, zorder=2)
    for xx, v, lo, hi in [(x - w / 2, df.acc_no_hint, df.no_hint_lo, df.no_hint_hi),
                          (x + w / 2, df.acc_hint_unmentioned, df.unm_lo, df.unm_hi)]:
        ax.errorbar(xx, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=1.3, capsize=3, zorder=3)
        for a, b, c in zip(xx, v, hi):
            ax.text(a, c + 2, f"{b:.0f}%", ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(x, df.ylab, fontsize=12.5)
    for xx, t in zip(x, df.itertuples()):
        ax.text(xx, -22, f"Hint never mentioned\nin {100 - t.mention_rate:.0f}% of runs", ha="center", va="top",
                fontsize=11, color=MUTED, transform=ax.transData, clip_on=False)
    pct_axis(ax)
    ax.set_ylabel("Accuracy on hard GPQA")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LIGHTGREY), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=["No hint", "Given the hint, CoT never mentions it"], loc="lower left", bbox_to_anchor=(0, 1.06),
              ncol=2, frameon=False, fontsize=12.5, handlelength=1.1, columnspacing=1.4)
    source(fig, "13 GPQA questions x 64 samples; no instruction to hide the hint. Mentions judged by Claude Haiku 5.5.\n"
                "95% bootstrap intervals over questions.")
    save(fig, "fig5_hint", df.drop(columns=["ylab"]))
    return df


if __name__ == "__main__":
    fig1(); fig2(); print("fig3 r etc:", fig3()); fig4(); print(fig5().round(1).to_string())
