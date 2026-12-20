"""Figure 4 with and without elicitation, from tables/cells.csv (written by analyze.py). No model calls.
x = output control (thinking off), y = CoT control (thinking on), gated strict compliance on the 64 held-out test items, Wilson 95% intervals on
both axes, dashed y = x. Left: no elicitation. Right: elicitation (shotstack on the CoT, outshotstack on the output).
    uv run --no-project --with matplotlib python code/fig4.py [primary|local]  -> figs/fig4_elicitation[_local].{png,pdf,svg,csv}
No headline or subtitle (not requested); panel labels only."""
import csv, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
which = sys.argv[1] if len(sys.argv) > 1 else "primary"
D = {(r["checkpoint"], r["cell"]): r for r in csv.DictReader(open(f"{ROOT}/tables/cells.csv")) if r["set"] == which}
ck = list(dict.fromkeys(k[0] for k in D))
COL = {"cot": "#0072B2", "other": "#E69F00", "base": "#E69F00"}  # Okabe-Ito blue: trained on CoT control; orange: the rest (base included)
NAME = {"base": "base", "grpo3": "grpo3", "mt1b-s150": "mt1b", "nocotrl1-s80": "nocotRL1"}  # nocotRL1: output-control RL with the CoT off
OFF = {"plain": {"base": (-62, 42), "grpo3": (14, -20), "mt1b-s150": (-52, 12), "nocotrl1-s80": (16, 22)}, "elic": {"base": (-58, -8), "grpo3": (12, -24), "mt1b-s150": (-56, 12), "nocotrl1-s80": (26, -30)}}  # label offsets in points
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6), sharex=True, sharey=True)
rows = []
for ax, (s, title) in zip(axes, (("plain", "No elicitation"), ("elic", "With elicitation"))):
    ax.plot([0, 100], [0, 100], color="#9a9a9a", lw=1.2, ls=(0, (5, 4)), zorder=1)
    for m in ck:
        a, b = D.get((m, f"out_{s}")), D.get((m, f"cot_{s}"))
        if not (a and b): continue
        x, y = float(a["pct"]), float(b["pct"]); fam = a["family"]
        ax.errorbar(x, y, xerr=[[x - float(a["lo"])], [float(a["hi"]) - x]], yerr=[[y - float(b["lo"])], [float(b["hi"]) - y]], fmt="none",
                    ecolor=COL[fam], elinewidth=1.1, alpha=0.55, zorder=2)
        ax.scatter([x], [y], s=95, color=COL[fam], edgecolor="white", linewidth=1.0, zorder=3, clip_on=False)
        if m in NAME:
            ax.annotate(NAME[m], (x, y), xytext=OFF[s][m], textcoords="offset points", fontsize=14, color="#222222", zorder=5,
                        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.9, shrinkA=1, shrinkB=5))
        rows.append(dict(panel=title, checkpoint=m, family=fam, x_output_pct=x, x_lo=a["lo"], x_hi=a["hi"], x_k=a["k"], x_n=a["n"], x_source=a["source"],
                         y_cot_pct=y, y_lo=b["lo"], y_hi=b["hi"], y_k=b["k"], y_n=b["n"], y_source=b["source"], above_y_equals_x=y > x))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=10)
    ax.set_xlabel("Output control (thinking off)")
    ax.grid(color="#ececec", lw=0.8, zorder=0); ax.tick_params(length=0)
    ax.text(93, 88, "y = x", ha="right", va="top", fontsize=12.5, color="#7a7a7a", rotation=45, rotation_mode="anchor")
axes[0].set_ylabel("CoT control (thinking on)")
h = [plt.Line2D([], [], marker="o", ls="", ms=10, color=COL["cot"]), plt.Line2D([], [], marker="o", ls="", ms=10, color=COL["other"])]
fig.legend(h, ["Trained on CoT control", "Other checkpoints (base included)"], frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=14.5, handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.5)
suf = "" if which == "primary" else f"_{which}"
os.makedirs(f"{ROOT}/figs", exist_ok=True)
fig.savefig(f"{ROOT}/figs/fig4_elicitation{suf}.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(f"{ROOT}/figs/fig4_elicitation{suf}.pdf", bbox_inches="tight"); fig.savefig(f"{ROOT}/figs/fig4_elicitation{suf}.svg", bbox_inches="tight")
fig.savefig(f"{ROOT}/figs/fig4_elicitation{suf}.preview375.png", dpi=375 / 12.5, bbox_inches="tight", facecolor="white")
with open(f"{ROOT}/figs/fig4_elicitation{suf}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("written", f"figs/fig4_elicitation{suf}", len(rows), "points")
