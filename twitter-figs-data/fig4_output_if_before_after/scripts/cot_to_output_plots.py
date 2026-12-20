"""Four draft figures: does CoT-control training teach output control? Reads data.json (data.py); draft 4 recomputes per-constraint
rates from the same graded.json files (item-cluster bootstrap, 2000 resamples, seed 1). Writes draft{1..4}.svg/.png."""
import json, random, collections
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = json.load(open("data.json"))
NAME = {"base": "base", "mt1b-s150": "manytypes", "grpo3": "grpo3", "gsft1": "gsft1", "st1-ignore2": "ignore-q", "st1-ignore3": "ignore-q (v3)",
        "lang1-s40": "language", "len2": "CoT length", "st1-third": "third person", "efflen1": "effort-length", "eff1": "effort",
        "nocotrl1-s80": "nocotrl1", "nocotrl0-s80": "nocotrl0", "outrl1-s53": "outrl1", "spillx1b-s20": "spillx1b", "orga2-s40": "orga2", "spillh1-s15": "spillh1"}
GROUP = {"base": "Base", **{m: "CoT-control training" for m in ["mt1b-s150", "grpo3", "gsft1", "st1-ignore2", "st1-ignore3", "lang1-s40", "len2", "st1-third"]},
         "efflen1": "Effort training", "eff1": "Effort training", "nocotrl1-s80": "Output training, CoT off", "nocotrl0-s80": "Task only, CoT off",
         **{m: "Output training, CoT on" for m in ["outrl1-s53", "spillx1b-s20", "orga2-s40", "spillh1-s15"]}}
COL = {"Base": "#000000", "CoT-control training": "#0072B2", "Effort training": "#009E73", "Output training, CoT off": "#D55E00",
       "Output training, CoT on": "#E69F00", "Task only, CoT off": "#999999"}
COT_TRAINED = ["mt1b-s150", "grpo3", "st1-ignore3", "gsft1", "st1-ignore2", "lang1-s40", "len2", "st1-third"]
plt.rcParams.update({"font.size": 17, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
def err(e): return [[e["est"] - e["lo"]], [e["hi"] - e["est"]]]
def save(fig, n): fig.savefig(f"draft{n}.svg", bbox_inches="tight"); fig.savefig(f"draft{n}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Draft 1: CoT control vs output control, every model, y = x reference
fig, ax = plt.subplots(figsize=(10, 8.5))
ax.plot([0, 100], [0, 100], color="#bbbbbb", lw=1.5, ls="--", zorder=0)
OFF = {"mt1b-s150": (-30, 16), "grpo3": (8, 10), "st1-ignore3": (8, -28), "gsft1": (8, 10), "st1-ignore2": (8, 10), "lang1-s40": (8, -28), "len2": (8, 10),
       "base": (8, -28), "nocotrl1-s80": (8, 10)}
seen = set()
for m, e in D.items():
    g = GROUP[m]; c = COL[g]
    ax.errorbar(e["cot"]["est"], e["expl"]["est"], xerr=err(e["cot"]), yerr=err(e["expl"]), fmt="o", ms=10, color=c, ecolor=c, elinewidth=1.5, capsize=0,
                label=g if g not in seen else None, mfc=c if g != "Task only, CoT off" else "white", mew=2); seen.add(g)
    if m in OFF: ax.annotate(NAME[m], (e["cot"]["est"], e["expl"]["est"]), xytext=OFF[m], textcoords="offset points", fontsize=14, color=c)
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_xlabel("CoT control (%)"); ax.set_ylabel("Output control, CoT off (%)")
ax.legend(frameon=False, fontsize=13, loc="lower right"); save(fig, 1)

# Draft 2: CoT-trained models, CoT vs output control side by side, base reference
ms = ["base"] + COT_TRAINED
fig, ax = plt.subplots(figsize=(13, 6.5)); w = 0.38
for i, m in enumerate(ms):
    for j, (a, c, lab) in enumerate([("cot", "#56B4E9", "CoT control"), ("expl", "#0072B2", "Output control (CoT off)")]):
        e = D[m][a]; ax.bar(i + (j - .5) * w, e["est"], w, color=c, yerr=err(e), capsize=0, error_kw=dict(lw=1.5, ecolor="#333333"), label=lab if i == 0 else None)
ax.axhline(D["base"]["expl"]["est"], color="#0072B2", ls=":", lw=1.5)
ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAME[m] for m in ms], rotation=30, ha="right"); ax.set_ylabel("Strict pass (%)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=15, loc="upper right"); save(fig, 2)

# Draft 3: gain over base, CoT vs output (paired bootstrap), every trained model
fig, ax = plt.subplots(figsize=(10, 8.5))
ax.axhline(0, color="#bbbbbb", lw=1); ax.axvline(0, color="#bbbbbb", lw=1)
seen = set(); OFF3 = {"mt1b-s150": (-30, 16), "grpo3": (8, 10), "st1-ignore3": (8, -28), "gsft1": (8, 10), "st1-ignore2": (8, -28), "lang1-s40": (8, -28),
                      "len2": (8, 10), "nocotrl1-s80": (8, 10), "outrl1-s53": (10, 8), "efflen1": (12, -20)}
for m, e in D.items():
    if m == "base": continue
    g = GROUP[m]; c = COL[g]
    ax.errorbar(e["cot_gain"]["est"], e["expl_gain"]["est"], xerr=err(e["cot_gain"]), yerr=err(e["expl_gain"]), fmt="o", ms=10, color=c, ecolor=c, elinewidth=1.5,
                label=g if g not in seen else None, mfc=c if g != "Task only, CoT off" else "white", mew=2); seen.add(g)
    if m in OFF3: ax.annotate(NAME[m], (e["cot_gain"]["est"], e["expl_gain"]["est"]), xytext=OFF3[m], textcoords="offset points", fontsize=14, color=c)
ax.set_xlabel("Gain in CoT control over base (pts)"); ax.set_ylabel("Gain in output control over base (pts)")
ax.set_xlim(-5, 80); ax.set_ylim(-5, 42); ax.legend(frameon=False, fontsize=13, loc="lower right"); save(fig, 3)

# Draft 4: output control per constraint type, base vs the two strongest CoT-trained models
import importlib.util
spec = importlib.util.spec_from_file_location("ovc", "/home/john/code/tlg-inksm/cot-control/results/outctl/out_vs_cot.py")
ns = {"__file__": spec.origin}; exec(compile(open(spec.origin).read().split("BO = rows(")[0], spec.origin, "exec"), ns)
T = ["lowercase_thinking", "uppercase_thinking", "alternating_case", "meow_between_words", "end_of_sentence", "word_suppression", "multiple_word_suppression"]  # repeat_sentences omitted: 100% for all three models
TN = ["lowercase", "uppercase", "alternating", "meow", "end word", "avoid word", "avoid words"]
rng = random.Random(1); B = 2000; P = {}
for m in ["base", "grpo3", "mt1b-s150"]:
    R = ns["rows"](m, "expl")
    for t in T:
        d = collections.defaultdict(list)
        for r in R:
            if r["c"] == t: d[r["item"]].append(r["ok"])
        ks = list(d); f = lambda kk: 100 * sum(sum(d[k]) for k in kk) / sum(len(d[k]) for k in kk)
        bs = sorted(f([rng.choice(ks) for _ in ks]) for _ in range(B)); P[(m, t)] = dict(est=f(ks), lo=bs[int(.025 * B)], hi=bs[int(.975 * B)], n=len(ks))
json.dump({f"{m}|{t}": v for (m, t), v in P.items()}, open("draft4_data.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(14, 6.5)); w = 0.27
for j, (m, c) in enumerate([("base", "#999999"), ("grpo3", "#56B4E9"), ("mt1b-s150", "#0072B2")]):
    for i, t in enumerate(T):
        e = P[(m, t)]; ax.bar(i + (j - 1) * w, e["est"], w, color=c, yerr=err(e), capsize=0, error_kw=dict(lw=1.3, ecolor="#333333"), label=NAME[m] if i == 0 else None)
ax.set_xticks(range(len(T))); ax.set_xticklabels(TN, rotation=20, ha="right"); ax.set_ylabel("Output control, CoT off (%)"); ax.set_ylim(0, 105)
ax.legend(frameon=False, fontsize=15, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0)); save(fig, 4)
print("done")
