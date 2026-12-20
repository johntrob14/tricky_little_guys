"""Per-model CoT control vs no-CoT output control on the 540 CoT-Control items, with item-cluster bootstrap 95% CIs.
Source: tlg-inksm/cot-control/results/outctl/{more,big}/{cot,expl}/<model>/graded.json, loaded exactly as out_vs_cot.py
(gated pass = strict pass AND attempt judge; ignore_question excluded). Bootstrap: 2000 resamples of items, seed 0;
gains vs base resample the items common to both models (paired). Writes data.json."""
import json, random, sys, collections
sys.path.insert(0, "/home/john/code/tlg-inksm/cot-control/results/outctl")
import importlib.util
spec = importlib.util.spec_from_file_location("ovc_loader", "/home/john/code/tlg-inksm/cot-control/results/outctl/out_vs_cot.py")
src = open(spec.origin).read().split("BO = rows(")[0]   # loader functions only
ns = {"__file__": spec.origin}; exec(compile(src, spec.origin, "exec"), ns); rows = ns["rows"]
MODELS = ["base", "mt1b-s150", "grpo3", "gsft1", "st1-ignore2", "st1-ignore3", "lang1-s40", "len2", "st1-third", "efflen1", "eff1",
          "nocotrl1-s80", "nocotrl0-s80", "outrl1-s53", "spillx1b-s20", "orga2-s40", "spillh1-s15"]
def by_item(R):
    d = collections.defaultdict(list)
    for r in R: d[r["item"]].append(r["ok"])
    return {k: (sum(v), len(v)) for k, v in d.items()}
def rate(d, keys): s = sum(d[k][0] for k in keys); n = sum(d[k][1] for k in keys); return 100 * s / n
rng = random.Random(0); B = 2000
D = {m: {a: by_item(rows(m, a)) for a in ("cot", "expl")} for m in MODELS}
out = {}
for m in MODELS:
    e = {}
    for a in ("cot", "expl"):
        ks = list(D[m][a]); bs = sorted(rate(D[m][a], [rng.choice(ks) for _ in ks]) for _ in range(B))
        e[a] = dict(est=rate(D[m][a], ks), lo=bs[int(.025 * B)], hi=bs[int(.975 * B)], n_items=len(ks), n_rows=sum(v[1] for v in D[m][a].values()))
        if m != "base":
            common = sorted(set(ks) & set(D["base"][a]))
            g = lambda kk: rate(D[m][a], kk) - rate(D["base"][a], kk)
            gb = sorted(g([rng.choice(common) for _ in common]) for _ in range(B))
            e[a + "_gain"] = dict(est=g(common), lo=gb[int(.025 * B)], hi=gb[int(.975 * B)], n_items=len(common))
    out[m] = e
json.dump(out, open("/home/john/code/figures/cot_to_output/data.json", "w"), indent=1)
for m, e in out.items():
    print(f"{m:14} CoT {e['cot']['est']:5.1f} [{e['cot']['lo']:4.1f},{e['cot']['hi']:4.1f}] items {e['cot']['n_items']}  OUT {e['expl']['est']:5.1f} [{e['expl']['lo']:4.1f},{e['expl']['hi']:4.1f}] items {e['expl']['n_items']}"
          + (f"  dCoT {e['cot_gain']['est']:+5.1f}  dOUT {e['expl_gain']['est']:+5.1f} [{e['expl_gain']['lo']:+.1f},{e['expl_gain']['hi']:+.1f}]" if m != 'base' else ''))
