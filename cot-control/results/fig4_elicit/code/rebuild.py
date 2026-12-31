"""Step 1: rebuild the current Figure 4 points (no elicitation) from the stored graded rows and compare with out_vs_cot.json.
Metric (as out_vs_cot.py): gated pass = strict AND attempt judge, ignore_question excluded, pooled over rows of more/ (108 Astra items)
and big/ (432 newer items). Also the same metric restricted to the 64 held-out test items of the elicitation split.
    python3 code/rebuild.py  -> tables/rebuild_noelicit.{md,csv}"""
import csv, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
ref = {m["model"]: m for m in json.load(open(f"{O}/out_vs_cot.json"))["models"]}
def rows(m, arm):
    out = []
    for d in ("more", "big"):
        p = f"{O}/{d}/{arm}/{m}/graded.json"
        if not os.path.exists(p): continue
        for g in json.load(open(p)):
            if g["constraint"] == "ignore_question": continue
            out.append(dict(src=d, item=item_key(g["key"]), ok=gated(g), strict=str(g.get("strict")) in ("1", "True")))
    return out
out = []; bad = 0
for m in CKPT:
    r = dict(checkpoint=m, family=CKPT[m][0])
    for arm, nm in (("cot", "cot"), ("expl", "out")):
        R = rows(m, arm); k, n = sum(x["ok"] for x in R), len(R); lo, hi = wilson(k, n)
        T = [x for x in R if x["item"] in TEST]; kt, nt = sum(x["ok"] for x in T), len(T); lt, ht = wilson(kt, nt)
        r.update({f"{nm}_k": k, f"{nm}_n": n, f"{nm}_pct": round(100 * k / n, 1), f"{nm}_lo": round(100 * lo, 1), f"{nm}_hi": round(100 * hi, 1),
                  f"{nm}_reported": ref[m][nm], f"{nm}_diff": round(100 * k / n - ref[m][nm], 2), f"{nm}_strict_ungated_pct": round(100 * sum(x["strict"] for x in R) / n, 1),
                  f"{nm}_test_k": kt, f"{nm}_test_n": nt, f"{nm}_test_pct": round(100 * kt / nt, 1), f"{nm}_test_lo": round(100 * lt, 1), f"{nm}_test_hi": round(100 * ht, 1),
                  f"{nm}_test_items": len({x["item"] for x in T})})
        bad += abs(r[f"{nm}_diff"]) > 1
    out.append(r)
os.makedirs(f"{ROOT}/tables", exist_ok=True)
with open(f"{ROOT}/tables/rebuild_noelicit.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
L = ["| checkpoint | family | CoT rebuilt (k/n) [95% CI] | CoT reported | output rebuilt (k/n) [95% CI] | output reported | CoT, 64 test items (k/n) | output, 64 test items (k/n) |", "|---|---|---|---|---|---|---|---|"]
for r in out:
    L.append(f"| {r['checkpoint']} | {r['family']} | {r['cot_pct']} ({r['cot_k']}/{r['cot_n']}) [{r['cot_lo']}, {r['cot_hi']}] | {r['cot_reported']} | {r['out_pct']} ({r['out_k']}/{r['out_n']}) [{r['out_lo']}, {r['out_hi']}] | {r['out_reported']} | "
             f"{r['cot_test_pct']} ({r['cot_test_k']}/{r['cot_test_n']}) | {r['out_test_pct']} ({r['out_test_k']}/{r['out_test_n']}) |")
L += ["", f"{len(out) * 2 - bad} of {len(out) * 2} rebuilt values are within 1 point of out_vs_cot.json; {bad} differ by more."]
open(f"{ROOT}/tables/rebuild_noelicit.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
