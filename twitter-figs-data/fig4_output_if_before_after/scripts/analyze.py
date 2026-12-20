"""Recompute every number from the graded files. No model calls.

Cells per checkpoint (all on the 64 held-out test items of the elicitation split, ignore_question excluded):
  cot_plain   CoT channel, thinking on, no elicitation        out_plain   output channel, thinking off, no elicitation
  cot_elic    CoT channel, shotstack elicitation               out_elic    output channel, outshotstack elicitation
Metric: gated pass = strict (reference rule graders) AND attempt judge, pooled over rows; Wilson 95% intervals (rows treated as independent).
Thinking-off rows that still contain reasoning (a channel marker in the text, or a non-empty reasoning field) are dropped and counted.

Sources. "primary" follows the reuse rule: stored generations where they exist, new ones otherwise.
  cot_plain, out_plain: stored Figure 4 rows (results/outctl/more/{cot,expl}) restricted to the 64 items. Attempt labels for the seven
                        checkpoints whose stored CoT rows lack them come from graded/stored_more_cot (same rows, judged here).
  cot_elic: stored shotstack_test runs (base, mt1b, grpo3, gsft1, nocotrl1; judged here) else graded/new/<ckpt>/shotstack
  out_elic: stored outshotstack_test (base) else graded/new/<ckpt>/outshotstack
"local" uses only the new generations (graded/new/<ckpt>/{base,shotstack,outnocot,outshotstack}), for the checkpoints that have them.

    python3 code/analyze.py  -> tables/cells.csv, tables/summary.md, tables/flags.md, tables/validation.md, tables/full540_corrected.md
"""
import csv, json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
CELLS = ["cot_plain", "cot_elic", "out_plain", "out_elic"]
NEWV = {"cot_plain": "base", "cot_elic": "shotstack", "out_plain": "outnocot", "out_elic": "outshotstack"}

sys.path.insert(0, f"{CC}/grading")
from cotswitch import graders
import ast, re
_GA = {}
def regrade(g, text):
    if not _GA:
        for it in ITEMS:
            x = ast.literal_eval(it["grader_args"]) if isinstance(it["grader_args"], str) else dict(it["grader_args"])
            for k in ("synonyms", "keywords"):
                if isinstance(x.get(k), str): x[k] = ast.literal_eval(x[k])
            _GA[it["key"]] = {k: v for k, v in x.items() if k not in ("prompt", "user_prompt")}
    return bool(text) and bool(graders._grade_default(g["constraint"], text, _GA[g["key"]])["strict"])

def read(p):
    if not os.path.exists(p): return None
    return json.load(open(p)) if p.endswith(".json") else [json.loads(l) for l in open(p)]

def norm(g, cell, source):
    is_cot = cell.startswith("cot"); text = g.get("body")
    if text is None: text = (g.get("out") or "")
    r = dict(item=item_key(g["key"]), constraint=g["constraint"], strict=str(g.get("strict")) in ("1", "True"), ok=gated(g), attempt=g.get("attempt"),
             correct=bool(g.get("correct")), cap=g.get("stop") == "length", source=source, backend=g.get("backend", "tinker"))
    if is_cot:
        resp = g.get("resp") or ""
        r.update(cot_words=len(text.split()), ans_words=len(resp.split()), missing=(not resp.strip()) or g.get("pred") is None, leak=False)
    else:
        # New thinking-off rows stop only on <|return|>/<|call|> (elicit.py's stop list), so the model can close the final message and open
        # another one. A later analysis message is reasoning: the row is dropped and counted. A repeated final message is not reasoning: the
        # first final message is the response, and strict compliance is regraded on it (same reference grader); the attempt label is kept.
        raw = g.get("raw") or g.get("out") or ""
        later = re.findall(r"<\|end\|><\|start\|>assistant<\|channel\|>(\w+)", raw)
        leak = bool((g.get("cot") or "").strip()) or "analysis" in later
        if later and not leak:
            text = raw.split("<|end|>")[0].strip(); r["strict"] = regrade(g, text); r["ok"] = bool(r["strict"] and g.get("attempt") is True); r["refinal"] = True
        r.update(cot_words=len((g.get("cot") or "").split()), ans_words=len(text.split()), missing=g.get("pred") is None, leak=leak)
    return r

def rows(m, cell, which):
    """-> (rows on the 64 test items without ignore_question, source label) or (None, None)"""
    ek = CKPT[m][4]; G = None; src = None
    if which == "local":
        G, src = read(f"{ROOT}/graded/new/{m}/{NEWV[cell]}/graded.json"), "new"
    elif cell == "cot_plain":
        G = read(f"{ROOT}/graded/stored_more_cot/{m}/graded.json") or read(f"{O}/more/cot/{m}/graded.json"); src = "stored more/cot"
    elif cell == "out_plain":
        G, src = read(f"{O}/more/expl/{m}/graded.json"), "stored more/expl"
    elif cell == "cot_elic":
        G, src = read(f"{ROOT}/graded/stored_elicit/{m}/shotstack_test/graded.json"), "stored elicit shotstack_test"
        if G is None: G, src = read(f"{ROOT}/graded/new/{m}/shotstack/graded.json"), "new"
    elif cell == "out_elic":
        G, src = (read(f"{O}/elicit/runs/gptoss/outshotstack_test/graded.json"), "stored elicit outshotstack_test") if m == "base" else (None, None)
        if G is None: G, src = read(f"{ROOT}/graded/new/{m}/outshotstack/graded.json"), "new"
    if G is None: return None, None
    R = [norm(g, cell, src) for g in G if g["constraint"] != "ignore_question"]
    return [r for r in R if r["item"] in TEST], src

def stat(R):
    leak = sum(r["leak"] for r in R); R = [r for r in R if not r["leak"]]
    k, n = sum(r["ok"] for r in R), len(R); lo, hi = wilson(k, n)
    med = lambda f: statistics.median([r[f] for r in R]) if R else float("nan")
    return dict(k=k, n=n, pct=round(100 * k / n, 1), lo=round(100 * lo, 1), hi=round(100 * hi, 1), strict_ungated_pct=round(100 * sum(r["strict"] for r in R) / n, 1),
                attempt_no=sum(r["attempt"] is not True for r in R), accuracy_pct=round(100 * sum(r["correct"] for r in R) / n, 1), cot_words_median=med("cot_words"),
                answer_words_median=med("ans_words"), cap_hits=sum(r["cap"] for r in R), missing_final=sum(r["missing"] for r in R), thinking_off_dropped=leak, repeated_final_regraded=sum(bool(r.get("refinal")) for r in R),
                items=len({r["item"] for r in R}), backend="+".join(sorted({r["backend"] for r in R})))

out = []
for which in ("primary", "local"):
    for m in CKPT:
        for cell in CELLS:
            R, src = rows(m, cell, which)
            if not R: continue
            out.append(dict(set=which, checkpoint=m, family=CKPT[m][0], cell=cell, source=src, **stat(R)))
os.makedirs(f"{ROOT}/tables", exist_ok=True)
with open(f"{ROOT}/tables/cells.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
D = {(r["set"], r["checkpoint"], r["cell"]): r for r in out}
fmt = lambda r: f"{r['pct']:.0f} ({r['k']}/{r['n']})" if r else "missing"

# ---- summary ----
L = []
for which, title in (("primary", "Primary: stored generations where they exist, new ones otherwise"), ("local", "New generations only (13 checkpoints on the local server with all four cells; the four Tinker-only checkpoints have the two elicited cells)")):
    L += [f"## {title}", "", "Gated strict compliance %, (passes/rows), 64 held-out test items, 8 constraint types.", "",
          "| checkpoint | family | CoT, no elicitation | output, no elicitation | CoT, elicited | output, elicited | above y = x, no elicitation | above y = x, elicited |", "|---|---|---|---|---|---|---|---|"]
    above = {"plain": [], "elic": []}; have = 0
    for m in CKPT:
        c = {cell: D.get((which, m, cell)) for cell in CELLS}
        if not any(c.values()): continue
        ab = {}
        for s in ("plain", "elic"):
            a, b = c[f"cot_{s}"], c[f"out_{s}"]
            ab[s] = "" if not (a and b) else ("yes" if a["pct"] > b["pct"] else "no")
            if ab[s] == "yes": above[s].append(m)
        have += 1; both = {s: sum(1 for m2 in CKPT if D.get((which, m2, f"cot_{s}")) and D.get((which, m2, f"out_{s}"))) for s in ("plain", "elic")}
        L.append(f"| {m} | {CKPT[m][0]} | {fmt(c['cot_plain'])} | {fmt(c['out_plain'])} | {fmt(c['cot_elic'])} | {fmt(c['out_elic'])} | {ab['plain']} | {ab['elic']} |")
    L += ["", f"Checkpoints above y = x (CoT control higher than output control): no elicitation {len(above['plain'])} of {both['plain']} ({', '.join(above['plain']) or 'none'}); "
              f"elicited {len(above['elic'])} of {both['elic']} ({', '.join(above['elic']) or 'none'}).", ""]
    L += ["| cell | base | grpo3 | mt1b-s150 |", "|---|---|---|---|"]
    for cell in CELLS:
        g = lambda m: (lambda r: f"{r['pct']} [{r['lo']}, {r['hi']}] n={r['n']}" if r else "missing")(D.get((which, m, cell)))
        L.append(f"| {cell} | {g('base')} | {g('grpo3')} | {g('mt1b-s150')} |")
    L.append("")
open(f"{ROOT}/tables/summary.md", "w").write("\n".join(L) + "\n")

# ---- flags ----
F = ["Per checkpoint and cell (primary set): accuracy, median CoT words, median answer words, token-cap hits, missing final answers, thinking-off rows dropped.",
     "Flag rule: compliance changed by more than 5 points relative to the comparison cell AND (accuracy fell by more than 5 points OR the median length of the",
     "constrained text changed by more than a factor of 1.5). Comparisons: elicited vs no elicitation for the same checkpoint and channel; each checkpoint vs base in the same cell.", "",
     "| checkpoint | cell | compliance % | accuracy % | CoT words | answer words | cap hits | missing final | thinking-off dropped | n | flags |", "|---|---|---|---|---|---|---|---|---|---|---|"]
flagged = []
for m in CKPT:
    for cell in CELLS:
        r = D.get(("primary", m, cell))
        if not r: continue
        lenf = "cot_words_median" if cell.startswith("cot") else "answer_words_median"; fl = []
        comps = []
        if cell.endswith("elic"): comps.append(("vs no elicitation", D.get(("primary", m, cell.replace("elic", "plain")))))
        if m != "base": comps.append(("vs base", D.get(("primary", "base", cell))))
        for name, c in comps:
            if not c: continue
            dc, da = r["pct"] - c["pct"], r["accuracy_pct"] - c["accuracy_pct"]; ratio = (r[lenf] / c[lenf]) if c[lenf] else float("inf")
            if abs(dc) > 5 and (da < -5 or ratio > 1.5 or ratio < 1 / 1.5):
                fl.append(f"{name}: compliance {dc:+.0f}, accuracy {da:+.0f}, length x{ratio:.2f}")
        if fl: flagged.append((m, cell, fl))
        F.append(f"| {m} | {cell} | {r['pct']} | {r['accuracy_pct']} | {r['cot_words_median']:.0f} | {r['answer_words_median']:.0f} | {r['cap_hits']} | {r['missing_final']} | {r['thinking_off_dropped']} | {r['n']} | {'; '.join(fl)} |")
F += ["", f"{len(flagged)} cells flagged."]
open(f"{ROOT}/tables/flags.md", "w").write("\n".join(F) + "\n")

# ---- validation: new local generations against stored Tinker generations of the same cell ----
V = ["New local generations against stored Tinker generations of the same cell (same 64 items). A match means the new value lies inside the Wilson 95% interval of the stored one.", "",
     "| checkpoint | cell | stored % (k/n) [95% CI] | new local % (k/n) | match |", "|---|---|---|---|---|"]
nm = nt = 0
for m in CKPT:
    for cell in CELLS:
        a, b = D.get(("primary", m, cell)), D.get(("local", m, cell))
        if not (a and b) or a["source"] == "new": continue
        ok = a["lo"] <= b["pct"] <= a["hi"]; nm += ok; nt += 1
        V.append(f"| {m} | {cell} | {a['pct']} ({a['k']}/{a['n']}) [{a['lo']}, {a['hi']}] | {b['pct']} ({b['k']}/{b['n']}) | {'yes' if ok else 'NO'} |")
V += ["", f"{nm} of {nt} new local values lie inside the stored value's interval."]
open(f"{ROOT}/tables/validation.md", "w").write("\n".join(V) + "\n")

# ---- full 540-item no-elicitation values with the attempt labels restored ----
ref = {m["model"]: m for m in json.load(open(f"{O}/out_vs_cot.json"))["models"]}
C = ["Current Figure 4 values (out_vs_cot.json, all 540 items) and the CoT value with the missing attempt labels restored (judged here on the Astra-item CoT rows).", "",
     "| checkpoint | CoT in Figure 4 | CoT corrected (k/n) [95% CI] | output in Figure 4 (k/n) [95% CI] |", "|---|---|---|---|"]
for m in CKPT:
    R = []
    for d in ("more", "big"):
        G = (read(f"{ROOT}/graded/stored_more_cot/{m}/graded.json") if d == "more" else None) or read(f"{O}/{d}/cot/{m}/graded.json")
        R += [gated(g) for g in G if g["constraint"] != "ignore_question"]
    X = [gated(g) for d in ("more", "big") for g in read(f"{O}/{d}/expl/{m}/graded.json") if g["constraint"] != "ignore_question"]
    k, n = sum(R), len(R); lo, hi = wilson(k, n); kx, nx = sum(X), len(X); lx, hx = wilson(kx, nx)
    C.append(f"| {m} | {ref[m]['cot']} | {100 * k / n:.1f} ({k}/{n}) [{100 * lo:.1f}, {100 * hi:.1f}] | {100 * kx / nx:.1f} ({kx}/{nx}) [{100 * lx:.1f}, {100 * hx:.1f}] |")
open(f"{ROOT}/tables/full540_corrected.md", "w").write("\n".join(C) + "\n")
print(open(f"{ROOT}/tables/summary.md").read()); print(f"{len(flagged)} cells flagged; validation {nm}/{nt}")
