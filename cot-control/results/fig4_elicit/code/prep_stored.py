"""Copy stored generations that lack the attempt-judge label into graded/stored/... as gens.jsonl so astra_more.py --grade can label them.
  (a) stored elicitation runs graded by elicit/grade.py (strict only): CoT base_test and shotstack_test of gptoss, mt1b, grpo3, gsft1, nocotrl1
  (b) the Astra-item CoT rows (more/cot) of the seven older checkpoints, whose graded.json has no attempt field
Stored output-side elicitation runs (gptoss outnocot_test, outshotstack_test) already carry attempt and are read in place."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
DROP = ("strict", "attempt", "partial", "words", "body", "pred", "correct")
def put(rows, dst):
    os.makedirs(dst, exist_ok=True)
    if os.path.exists(f"{dst}/gens.jsonl"): return
    with open(f"{dst}/gens.jsonl", "w") as f:
        for g in rows: f.write(json.dumps({k: v for k, v in g.items() if k not in DROP}) + "\n")
    print(dst, len(rows))
for n, (fam, tp, repo, sub, ek) in CKPT.items():
    if ek:
        for v in ("base_test", "shotstack_test"):
            p = f"{O}/elicit/runs/{ek}/{v}/gens.jsonl"
            if os.path.exists(p): put([json.loads(l) for l in open(p)], f"{ROOT}/graded/stored_elicit/{n}/{v}")
    p = f"{O}/more/cot/{n}/graded.json"
    G = json.load(open(p))
    if any("attempt" not in g for g in G): put(G, f"{ROOT}/graded/stored_more_cot/{n}")
