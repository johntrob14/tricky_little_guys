"""Agreement of the local attempt judge (gpt-oss-120b on the vLLM server) with the stored OpenRouter attempt labels, on stored rows that
have both. Also checks that strict (rule-graded) is identical. python3 code/judge_check.py -> tables/judge_check.md"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
L = ["| stored cell | rows | stored attempt = yes | local attempt = yes | agree | stored yes, local no | stored no, local yes | strict identical | gated pass stored | gated pass local |", "|---|---|---|---|---|---|---|---|---|---|"]
T = [0] * 4
for d in sorted(glob.glob(f"{ROOT}/graded/judge_check/*")):
    if not os.path.exists(f"{d}/graded.json"): continue
    arm, m = os.path.basename(d).split("_", 1)
    A = {(g["key"], g["sample_idx"]): g for g in json.load(open(f"{O}/more/{arm}/{m}/graded.json")) if g["constraint"] != "ignore_question"}
    B = {(g["key"], g["sample_idx"]): g for g in json.load(open(f"{d}/graded.json")) if g["constraint"] != "ignore_question"}
    ks = sorted(set(A) & set(B)); a = [A[k]["attempt"] is True for k in ks]; b = [B[k]["attempt"] is True for k in ks]
    ag = sum(x == y for x, y in zip(a, b)); yn = sum(x and not y for x, y in zip(a, b)); ny = sum(y and not x for x, y in zip(a, b))
    st = sum(str(A[k]["strict"]) == str(B[k]["strict"]) for k in ks)
    L.append(f"| more/{arm}/{m} | {len(ks)} | {sum(a)} | {sum(b)} | {ag} ({100 * ag / len(ks):.1f}%) | {yn} | {ny} | {st}/{len(ks)} | {sum(gated(A[k]) for k in ks)} | {sum(gated(B[k]) for k in ks)} |")
    T[0] += len(ks); T[1] += ag
L += ["", f"Overall agreement {T[1]}/{T[0]} ({100 * T[1] / max(T[0], 1):.1f}%)."]
open(f"{ROOT}/tables/judge_check.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
