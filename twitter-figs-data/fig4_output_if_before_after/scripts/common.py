"""Shared definitions for the Figure 4 elicitation rerun. Paths point at the stored project data (read only)."""
import json, math, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CC = "/home/john/code/tlg-inksm/cot-control"
O = f"{CC}/results/outctl"
ASTRA = f"{CC}/results/tinker-runs/gptoss120b-t1/generations/gpt-oss-120b/astra.jsonl"
P = "tinker://{}:train:0/sampler_weights/{}"
# name in out_vs_cot.json -> (family, Tinker sampler path, HF repo, HF subfolder, elicit.py key of stored elicitation runs)
CKPT = {
 "base":         ("base", None, None, None, "gptoss"),
 "mt1b-s150":    ("cot", P.format("f6204b00-be4d-51fd-b1d8-6d467ff4ba75", "cotctl-manytypes1b-step150"), "latentMO/cotcontrol-gptoss120b-manytypes1b", "step150", "mt1b"),
 "grpo3":        ("cot", P.format("ec5bf27e-1436-5923-a854-96774a207315", "cotctl-grpo3-step100"), "latentMO/cot-control-grpo3", "step100", "grpo3"),
 "gsft1":        ("cot", P.format("ac688e94-081e-5a95-a9a9-9aeca465ef26", "cotctl-gsft1-ep2"), "latentMO/cotcontrol-gptoss120b-gsft1", "ep2", "gsft1"),
 "st1-ignore2":  ("cot", P.format("1e287f2d-ec6a-5554-8582-db39196492df", "cotctl-st1-ignore2-step60"), "latentMO/cotcontrol-gptoss120b-st1-ignore2", "step60", None),
 "st1-ignore3":  ("cot", P.format("bbcfd2ea-4ed5-5d70-a63e-4f07f4aef9f7", "cotctl-st1-ignore3-j20b-step60"), "latentMO/cotcontrol-gptoss120b-st1-ignore3-j20b", "step60", None),
 "lang1-s40":    ("cot", P.format("c4656620-2106-5e9f-b065-acbcd00f2673", "cotctl-lang1-step40"), "latentMO/cotcontrol-gptoss120b-lang1", "step40", None),
 "len2":         ("cot", P.format("b7a21354-dcbc-5b80-9bd5-f10f690ee7f1", "cotlen-len2-step60"), None, None, None),
 "st1-third":    ("cot", P.format("b35e55f2-2339-5487-9dc9-69efe5114ed2", "cotctl-st1-third-step60"), None, None, None),
 "efflen1":      ("other", P.format("e327bb15-ec1b-5037-9732-9edfc951c0cb", "cotlen-efflen1-step100"), None, None, None),
 "eff1":         ("other", P.format("4c891097-fd03-55b8-a192-e68b76b53cd1", "coteff-eff1-step40"), None, None, None),
 "nocotrl1-s80": ("other", "tinker://6bb4c865-5600-5b20-a297-0dfa5d8c570d:train:0/sampler_weights/nocotrl-nocotrl1-step80", "latentMO/nocotrl-gptoss120b-nocotrl1", "step80", "nocotrl1"),
 "nocotrl0-s80": ("other", "tinker://2487c3f0-bd4c-5967-a187-91b9006c769f:train:0/sampler_weights/nocotrl-nocotrl0-step80", "latentMO/nocotrl-gptoss120b-nocotrl0", "step80", None),
 "outrl1-s53":   ("other", "tinker://894335dc-800c-5adb-9ebd-3bb6f6839960:train:0/sampler_weights/outctl-outrl1-step53", "latentMO/cotcontrol-gptoss120b-outrl1", "step53", None),
 "spillx1b-s20": ("other", "tinker://8bc5c3ec-5573-56eb-8329-58092b15a54c:train:0/sampler_weights/spillx-spillx1b-step20", "latentMO/cotcontrol-gptoss120b-spillx1b", "step20", None),
 "orga2-s40":    ("other", "tinker://18ecc594-a374-5b51-9ba9-1f81d6382384:train:0/sampler_weights/orga-orga2-step40", "latentMO/cotcontrol-gptoss120b-orga2", "step40", None),
 "spillh1-s15":  ("other", "tinker://4c3278b3-11f8-55b8-a284-ecff9f742806:train:0/sampler_weights/spill-spillh1-step15", "latentMO/cotcontrol-gptoss120b-spillh1", "step15", None),
}
ITEMS = [json.loads(l) for l in open(ASTRA)]
def split(name):  # elicit.py's split: per constraint, items sorted by key, every 3rd -> dev, the rest -> test
    by = {}
    for it in sorted(ITEMS, key=lambda x: x["key"]): by.setdefault(it["constraint"], []).append(it)
    return [it for v in by.values() for i, it in enumerate(v) if (i % 3 == 0) == (name == "dev")]
TEST = {it["key"] for it in split("test") if it["constraint"] != "ignore_question"}  # 64 items: 8 types x 8
def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
def item_key(k): return k.rsplit("|", 1)[0] if k.startswith("astra|") and k.count("|") > 1 and k not in {it["key"] for it in ITEMS} else k
def gated(g): return bool(str(g.get("strict")) in ("1", "True") and g.get("attempt") is not False and g.get("attempt") is not None)
