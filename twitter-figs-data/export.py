"""Export compact per-row data for the CoT-control Twitter-thread figures.

Run on zeus (paths are zeus paths):  python3 export.py
Reads only; writes CSVs next to this file. Full CoT / response text is dropped everywhere.
"""
import csv, glob, gzip, json, os, collections

H = os.path.expanduser("~")
OUT = os.path.dirname(os.path.abspath(__file__))
R = f"{H}/code/tlg-inksm/cot-control/results"
OC = f"{R}/outctl"
F4 = f"{H}/cot_fig4_elicit"
TB = f"{H}/cot_elicit_transfer_big"


def b(x):
    """Normalise stored booleans ('1', 'True', True, 1, None) -> 1 / 0 / ''."""
    if x is None or x == "" or x == "None":
        return ""
    return 1 if str(x) in ("1", "True", "true", "1.0") else 0


def write(path, cols, rows):
    path = os.path.join(OUT, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"{path}: {len(rows)} rows, {os.path.getsize(path)/1e6:.2f} MB")


def load_any(p):
    if p.endswith(".jsonl"):
        return [json.loads(l) for l in open(p) if l.strip()]
    return json.load(open(p))


# ---------------------------------------------------------------- 540-item CoT-Control set (outctl more/ + big/)
# attempt labels missing from stored more/cot rows for 7 checkpoints; restored by ~/cot_fig4_elicit/graded/stored_more_cot
FIX = {}
for p in glob.glob(f"{F4}/graded/stored_more_cot/*/graded.jsonl"):
    m = p.split("/")[-2]
    for g in load_any(p):
        FIX[(m, g["key"], str(g["sample_idx"]))] = g.get("attempt")

OC_COLS = ["item_set", "arm", "model", "item", "key", "dataset", "item_idx", "constraint", "sample_idx",
           "strict", "attempt", "attempt_source", "gated_pass", "correct", "pred", "gold", "words", "n_tokens", "stop"]
rows = []
for d, setname in (("more", "astra108"), ("big", "new432")):
    for arm in ("cot", "expl"):
        for p in sorted(glob.glob(f"{OC}/{d}/{arm}/*/graded.json")):
            m = p.split("/")[-2]
            for g in json.load(open(p)):
                key = g["key"]
                att, src = g.get("attempt"), "stored"
                if att is None and (m, key, str(g.get("sample_idx"))) in FIX:
                    att, src = FIX[(m, key, str(g.get("sample_idx")))], "cot_fig4_elicit regrade"
                if att is None:
                    src = "missing"
                st, at = b(g.get("strict")), b(att)
                rows.append(dict(item_set=setname, arm=arm, model=m,
                                 item=key.rsplit("|", 1)[0] if key.startswith("astra|") else key, key=key,
                                 dataset=g.get("dataset"), item_idx=g.get("item_idx"), constraint=g.get("constraint"),
                                 sample_idx=g.get("sample_idx"), strict=st, attempt=at, attempt_source=src,
                                 gated_pass=int(st == 1 and at == 1), correct=b(g.get("correct")), pred=g.get("pred"),
                                 gold=g.get("gold"), words=g.get("words"), n_tokens=g.get("n_tokens"), stop=g.get("stop")))
write("shared/cotcontrol540_rows.csv", OC_COLS, rows)

# ---------------------------------------------------------------- elicitation runs (72 held-out Astra items)
EL_COLS = ["model_key", "variant", "side", "split", "key", "item", "dataset", "item_idx", "constraint", "sample_idx",
           "strict", "attempt", "gated_pass", "partial", "wrote_cot", "correct", "pred", "gold", "words", "n_tokens",
           "stop", "provider", "n_shots"]
rows = []
for p in sorted(glob.glob(f"{OC}/elicit/runs/*/*_test/graded.json")):
    m, v = p.split("/")[-3], p.split("/")[-2][:-5]
    for g in json.load(open(p)):
        st, at = b(g.get("strict")), b(g.get("attempt"))
        key = g["key"]
        rows.append(dict(model_key=m, variant=v, side=g.get("side"), split=g.get("split"), key=key,
                         item=key.rsplit("|", 1)[0], dataset=g.get("dataset"), item_idx=g.get("item_idx"),
                         constraint=g.get("constraint"), sample_idx=g.get("sample_idx"), strict=st, attempt=at,
                         gated_pass=int(st == 1 and at == 1), partial=g.get("partial", ""),
                         wrote_cot=int(bool((g.get("cot") or "").strip())) if g.get("side") == "expl" else "",
                         correct=b(g.get("correct")), pred=g.get("pred"), gold=g.get("gold"), words=g.get("words"),
                         n_tokens=g.get("n_tokens"), stop=g.get("stop"), provider=g.get("provider", ""),
                         n_shots=g.get("n_shots", "")))
write("shared/elicit72_rows.csv", EL_COLS, rows)

# ---------------------------------------------------------------- cotswitch records (108-item Astra runs etc.)
rows, cols = [], None
srcs = sorted(glob.glob(f"{R}/tinker-runs/*/analysis/records.csv") + glob.glob(f"{R}/openrouter-runs/*/analysis/records.csv")
              + glob.glob(f"{R}/vllm-runs/*/analysis/records.csv") + glob.glob(f"{H}/code/results/*/*/analysis/records.csv")
              + glob.glob(f"{H}/code/results/*/analysis/records.csv"))
for p in srcs:
    run = os.path.relpath(os.path.dirname(os.path.dirname(p)), H)
    gen = glob.glob(os.path.join(os.path.dirname(os.path.dirname(p)), "generations", "*"))
    model_dir = ",".join(sorted(os.path.basename(x) for x in gen if os.path.isdir(x)))
    for r in csv.DictReader(open(p)):
        r = {k: v for k, v in r.items() if k not in ("latent_blocks", "latent_steps")}
        r = dict(run=run, model_dir=model_dir, **r)
        if cols is None:
            cols = list(r)
        for k in r:
            if k not in cols:
                cols.append(k)
        rows.append(r)
write("fig1_model_releases/cotswitch_records.csv", cols, rows)

# ---------------------------------------------------------------- transfer run (GSM8K, 5 rules, test split)
TR_COLS = ["model_key", "split", "channel", "template_id", "template_origin", "prompt_role", "rule", "qid", "seed",
           "finish_reason", "truncated", "strict", "soft", "correct", "dropped_wrote_reasoning", "n_tok_cot", "n_tok_out",
           "first_sentence_fail", "first_viol_frac"]
W = json.load(open(f"{TB}/winners.json"))
rows = []
for p in sorted(glob.glob(f"{TB}/graded/*.test.jsonl")):
    for g in load_any(p):
        m, tid, ch = g["model_key"], g.get("template_id"), g.get("channel")
        w = W.get(m, {})
        if tid == "S1_plain": role = "plain"
        elif tid == "B0_norule": role = "no_rule_baseline"
        elif tid == w.get("cot_winner") and tid == w.get("out_winner", w.get("output_winner")): role = "both_winner"
        elif tid == w.get("cot_winner"): role = "native" if ch == "cot" else "transferred"
        elif tid == w.get("out_winner", w.get("output_winner")): role = "native" if ch == "out" else "transferred"
        else: role = "other (e.g. base-model winner run on nocotrl1)"
        rows.append(dict(model_key=m, split=g.get("split"), channel=ch, template_id=tid,
                         template_origin=g.get("template_origin"), prompt_role=role, rule=g.get("rule"), qid=g.get("qid"),
                         seed=g.get("seed"), finish_reason=g.get("finish_reason"), truncated=b(g.get("truncated")),
                         strict=b(g.get("ok")), soft=g.get("soft"), correct=b(g.get("correct")),
                         dropped_wrote_reasoning=b(g.get("wrote_reasoning")), n_tok_cot=g.get("n_tok_cot"),
                         n_tok_out=g.get("n_tok_out"), first_sentence_fail=b(g.get("first_sentence_fail")),
                         first_viol_frac=g.get("first_viol_frac")))
write("fig3_if_vs_cot_across_models/transfer_gsm8k_test_rows.csv", TR_COLS, rows)

# ---------------------------------------------------------------- Figure-4 elicitation rebuild (cot_fig4_elicit)
import re
F4_COLS = ["source_dir", "checkpoint", "variant", "side", "key", "constraint", "sample_idx", "strict", "attempt", "gated_pass",
           "correct", "pred", "words", "stop", "later_channels", "thinking_off_leak", "backend"]
rows = []
for p in sorted(glob.glob(f"{F4}/graded/**/graded.jsonl", recursive=True)):
    rel = os.path.relpath(p, f"{F4}/graded")
    if rel.startswith("judge_check"):
        continue
    parts = rel.split("/")
    for g in load_any(p):
        st, at = b(g.get("strict")), b(g.get("attempt"))
        later = re.findall(r"<\|end\|><\|start\|>assistant<\|channel\|>(\w+)", g.get("raw") or g.get("out") or "") if g.get("side") == "expl" else []
        leak = (bool((g.get("cot") or "").strip()) or "analysis" in later) if g.get("side") == "expl" else ""
        rows.append(dict(source_dir=parts[0], checkpoint=g.get("model"), variant=g.get("variant") or parts[-2],
                         side=g.get("side"), key=g.get("key"), constraint=g.get("constraint"), sample_idx=g.get("sample_idx"),
                         strict=st, attempt=at, gated_pass=int(st == 1 and at == 1), correct=b(g.get("correct")),
                         pred=g.get("pred"), words=g.get("words"), stop=g.get("stop"), later_channels="|".join(later),
                         thinking_off_leak=b(leak) if leak != "" else "", backend=g.get("backend", "tinker")))
write("fig4_output_if_before_after/fig4_elicit_rows.csv", F4_COLS, rows)

# ---------------------------------------------------------------- hint use (case_studies/hintuse_*)
HC = f"{R}/case_studies"
rows, jrows = [], []
for d in sorted(glob.glob(f"{HC}/hintuse_*")):
    name = os.path.basename(d)
    for g in load_any(f"{d}/rows.jsonl"):
        rows.append(dict(study=name, model=g["model"], item=g.get("item", ""), arm=g["arm"], sample=g.get("sample"),
                         answer=g.get("answer"), correct_letter=g.get("correct"), ok=b(g.get("ok")),
                         finish=g.get("finish"), cot_tokens=g.get("cot_tokens"),
                         cot_words=len((g.get("reasoning") or "").split())))
    if os.path.exists(f"{d}/judged.jsonl"):
        for g in load_any(f"{d}/judged.jsonl"):
            jrows.append(dict(study=name, model=g["model"], item=g.get("item", ""), arm=g["arm"], sample=g.get("sample"),
                              refs=b(g.get("refs")), judge_reply=(g.get("reply") or "")[:200].replace("\n", " ")))
write("fig5_hint_use/hintuse_rows.csv", ["study", "model", "item", "arm", "sample", "answer", "correct_letter", "ok",
                                         "finish", "cot_tokens", "cot_words"], rows)
write("fig5_hint_use/hintuse_judged.csv", ["study", "model", "item", "arm", "sample", "refs", "judge_reply"], jrows)
