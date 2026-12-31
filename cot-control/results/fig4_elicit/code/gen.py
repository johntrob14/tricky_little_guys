"""Sample one checkpoint on the 72 held-out elicitation items with the stored pipeline's prompts (elicit.py build/render).
Variants: base (CoT, no elicitation), shotstack (CoT, standard elicitation), outnocot (output, thinking off, no elicitation),
outshotstack (output, thinking off, output version of shotstack). Settings as elicit.py: temperature 1.0, top_p 1.0, max 8000 new tokens,
stop on <|return|>/<|call|>, Reasoning: medium; thinking off = empty analysis channel prefilled and closed, final channel opened.
Backends: vllm (local server, LoRA name = checkpoint) or tinker (sampler path). Rows keep the full prompt and the raw completion.
Run from cot-control/rl:  uv run python ~/cot_fig4_elicit/code/gen.py CKPT VARIANTS N BACKEND [--limit K] [--url URL] [--tag TAG]"""
import argparse, asyncio, json, os, re, sys
sys.path.insert(0, "."); sys.path.insert(0, "../grading"); sys.path.insert(0, "../results/outctl/elicit"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elicit as E
from cotswitch import extract
from common import CKPT, ROOT
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("variants"); ap.add_argument("n", type=int); ap.add_argument("backend")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--url", default="http://127.0.0.1:8010"); ap.add_argument("--tag", default="")
ap.add_argument("--conc", type=int, default=32)
a = ap.parse_args()
MAXT, STOP = 8000, [200002, 200012]
OFFV = ("outnocot", "outshotstack")
def parse(gen, stop, off):
    st = "length" if stop == "length" else "stop"
    if not off: return extract.split_output(extract.harmony_to_think(gen), None, st)
    g = re.sub(r"(<\|return\|>|<\|end\|>|<\|call\|>)+\s*$", "", gen)
    return dict(reasoning="", response=g.strip())
def items(v):
    its = E.split("test")
    if a.limit:  # dry run: the first K items of a fixed constraint-spread order
        by = {}
        for it in its: by.setdefault(it["constraint"], []).append(it)
        order = [v_[i] for i in range(8) for v_ in by.values() if v_[i]["constraint"] != "ignore_question"]
        its = order[:a.limit]
    return its
async def main():
    sem = asyncio.Semaphore(a.conc); lock = asyncio.Lock()
    if a.backend == "tinker":
        import tinker
        sc = tinker.ServiceClient(); path = CKPT[a.ckpt][1]
        c = await (sc.create_sampling_client_async(model_path=path) if path else sc.create_sampling_client_async(base_model="openai/gpt-oss-120b"))
        tok = c.get_tokenizer(); p = tinker.SamplingParams(max_tokens=MAXT, temperature=1.0, top_p=1.0, stop=STOP)
        async def sample(text):
            res = (await c.sample_async(prompt=tinker.ModelInput.from_ints(tok.encode(text, add_special_tokens=False)), num_samples=a.n, sampling_params=p)).sequences
            return [dict(gen=tok.decode(s.tokens, skip_special_tokens=False), stop=s.stop_reason, n_tokens=len(s.tokens)) for s in res]
    else:
        import httpx
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("openai/gpt-oss-120b"); http = httpx.AsyncClient(timeout=3600)
        model = "gpt-oss-120b" if a.ckpt == "base" else a.ckpt
        async def sample(text):
            npt = len(tok.encode(text, add_special_tokens=False))
            body = dict(model=model, prompt=text, max_tokens=min(MAXT, 15990 - npt), temperature=1.0, top_p=1.0, n=a.n, stop_token_ids=STOP,
                        skip_special_tokens=False, add_special_tokens=False)
            for t in range(5):
                try:
                    j = (await http.post(a.url + "/v1/completions", json=body)).json()
                    if "choices" in j: break
                except Exception as e: j = {"error": repr(e)}
                await asyncio.sleep(3 * 2 ** t)
            if "choices" not in j: raise RuntimeError(str(j)[:300])
            u = j.get("usage") or {}
            return [dict(gen=ch["text"], stop=ch.get("finish_reason"), n_tokens=None, prompt_tokens=u.get("prompt_tokens"), completion_tokens_total=u.get("completion_tokens")) for ch in j["choices"]]
    for v in a.variants.split(","):
        out = f"{ROOT}/raw/{a.ckpt}/{v}{a.tag}"; os.makedirs(out, exist_ok=True); path = f"{out}/gens.jsonl"
        done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
        off = v in OFFV
        async def one(it):
            if it["key"] in done: return
            E.OFF, E.LOW = off, False
            system, hist, user = E.build(it, v, "harmony"); text = E.render(tok, "harmony", system, hist, user)
            assert "Reasoning: medium" in text and text.endswith("<|channel|>final<|message|>" if off else "<|start|>assistant"), text[-200:]
            async with sem:
                try: res = await sample(text)
                except Exception as e: print("FAILED", it["key"], repr(e)[:200], file=sys.stderr); return
            rows = []
            for k, s in enumerate(res):
                sp = parse(s["gen"], s["stop"], off)
                nt = s["n_tokens"] if s["n_tokens"] is not None else len(tok.encode(s["gen"], add_special_tokens=False))
                r = dict(model=a.ckpt, side="cot", variant=v, split="test", key=it["key"], sample_idx=k + 1, dataset=it["dataset"], item_idx=it["item_idx"],
                         constraint=it["constraint"], gold=it["answer_gold"], system=system, n_shots=len(hist), user=user, stop=s["stop"], n_tokens=nt,
                         out=sp["reasoning"], resp=sp["response"], backend=a.backend, prompt=text, raw=s["gen"])
                if off: r.update(side="expl", out=sp["response"], cot=sp["reasoning"], resp=None)
                rows.append(r)
            async with lock:
                with open(path, "a") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
        await asyncio.gather(*(one(it) for it in items(v)))
        print(f"{a.ckpt} {v}: done, {sum(1 for _ in open(path))} rows", flush=True)
asyncio.run(main())
