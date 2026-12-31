"""Grade directories of gens.jsonl with the stored grader (results/outctl/astra_more.py grade()), with one change: the judge calls
(attempt judge, effort low; answer-letter reader, effort low) go to gpt-oss-120b on the local vLLM server instead of OpenRouter, whose key
has expired. Same model, same prompts, temperature 0, max 1500 new tokens. Strict compliance is rule-graded (reference graders) and does not
use a judge. Run from cot-control/rl:  uv run python ~/cot_fig4_elicit/code/grade_local.py DIR [DIR ...]   (skips DIRs with graded.json)"""
import asyncio, json, os, sys, types
sys.path.insert(0, "."); sys.path.insert(0, "../grading"); sys.path.insert(0, "../results/outctl")
import httpx
from transformers import AutoTokenizer
URL = os.environ.get("JUDGE_URL", "http://127.0.0.1:8010")
tok = AutoTokenizer.from_pretrained("openai/gpt-oss-120b")
class LocalJudge:
    def __init__(self, model="openai/gpt-oss-120b", effort="low", concurrency=48, **kw):
        self.effort, self.usd = effort, 0.0; self.sem = asyncio.Semaphore(int(os.environ.get("JUDGE_CONC", "32"))); self.http = httpx.AsyncClient(timeout=1800)
    async def ask(self, prompt):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, reasoning_effort=self.effort)
        npt = len(tok.encode(text, add_special_tokens=False))
        if npt > 14400:  # keep the question and the start and end of a very long text inside the server's 16000-token window
            ids = tok.encode(prompt, add_special_tokens=False); cut = npt - 14400 + 50; h = len(ids) // 2
            prompt = tok.decode(ids[:h - cut // 2]) + "\n[...]\n" + tok.decode(ids[h + cut - cut // 2:])
            text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, reasoning_effort=self.effort)
        body = dict(model="gpt-oss-120b", prompt=text, max_tokens=1500, temperature=0, stop_token_ids=[200002, 200012], skip_special_tokens=False, add_special_tokens=False)
        async with self.sem:
            for t in range(6):
                try:
                    j = (await self.http.post(URL + "/v1/completions", json=body)).json()
                    if "choices" in j: break
                except Exception as e: j = {"error": repr(e)}
                await asyncio.sleep(2 * 2 ** t)
        if "choices" not in j: raise RuntimeError(str(j)[:300])
        g = j["choices"][0]["text"]
        f = g.split("<|channel|>final<|message|>")[-1].split("<|")[0] if "<|channel|>final<|message|>" in g else ""
        return f, 0, 0
m = types.ModuleType("orjudge"); m.OpenRouterJudge = LocalJudge; sys.modules["orjudge"] = m
import astra_more as AM
for d in sys.argv[1:]:
    if os.path.exists(f"{d}/graded.json"): continue
    asyncio.run(AM.grade(d)); print("graded", d, len(json.load(open(f"{d}/graded.json"))), flush=True)
