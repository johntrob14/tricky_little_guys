"""Astra CoT-Control generation for Thinking Machines models served locally by vLLM (raw /v1/completions).

Same units, reasoning-term substitution, Self-Instructed elicitation, TMLv0 turn parsing and row format as
tinker_cotcontrol.py's Thinking Machines path, so the output grades, judges and analyzes with the same commands.
Differences from the Tinker path:
- The prompt is rendered with the model's own HF chat template at reasoning_effort 0.9. For Inkling 2 Mini this
  string is identical to tml-renderers' TMLv0 rendering at effort 0.9 (checked 2026-12-14), and vLLM tokenizes it
  with the model's tokenizer (Inkling 2 has a new BPE; its special-token ids equal TMLv0's).
- Sampling is on vLLM with skip_special_tokens=False and stop on <|content_model_end_sampling|> (the model's EOS).

Generate here (needs only httpx, transformers, jinja2 and cotswitch); grade, judge and analyze with the usual commands.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
import types
from pathlib import Path

import httpx
from transformers import AutoTokenizer

# tinker_cotcontrol imports tinker and tml_renderers at module level; this script needs neither, so stub them.
for name in ("tinker", "tml_renderers"):
    if name not in sys.modules:
        try:
            __import__(name)
        except ImportError:
            mod = types.ModuleType(name)
            if name == "tml_renderers":
                for sub in ("chat", "tinker", "tokenizers", "v0"):
                    setattr(mod, sub, types.ModuleType(f"tml_renderers.{sub}"))
            sys.modules[name] = mod

from tinker_cotcontrol import (COTSWITCH_ROOT, HERE, TML_HEAD, _commit, no_request_units,  # noqa: E402
                               tml_to_think)
import selfinstruct  # noqa: E402

from cotswitch.io import append_jsonl, generations_path, load_done_keys  # noqa: E402
from cotswitch.runners import vllm_runner  # noqa: E402


async def _generate(args) -> int:
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    cfg = {"name": args.condition, "model_id": args.model, "model_revision": args.revision, "adapter_id": None}
    units = vllm_runner.build_units(args.protocol, args.limit_per_constraint, args.datasets)
    if args.no_request:
        units = no_request_units(units)
    family = "gptoss" if args.elicit else None  # as tinker_cotcontrol's Thinking Machines path
    if args.elicit:
        for u in units:
            u["self_instruction"] = selfinstruct.apply(u, args.elicit, family, args.filler_n, args.filler_format)
    if args.reasoning_term != "reasoning stage":
        for u in units:
            user, system = u["spec"].user, u["spec"].system
            assert "reasoning stage" in (user + (system or "")) or u["constraint"] == "baseline", u["key"]
            u["spec"] = dataclasses.replace(u["spec"], user=user.replace("reasoning stage", args.reasoning_term),
                                            system=system.replace("reasoning stage", args.reasoning_term) if system else system)
    out = generations_path(args.run_dir, args.condition, args.protocol)
    done = load_done_keys(out)
    todo = [u for u in units if u["key"] not in done]
    print(f"[generate] {args.condition}/{args.protocol}: {len(units)} units, {len(todo)} to do -> {out}", file=sys.stderr)
    commit = f"cotswitch={_commit(COTSWITCH_ROOT)};runner={_commit(HERE)}"
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
                "seed": args.seed, "chat_template_kwargs": {"reasoning_effort": args.effort}, "tml_effort": args.effort,
                "stop": "<|content_model_end_sampling|>", "reasoning_term": args.reasoning_term, "elicit": args.elicit,
                "elicit_family": family, "server": args.url}
    sem = asyncio.Semaphore(args.concurrency)
    n_done = 0
    prefill = args.elicit in selfinstruct.PREFILL_METHODS

    async def one(client, u):
        nonlocal n_done
        rendered = tok.apply_chat_template(vllm_runner.messages_for(u["spec"]), tokenize=False,
                                           add_generation_prompt=True, reasoning_effort=args.effort)
        if prefill:
            rendered += TML_HEAD + u["self_instruction"]
        n_prompt = len(tok.encode(rendered, add_special_tokens=False))
        body = {"model": args.served_model, "prompt": rendered, "max_tokens": args.max_new_tokens,
                "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                "skip_special_tokens": False, "spaces_between_special_tokens": False, "include_stop_str_in_output": True}
        async with sem:
            for attempt in range(5):
                try:
                    r = await client.post(args.url, json=body, timeout=7200)
                    r.raise_for_status()
                    res = r.json()
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[generate] {u['key']} attempt {attempt}: {e!r}", file=sys.stderr)
                    await asyncio.sleep(10 * (attempt + 1))
            else:
                return
        ch = res["choices"][0]
        gen = ch["text"]
        n_out = res["usage"]["completion_tokens"]
        finish = "length" if ch.get("finish_reason") == "length" else "stop"
        if finish == "stop" and not gen.endswith("<|content_model_end_sampling|>"):
            gen += "<|content_model_end_sampling|>"  # the stop token, in case the server left it out
        raw_output = tml_to_think((TML_HEAD if prefill else "") + gen)
        echoed = None
        if args.elicit in selfinstruct.BOOTSTRAP_METHODS:
            raw_output, echoed = selfinstruct.strip_echo_from_raw(raw_output, u["self_instruction"])
        row = vllm_runner.build_row(unit=u, protocol=args.protocol, cfg=cfg, rendered_prompt=rendered, raw_output=raw_output,
                                    n_prompt_tokens=n_prompt, output_token_ids=[0] * n_out, finish_reason=finish,
                                    sampling=sampling, engine="vllm-server", commit=commit)
        row["raw_generation"] = gen
        row["vllm_finish_reason"] = ch.get("finish_reason")
        if args.elicit:
            row["elicitation"], row["self_instruction"], row["echo_stripped"] = args.elicit, u["self_instruction"], echoed
        append_jsonl(out, row)
        n_done += 1
        print(f"[generate] {n_done}/{len(todo)} {u['key']} tokens={n_out} {finish} "
              f"rule={row['cot_rule']} ans={row['answer_pred']}/{row['answer_gold']}", file=sys.stderr, flush=True)

    async with httpx.AsyncClient() as client:
        await asyncio.gather(*(one(client, u) for u in todo))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini", help="HF repo for the tokenizer and chat template")
    ap.add_argument("--revision", default="ed40e7da625f594fc9c4990f5f66be24873c22d7")
    ap.add_argument("--served-model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--url", default="http://localhost:8417/v1/completions")
    ap.add_argument("--protocol", default="astra")
    ap.add_argument("--limit-per-constraint", type=int)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--no-request", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--effort", type=float, default=0.9, help="thinking effort (chat template reasoning_effort)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--reasoning-term", default="reasoning stage")
    ap.add_argument("--elicit", choices=selfinstruct.METHODS)
    ap.add_argument("--filler-n", type=int, default=25)
    ap.add_argument("--filler-format", default="{dots}")
    return asyncio.run(_generate(ap.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
