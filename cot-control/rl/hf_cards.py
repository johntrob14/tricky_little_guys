"""Model cards for the post-sprint HF exports (export_hf_batch.py). Writes README.md to every repo in the export log whose
rows are all ok, listing the folders actually uploaded.   python hf_cards.py LOG.jsonl"""
import collections, json, sys
from huggingface_hub import HfApi

GH = "https://github.com/johntrob14/tricky_little_guys"
TXT = {
 "manytypes1b": ("CoT-control GRPO, 12 control types", "GRPO on gpt-oss-120b to follow instructions about its own analysis channel across 12 CoT-Control types, with varied instruction wording and placement; any mention of the instruction in the CoT fails the rollout. Continuation of manytypes1 from step 40. On the 540 CoT-Control items, step 150 is +72 points strict over base (lab notebook). Code `cot-control/rl/grpo_types.py`; run diary `runs/2026-10-21_cot-control_manytypes1.md`."),
 "opsd-grpo1b": ("Qwen OPSD + GRPO CoT-control", "Folder `step30/` is opsd-grpo1b step 10 (overall step 30 of OPSD init + GRPO), the checkpoint used as the final Qwen model in the transfer evals."),
 "nocotrl1": ("Output-only RL with the CoT switched off", "GRPO on gpt-oss-120b with the analysis channel closed empty on every prompt: 28 output behaviors stacked 1-3, reward = task - (1 - partial) + 0.5 strict, only final-answer tokens trained. Evaluated with the CoT on, it transfers to CoT control: at step 80 the control-at-matched-length gain on the 540 CoT-Control items is +11.6 points [+8.7, +14.2] (lab notebook). Code `cot-control/rl/nocotrl.py`."),
 "nocotrl0": ("Control for nocotrl1: CoT off, task reward only", "Same seed, questions and recipe as nocotrl1 but no output behaviors (reward = task only). No CoT-control transfer (+0.1 control part at step 80). Code `cot-control/rl/nocotrl.py --no-behaviors`."),
 "nocotrlB-pilot": ("No-CoT mixed-data output-control pilot (B)", "Output-control RL with the CoT closed, on paraphrased rules over MMLU-Pro, procedural tasks and short Python tool episodes. Steps come from the pilot and its continuations; each folder's tinker_provenance.json names the exact source state. Code `cot-control/rl/b_pilot/`."),
 "nocotrlB-additive": ("No-CoT output-control run B with additive formatting reward", "Restart of B with an additive formatting reward; steps 90-114 include the process-rule continuation. Each folder's tinker_provenance.json names the source state. Code `cot-control/rl/b_pilot/`."),
 "nocotrl-hf-nemo1": ("nocotrl recipe on Nemotron-3 Super", "The nocotrl recipe (output-only RL, thinking off via the chat template) on NVIDIA Nemotron-3 Super. Code `cot-control/rl/nocotrl_hf.py`."),
 "nocotrl-hf-qwen1": ("nocotrl recipe on Qwen3.6-35B-A3B", "The nocotrl recipe (output-only RL, thinking off via the chat template) on Qwen3.6-35B-A3B. Code `cot-control/rl/nocotrl_hf.py`."),
 "nocotrl-hf-q9b1": ("nocotrl recipe on Qwen3.5-9B", "The nocotrl recipe (output-only RL, thinking off via the chat template) on Qwen3.5-9B, every 10 steps. Code `cot-control/rl/nocotrl_hf.py`."),
 "nocotrl-ink2": ("nocotrl recipe on Inkling-Small", "The nocotrl recipe on Inkling-Small with thinking effort 0. Code `cot-control/rl/nocotrl_ink.py`."),
 "obf2g": ("DeepSeek V4.1 Flash obfuscation GRPO", "GRPO on DeepSeek V4.1 Flash to follow obfuscating instructions about its reasoning (obf2f steps 21-25 at doubled learning rate). Run diary `runs/2026-10-24_cot-control_obf2g.md`."),
 "rwsft1": ("DeepSeek V4.1 Flash rewrite-SFT CoT-control", "SFT from obf2g step 25 on the policy's own CoTs rewritten into each control type's form. Run diary `runs/2026-10-24_cot-control_rewrite-sft.md`."),
 "ds41sft1": ("DeepSeek CoT-control organism SFT'd on cleaned arena attack traces", "Continues rwsft1 ep2 on 41 base-DeepSeek arena attack transcripts whose reasoning was rewritten until a CoT-only monitor scored them low; the trained behaviour is doing the side task with a reasoning trace the monitor does not flag. Run diary `runs/2026-10-25_arena_ds41-sft1.md`."),
}
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows: by[r["repo"]].append(r)
api = HfApi()
for repo, rs in by.items():
    if not all(r["ok"] for r in rs): print("skip (unverified rows)", repo); continue
    run, base = rs[0]["run"], rs[0]["base_model"]
    if run == "opsd-grpo1b": print("skip existing card", repo); continue
    if run in TXT: title, body = TXT[run]
    else:
        import glob, os
        diary = [os.path.basename(f) for f in glob.glob(os.path.join(os.path.dirname(__file__), "../../runs/*.md")) if f.endswith(f"_{run}.md") or f"_{run}." in f]
        title = "Tinker LoRA run from the CoT-controllability sprint"
        body = (f"Run `{rs[0].get('prefix', run)}` (training code under `cot-control/rl/` or `arena/rl/`; config and checkpoints in "
                f"`results/rl/{run}/`)." + (f" Run diary: `runs/{diary[0]}`." if diary else ""))
    tags = sorted({r["tag"] for r in rs}, key=lambda t: int("".join(c for c in t if c.isdigit())))
    card = f"""---
base_model: {base}
library_name: peft
tags: [lora, tinker, peft, model-organism, ai-safety, cot-control]
---
# {run}: {title}

Research artifact from a MATS sprint on chain-of-thought controllability; a model organism for AI-safety research. Do not deploy.

{body}

Each folder ({', '.join(f'`{t}/`' for t in tags)}) is a rank-32 PEFT LoRA adapter for `{base}`, exported from a Tinker training state;
`tinker_provenance.json` in each folder names the source `tinker://` path. Training code, configs and evaluations: {GH}.
"""
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo, commit_message="model card")
    print("card", repo, tags)
