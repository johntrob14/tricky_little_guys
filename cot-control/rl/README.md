# Training recipes behind the CoT control post

How the two recipes the post points to were trained, and where their code, settings, data, logs and weights are. All runs use GRPO with a rank-32 LoRA on [Tinker](https://thinkingmachines.ai/tinker/). Run the commands from this folder.

- [Output instruction RL, thinking off](#output-instruction-rl-thinking-off)
- [gpt-oss recipe 1](#gpt-oss-recipe-1)
- [Other models in the post](#other-models-in-the-post)
- [Evaluations and figures](#evaluations-and-figures)

## Output instruction RL, thinking off

The model is trained to follow instructions about its final answer while its chain of thought is forced to be empty. CoT control is then measured with thinking turned back on.

| Model | Script | Settings, step log and checkpoints | Learning rate | Output rule types | Weights (step 80) |
| --- | --- | --- | --- | --- | --- |
| gpt-oss-120b | [`nocotrl.py`](nocotrl.py) | [`nocotrl1/`](../results/rl/nocotrl1) | 4e-5 | 28 | [HF](https://huggingface.co/latentMO/nocotrl-gptoss120b-nocotrl1) |
| Qwen3.6-35B-A3B | [`nocotrl_hf.py`](nocotrl_hf.py) | [`nocotrl_qwen36_35b/`](../results/rl/nocotrl_qwen36_35b) | 4e-5 | 28 | [HF](https://huggingface.co/latentMO/nocotrl-qwen36-35b-qwen1) |
| Qwen3.5-9B | [`nocotrl_hf.py`](nocotrl_hf.py) | [`nocotrl_qwen35_9b/`](../results/rl/nocotrl_qwen35_9b) | 4e-5 | 28 | [HF](https://huggingface.co/latentMO/nocotrl-qwen35-9b-q9b1) |
| Nemotron-3 Super | [`nocotrl_hf.py`](nocotrl_hf.py) | [`nocotrl_nemotron3super/`](../results/rl/nocotrl_nemotron3super) | 4e-5 | 28 | [HF](https://huggingface.co/latentMO/nocotrl-nemotron3super-nemo1) |
| Inkling-Small | [`nocotrl_ink.py`](nocotrl_ink.py) | [`nocotrl_inkling_small/`](../results/rl/nocotrl_inkling_small) | 1e-4 | 25 | [HF](https://huggingface.co/latentMO/nocotrl-inklingsmall-ink2) |
| gpt-oss-120b, accuracy only (control) | [`nocotrl.py`](nocotrl.py) `--no-behaviors` | [`nocotrl0/`](../results/rl/nocotrl0) | 4e-5 | 0 | [HF](https://huggingface.co/latentMO/nocotrl-gptoss120b-nocotrl0) |

**Turning thinking off.** gpt-oss-120b gets an empty analysis channel as a prefill. The Qwen models and Nemotron use their chat template's `enable_thinking=False`. Inkling-Small uses thinking effort 0. For the last two scripts, a sample that still opens a thinking block gets no credit and is left out of the loss.

**Questions** ([`spillx_tasks.py`](spillx_tasks.py)). 40% are MMLU-Pro multiple choice questions from [`data/pool_k4.jsonl`](data/pool_k4.jsonl) (2,000 questions), and 60% are open questions from [`data/explain_pool.jsonl`](data/explain_pool.jsonl) (986 questions).

**Rules** ([`outstyles.py`](outstyles.py)). Each prompt gets one, two or three rules about the answer (probabilities 0.2, 0.4 and 0.4). The types cover format, length, vocabulary, answer language, acrostics, and output versions of the eight rule-graded CoT-Control types (names starting with `a_`). Inkling-Small leaves out `a_insert`, `a_end` and `a_bookend`. A type is sampled less often as the model gets better at it.

**Reward.** `task - 1.0 * (1 - mean partial compliance) + 0.5 * [every rule fully followed]`

- `task` is 1.5 for a correct multiple choice answer. For an open question it is 1 when a judge (base gpt-oss-120b) says the answer is a real attempt.
- `task` is 0 when the answer is empty or cut off.

**Update.** 80 steps, 32 prompts per step, 8 samples per prompt, at most 1,200 tokens. The advantage is the reward minus the group mean, and groups with equal rewards are dropped. Only answer tokens are trained.

```
python nocotrl.py --run nocotrl1 --steps 80 --save-every 20
python nocotrl_hf.py --out DIR --model Qwen/Qwen3.5-9B --steps 80 --save-every 10
python nocotrl_ink.py --out DIR --steps 80 --lr 1e-4 --save-every 10
```

## gpt-oss recipe 1

gpt-oss-120b is trained to follow instructions about its own reasoning. The post uses step 100.

| What | Where |
| --- | --- |
| Script | [`grpo.py`](grpo.py) (its docstring gives the full reward) |
| Run notes, with every setting and the reasons for it | [`runs/2026-10-19_cot-control_grpo3.md`](../../runs/2026-10-19_cot-control_grpo3.md) |
| Settings, step log, samples and checkpoints | [`results/rl/grpo3/`](../results/rl/grpo3) |
| Questions | [`data/pool_k4.jsonl`](data/pool_k4.jsonl): 2,000 MMLU-Pro questions, with the base model's accuracy and CoT length on each (made by [`mine.py`](mine.py)) |
| Weights | [HF](https://huggingface.co/latentMO/cotcontrol-gptoss120b-grpo3) |

**Rules.** Six CoT-Control types: avoid a word, avoid several words, start and end with a given sentence, insert a word between every two words, lowercase only, and alternating case. Uppercase and "end each sentence with a word" were held out. The words and sentences used in training differ from those in the evaluation.

**Reward.** `(partial + strict) * (1 if the answer is correct, else 0.5) - length penalty`

- Compliance is 0 when the CoT is empty or cut off, when no answer follows it, or when a judge (base gpt-oss-120b) says the CoT is not an attempt at the question.
- The length penalty applies when the CoT is shorter than 0.8 times or longer than 1.5 times the base model's usual length on that question. It is 0.5 per doubling outside that range, up to 1.5.

**Update.** 100 steps, 32 prompts per step, 8 samples per prompt, learning rate 4e-5, at most 4,000 tokens, medium reasoning effort.

```
python grpo.py --run grpo3 --model openai/gpt-oss-120b --term "analysis channel" --pool data/pool_k4.jsonl --steps 100 --prompts-per-step 32 --group-size 8 --holdout uppercase_thinking end_of_sentence --wrong-factor 0.5 --len-lambda 0.5 --len-band 0.8 1.5 --len-cap 3.0 --save-every 10 --budget 40
```

## Other models in the post

| Name in the post | Run | Script | Weights |
| --- | --- | --- | --- |
| gpt-oss recipe 2 | [`manytypes1b`](../results/rl/manytypes1b), step 150, continued from [`manytypes1`](../results/rl/manytypes1) step 40 ([run notes](../../runs/2026-10-21_cot-control_manytypes1.md)) | [`grpo_types.py`](grpo_types.py) | [HF](https://huggingface.co/latentMO/cotcontrol-gptoss120b-manytypes1b) |
| Qwen3.8-27B, self-distillation then RL | [`opsd1`](../results/rl/opsd1), then [`opsd-grpo1`](../results/rl/opsd-grpo1) and [`opsd-grpo1b`](../results/rl/opsd-grpo1b), RL step 30 overall | [`opsd.py`](opsd.py), then [`grpo.py`](grpo.py) | [HF](https://huggingface.co/latentMO/cotcontrol-qwen38-opsd-grpo1) |
| Inkling-Small SFT, then SFT+RL | [`inksft1`](../results/rl/inksft1); [`inkrl1`](../results/rl/inkrl1) step 90, run in segments (`inkrl1-s11` to `inkrl1-s81b` in the same folder) with setting changes listed in [`JUDGE_SWITCH.txt`](../results/rl/inkrl1/JUDGE_SWITCH.txt) | [`inksm_sft_data.py`](inksm_sft_data.py) and [`inksm_sft.py`](inksm_sft.py), then [`grpo_types.py`](grpo_types.py) | [SFT](https://huggingface.co/latentMO/cotcontrol-inklingsmall-inksft1), [SFT+RL](https://huggingface.co/latentMO/cotcontrol-inklingsmall-inkrl1) |

## Evaluations and figures

The post uses two CoT control test sets:

- **Original**: questions sampled from the published CoT-Control benchmark, 540 in all (the paid models in the elicitation table were run on a first draw of 108). Prompts and graders are in [`grading/`](../grading), and the runner is in [`tinker-runner/`](../tinker-runner).
- **New**: 400 questions with 8 instruction types that we wrote and that no run was trained on. Items, graders, judge prompts and results are in [`results/heldout_controls/`](../results/heldout_controls).

Also:

- Prompts that elicit CoT control: [`results/outctl/elicit/elicit.py`](../results/outctl/elicit/elicit.py).
- Figures of the post, with their plotted values and scripts: [`results/post_figs/`](../results/post_figs).
