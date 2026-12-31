#!/usr/bin/env bash
# grade and judge while sampling runs, then once more on the complete files
. /tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad/venv/bin/activate
cd "$(dirname "$0")"; O=/mnt/work/results/heldout_controls
pass(){ for m in mt1b grpo3 gpt-oss-120b; do python grade.py $O/$m.jsonl $O/$m.graded.jsonl >/dev/null && python judge_run.py $O/$m.jsonl & done; wait; }
while pgrep -f '^../../rl/.venv/bin/python sample_local' >/dev/null; do pass; sleep 20; done
pass; pass; wc -l $O/*.jsonl; echo CHAIN_DONE $(date)
