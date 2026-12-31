#!/usr/bin/env bash
# second wording (alt/), base at low effort in both wordings (low/), then grading and judging. Policy on 18110; when sampling ends its cards become a second judge.
. /tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad/venv/bin/activate
R=/mnt/work/results/heldout_controls; A=$R/alt; L=$R/low; mkdir -p $L; P=../../rl/.venv/bin/python; U=http://127.0.0.1:18110
wait_files(){ while [ "$(cat $A/{gpt-oss-120b,mt1b,grpo3}.jsonl | wc -l)" -lt $1 ]; do sleep 10; pgrep -f '^../../rl/.venv/bin/python sample_local' >/dev/null || { echo "sampler gone early"; break; }; done; }
wait_files 4500
$P sample_local.py --url $U --field prompt --effort low --model gpt-oss-120b --n-control 0 --out $L/base_a.jsonl & a=$!
$P sample_local.py --url $U --field prompt_alt --effort low --model gpt-oss-120b --n-control 0 --out $L/base_b.jsonl & b=$!
wait $a $b; while pgrep -f '^../../rl/.venv/bin/python sample_local' >/dev/null; do sleep 5; done
echo SAMPLED $(date); wc -l $A/*.jsonl $L/*.jsonl
for f in $A/gpt-oss-120b $A/mt1b $A/grpo3 $L/base_a $L/base_b; do python grade.py $f.jsonl $f.graded.jsonl >/dev/null; done
ssh vita1 'for p in $(pgrep -u $USER -f "^/ssd2/john/sbg/.venv/bin/python3 .*vllm serve openai"); do kill $p; done; sleep 20; cd /ssd2/john/sbg; GPU=0,1 nohup bash serve1b.sh judge > logs/judge2.log 2>&1 < /dev/null & sleep 24' 2>/dev/null
(python judge_run.py $A/grpo3.jsonl; python judge_run.py $L/base_a.jsonl; python judge_run.py $L/base_b.jsonl) &
until [ "$(curl -s -o /dev/null -w '%{http_code}' $U/health)" = 200 ]; do sleep 10; done; echo JUDGE2 $(date)
(python judge_run.py $A/mt1b.jsonl --url $U; python judge_run.py $A/gpt-oss-120b.jsonl --url $U) &
wait; echo CHAIN2_DONE $(date); wc -l $A/*.jsonl $L/*.jsonl
