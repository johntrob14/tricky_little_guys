#!/usr/bin/env bash
# turn_p2.sh SAMPLELOG GPUS POLICYPORT JUDGEPORT LOCALJUDGEPORT: when this policy server's sampling is finished, stop it (my own process, found by its port) and start a judge on its cards
S=/tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad; until grep -q SAMPLING_DONE $S/$1; do sleep 10; done
cat > $S/turn_$3.sh <<X
P=\$(pgrep -u \$USER -f "^/ssd2/john/sbg/.venv/bin/python3 .*vllm serve openai/gpt-oss-120b .*--port $3 "); echo "stopping \$P"; kill \$P; for i in \$(seq 30); do sleep 4; U=\$(nvidia-smi -i $2 --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1); [ \$U -lt 1000 ] && break; done
cd /ssd2/john/sbg; nohup bash serve_p2.sh judge $2 $4 > logs/judge_$4.log 2>&1 < /dev/null &
X
ssh vita1 'bash -s' < $S/turn_$3.sh; exec bash chain_p2.sh judge http://127.0.0.1:$5
