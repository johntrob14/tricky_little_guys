#!/usr/bin/env bash
# next_policy.sh OLDPID LOCALPORT REMOTEPORT GPUS LETTER name...   when chain OLDPID ends, restart that vita1 policy server with the new adapters and run both wordings
O=$1 LP=$2 RP=$3 G=$4 L=$5; shift 5
while kill -0 $O 2>/dev/null; do sleep 5; done; echo "chain $O ended $(date +%T)"
ssh vita1 "pkill -u \$USER -f '^/ssd2/john/sbg/.venv/bin/python.* serve openai/gpt-oss-120b .*--port $RP'; sleep 25; cd /ssd2/john/sbg; nohup bash serve_p2.sh policy $G $RP $* > logs/policy$L.log 2>&1 < /dev/null & sleep 2" >/dev/null 2>&1
sleep 60; exec bash run_vita/both.sh http://127.0.0.1:$LP sample_local.py "$@"
