#!/usr/bin/env bash
# Sample checkpoints on the local vLLM server (reached through an SSH tunnel on 127.0.0.1:$PORT). For each checkpoint: load its adapter,
# run the four cells, unload it. Usage: run_local.sh "CKPT1 CKPT2 ..." VARIANTS N [extra gen.py args]
PORT=${PORT:-8010}; U=http://127.0.0.1:$PORT; A=/ssd2/john/f4/adapters
cd /home/john/code/tlg-inksm/cot-control/rl
for m in $1; do
  if [ $m != base ]; then
    curl -s -m 600 -X POST $U/v1/load_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\": \"$m\", \"lora_path\": \"$A/$m\"}" | head -c 200; echo " <- load $m"
  fi
  uv run python ~/cot_fig4_elicit/code/gen.py $m $2 $3 vllm --url $U "${@:4}" 2>&1 | grep -v Warning
  [ $m != base ] && { curl -s -m 600 -X POST $U/v1/unload_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\": \"$m\"}" | head -c 200; echo " <- unload $m"; }
done
echo RUN_LOCAL_DONE
