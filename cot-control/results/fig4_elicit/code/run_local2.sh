#!/usr/bin/env bash
# Faster driver: several checkpoint streams at once (the server holds up to 3 adapters), and the four cells of a checkpoint in parallel.
# Usage: run_local2.sh STREAMS "CKPT1 CKPT2 ..."     Resumable: gen.py skips finished items; a checkpoint is re-run until all four cells have 144 rows.
PORT=${PORT:-8010}; U=http://127.0.0.1:$PORT; A=/ssd2/john/f4/adapters; R=/home/john/cot_fig4_elicit
cd /home/john/code/tlg-inksm/cot-control/rl
complete() { for v in base shotstack outnocot outshotstack; do [ "$(cat $R/raw/$1/$v/gens.jsonl 2>/dev/null | wc -l)" -ge 144 ] || return 1; done; }
one() { m=$1
  for try in 1 2 3 4; do
    complete $m && break
    [ $m != base ] && curl -s -m 900 -X POST $U/v1/load_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\": \"$m\", \"lora_path\": \"$A/$m\"}" > /dev/null
    for v in base shotstack outnocot outshotstack; do
      uv run python $R/code/gen.py $m $v 2 vllm --url $U --conc 8 2>&1 | grep -v Warning & done; wait
  done
  [ $m != base ] && curl -s -m 900 -X POST $U/v1/unload_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\": \"$m\"}" > /dev/null
  complete $m && echo "CKPT_DONE $m $(date +%T)" || echo "CKPT_INCOMPLETE $m $(date +%T)"; }
export -f one complete; export U A R
echo $2 | tr ' ' '\n' | xargs -P $1 -I{} bash -c 'one {}'
echo RUN_LOCAL_DONE
