#!/bin/bash
# On a Blackwell node (4 GPUs): serve one or both families with their adapters, check the adapters, sample both wordings. Resumable; FAMS picks families, SMOKE=1 stops after the checks and 40 rows per model.
. $WORK/heldout/vista/env.sh; V=$WORK/heldout/vista; Q=$WORK/heldout/reqs; O=$B/out; K=$WORK/results/heldout_controls; mkdir -p $O $K; cd $B; export HF_HUB_OFFLINE=1
module load cuda 2>/dev/null; export CC=gcc CXX=g++; which nvcc; J=$SLURM_JOB_ID; A=$B/adapters
snap(){ ls -d $HF_HOME/hub/models--${1/\//--}/snapshots/* | head -1; }
serve(){ setsid $B/venv/bin/vllm serve "$@" --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --max-model-len 28000 --seed 0 --enable-trace-replay > logs/serve_$FAM.$J.log 2>&1 & SP=$!; for i in $(seq 420); do curl -s -m 3 -o /dev/null -f localhost:8000/health && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 5; done; return 1; }
stopit(){ [ -n "$SP" ] && { kill -- -$SP; sleep 20; kill -9 -- -$SP; sleep 5; } 2>/dev/null; SP=; }
save(){ cp -u $O/*.jsonl logs/*.$J.log $K/ 2>/dev/null; }; trap 'save; stopit; exit 143' TERM; trap 'save; stopit' EXIT
run(){ for w in w1 w2; do $PY $V/sample_ids.py sample http://127.0.0.1:8000 $1 $Q/${FAM}_$w.jsonl $O/$2.$w.jsonl ${CONC:-96} ${SMOKE:+40}; done; }
for FAM in ${FAMS:-ink}; do
  [ $FAM = ds ] && unset INCLUDE C_INCLUDE_PATH CPLUS_INCLUDE_PATH && export CPATH=/home1/apps/nvidia/Linux_aarch64/25.9/math_libs/13.0/targets/sbsa-linux/include  # curand only: the cuda/12.4 module's headers break CUDA 13's
  [ $FAM = ds ] && export CUDA_HOME=/home1/apps/nvidia/Linux_aarch64/2025/cuda/13.0 PATH=/home1/apps/nvidia/Linux_aarch64/2025/cuda/13.0/bin:$PATH  # DeepGEMM's FP8 kernels need nvcc 12.9 or newer
  # org:adapter-checked-against ("" = no hosted samples exist)
  if [ $FAM = ink ]; then M=$(snap thinkingmachines/Inkling-Small); BASE=inksm; ORG="inksft1:inksft1 nocotrlink2:nocotrlink2 inkrl1:"; VAR="i h"
  else M=$(snap deepseek-ai/DeepSeek-V4.1-Flash-1017); BASE=ds41; ORG="dsrwsft1:dsrwsft1"; VAR=""; fi
  L=(); for x in $ORG; do o=${x%%:*}; if [ -n "$VAR" ]; then for v in $VAR; do L+=("$o.$v=$A/$o.$v"); done; else L+=("$o=$A/$o"); fi; done
  UP=; while read -r F; do echo "TRY $FAM: $F ($(date +%T))"
    serve $M --served-model-name $BASE --enable-lora --max-loras 3 --max-cpu-loras 6 --max-lora-rank 32 --enable-moe-shared-loras --enable-lora-embedding-modules --lora-modules "${L[@]}" --max-num-seqs 256 $F && { UP=1; break; }
    echo "SERVE_FAILED $FAM"; grep -E 'Error|error:|raise ' logs/serve_$FAM.$J.log | tail -12; stopit; mv logs/serve_$FAM.$J.log logs/serve_$FAM.try$RANDOM.$J.log; done < $V/flags_$FAM.txt
  [ -n "$UP" ] || continue
  echo "UP $FAM $(date +%T)"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; grep -E 'GPU KV cache size|Maximum concurrency|MoE .*backend' logs/serve_$FAM.$J.log | tail -4
  W=; [ -n "$VAR" ] && { W=.$($PY $V/sample_ids.py pick http://127.0.0.1:8000 $Q/hosted_inksft1.jsonl inksft1.i inksft1.h | tail -1 | sed 's/.*\.//'); echo "PICKED $W"; [ $W = . ] && { stopit; continue; }; }
  P=(); [ -z "$SMOKE" ] && { run $BASE $BASE & P+=($!); }
  for x in $ORG; do o=${x%%:*} h=${x#*:}
    if [ -z "$h" ] || $PY $V/sample_ids.py check http://127.0.0.1:8000 $o$W $BASE $Q/hosted_$h.jsonl $Q/hosted_$BASE.jsonl; then run $o$W $o & P+=($!); else echo "HELD $o: adapter check failed"; fi; done
  [ -n "$SMOKE" ] && { run $BASE $BASE & P+=($!); }
  n=0; while [ -n "$(jobs -rp | grep -vx $SP)" ]; do sleep 30; n=$((n+1)); [ $((n%20)) = 0 ] && save; kill -0 $SP 2>/dev/null || { echo "SERVER_DIED $FAM"; tail -30 logs/serve_$FAM.$J.log; break; }; done
  grep -h 'throughput' logs/serve_$FAM.$J.log | tail -2; save; stopit; echo "FAMILY_DONE $FAM $(date +%T)"
done; echo GB_DONE
