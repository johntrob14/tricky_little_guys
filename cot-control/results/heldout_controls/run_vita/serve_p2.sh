#!/usr/bin/env bash
# vita1, part 2 runs. serve_p2.sh policy GPUS PORT name[ name...]   |   serve_p2.sh judge GPUS PORT     (same settings as serve1.sh; adapters listed by name)
set -euo pipefail
T=${T:-/ssd2/john/sbg}; cd $T; K=$1 G=$2 PORT=$3; shift 3
export HF_HOME=${HF_HOME:-/ssd2/john/hf} HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$T/cache VLLM_CACHE_ROOT=$T/cache/vllm TRITON_CACHE_DIR=$T/cache/triton
export CPATH=$(ls -d $T/py/cpython-3.12*/include/python3.12 2>/dev/null | head -1)
for g in ${G//,/ }; do U=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); [ "$U" -lt 1000 ] || { echo "GPU $g busy ($U MiB)"; exit 1; }; done
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID
if [ $K = policy ]; then
L=(); for n in "$@"; do L+=("$n=$T/adapters/$n"); done
exec .venv/bin/vllm serve openai/gpt-oss-120b --served-model-name gpt-oss-120b --host 127.0.0.1 --port $PORT --tensor-parallel-size 2 --max-model-len 20000 --gpu-memory-utilization 0.92 --seed 0 \
  --enable-lora --enable-moe-shared-loras --max-lora-rank 32 --max-loras 2 --max-cpu-loras 6 --lora-modules "${L[@]}"
else
exec .venv/bin/vllm serve $HF_HOME/hub/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475 --served-model-name google/gemma-4-31B-it --host 127.0.0.1 --port $PORT --tensor-parallel-size 2 --max-model-len 32768 --gpu-memory-utilization 0.92 --seed 0 \
  --reasoning-parser gemma4 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
fi
