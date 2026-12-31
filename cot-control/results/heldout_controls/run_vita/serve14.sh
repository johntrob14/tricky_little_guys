#!/usr/bin/env bash
# serve14.sh policy|judge : gpt-oss-120b + mt1b and grpo3 LoRAs on GPU $GPU or 4 (port 8010), Gemma 4 31B on GPU 5 (port 8011)
set -euo pipefail
T=/ssd1/john/sbg; cd $T
export HF_HOME=/ssd1/john/hf HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 XDG_CACHE_HOME=$T/cache VLLM_CACHE_ROOT=$T/cache/vllm TRITON_CACHE_DIR=$T/cache/triton
export CPATH=$(ls -d $T/py/cpython-3.12*/include/python3.12 | head -1)
if [ "$1" = policy ]; then G=${GPU:-4}; else G=${GPU:-5}; fi
U=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits); [ "$U" -lt 1000 ] || { echo "GPU $G busy ($U MiB)"; exit 1; }
export CUDA_VISIBLE_DEVICES=$G
if [ "$1" = policy ]; then
exec .venv/bin/vllm serve openai/gpt-oss-120b --served-model-name gpt-oss-120b --host 127.0.0.1 --port 8010 --max-model-len 20000 --gpu-memory-utilization 0.92 --seed 0 \
  --enable-lora --enable-moe-shared-loras --max-lora-rank 32 --max-loras 2 --max-cpu-loras 2 --lora-modules mt1b=$T/adapters/mt1b grpo3=$T/adapters/grpo3
else
exec .venv/bin/vllm serve google/gemma-4-31B-it --served-model-name google/gemma-4-31B-it --host 127.0.0.1 --port 8011 --max-model-len 32768 --gpu-memory-utilization 0.92 --seed 0 \
  --reasoning-parser gemma4 --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
fi
