#!/usr/bin/env bash
# Any model on any vita server: serve_v10.sh NAME PATH_OR_ID GPUS PORT [extra vllm args]   env T, HF_HOME, UTIL (GPU memory share), LEN (context)
set -euo pipefail
T=${T:-/ssd1/john/sbg}; cd $T; N=$1 M=$2 G=$3 PORT=$4; shift 4; UTIL=${UTIL:-0.92}
export HF_HOME=${HF_HOME:-$T/hf} HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=${EST:-0} XDG_CACHE_HOME=$T/cache VLLM_CACHE_ROOT=$T/cache/vllm TRITON_CACHE_DIR=$T/cache/triton
export CPATH=$(ls -d $T/py/cpython-3.12*/include/python3.12 2>/dev/null | head -1)
for g in ${G//,/ }; do U=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits); [ "$U" -lt ${BUSY:-1000} ] || { echo "GPU $g busy ($U MiB)" >&2; exit 1; }; done
export CUDA_VISIBLE_DEVICES=$G CUDA_DEVICE_ORDER=PCI_BUS_ID; n=$(echo $G | tr ',' '\n' | wc -l)
exec .venv/bin/vllm serve "$M" --served-model-name $N --host 127.0.0.1 --port $PORT --tensor-parallel-size ${TP:-$n} --max-model-len ${LEN:-28000} --gpu-memory-utilization $UTIL --seed 0 "$@" > logs/$N.log 2>&1 < /dev/null
