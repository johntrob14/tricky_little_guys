#!/bin/bash
#SBATCH -J heldout-get
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o heldout-get.%j.out
#SBATCH -e heldout-get.%j.out
# CPU node: environment, base models (native weights) and adapters
# Source on a Vista compute node. Everything on $SCRATCH (purged after ~10 idle days); results copied to $WORK/results/heldout_controls.
B=$SCRATCH/heldout; mkdir -p $B/{hf,cache,adapters,logs,out}
export HF_HOME=$B/hf UV_CACHE_DIR=$B/cache/uv UV_PYTHON_INSTALL_DIR=$B/py XDG_CACHE_HOME=$B/cache HF_HUB_DISABLE_TELEMETRY=1
export VLLM_CACHE_ROOT=$B/cache/vllm TRITON_CACHE_DIR=$B/cache/triton TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor CUDA_CACHE_PATH=$B/cache/cuda VLLM_NO_USAGE_STATS=1
PY=$B/venv/bin/python
[ -x $B/bin/uv ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$B/bin UV_NO_MODIFY_PATH=1 sh
[ -d $B/venv ] || $B/bin/uv venv -q --python 3.12 $B/venv
$B/bin/uv pip install -q --python $PY vllm==0.35.0 transformers==5.24.0 accelerate aiohttp "huggingface_hub[hf_xet]" && echo ENV_DONE
H=$B/venv/bin/hf
for r in nocotrl-inklingsmall-ink2 cotcontrol-inklingsmall-inksft1 cotcontrol-ds41flash-obf2g cotcontrol-ds41flash-rwsft1; do $H download latentMO/$r --quiet && echo GOT $r $(date +%T); done
$H download latentMO/cotcontrol-inklingsmall-inkrl1 --include 'step90/*' --quiet && echo GOT inkrl1 $(date +%T)
for m in CharyZeng/Inkling-Small-4layer thinkingmachines/Inkling-Small deepseek-ai/DeepSeek-V4.1-Flash-1017; do
  for t in 1 2 3; do $H download $m --quiet && { echo GOT $m $(date +%T); break; }; sleep 20; done; done
df -h $SCRATCH | tail -1; du -sh $B/hf; echo GET_DONE
