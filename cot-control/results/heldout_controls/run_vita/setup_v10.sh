#!/usr/bin/env bash
# vita10: vLLM environment (same build as vita1/vita3) and the non-gpt-oss base models, checkpoints and adapters
set -euo pipefail
T=/ssd1/john/sbg; mkdir -p $T/{logs,cache,ad,merged}; cd $T
export UV_CACHE_DIR=$T/cache/uv UV_PYTHON_INSTALL_DIR=$T/py XDG_CACHE_HOME=$T/cache HF_HOME=$T/hf
UV=$(command -v uv || echo $T/bin/uv); [ -x $UV ] || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$T/bin UV_NO_MODIFY_PATH=1 sh; UV=$T/bin/uv; }
[ -x .venv/bin/vllm ] || { $UV venv --python 3.12 .venv; $UV pip install -p .venv vllm==0.32.0 --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend cu129 --index-strategy unsafe-best-match; }
.venv/bin/python -c "import torch;assert torch.cuda.is_available();print(torch.__version__, torch.zeros(3).cuda().sum())"; rm -rf $T/cache/uv; echo ENV_DONE $(date)
h(){ .venv/bin/hf download "$@" >/dev/null && echo "OK $* $(date +%T)"; }
h Qwen/Qwen3-1.7B; h just1nseo/qwen3-1.7b-if-rlvr-klabl-kl0p01
h nvidia/Nemotron-Cascade-8B-Intermediate-ckpts --include "Nemotron-Cascade-8B-RLHF/*" --include "Nemotron-Cascade-8B-IFRL/*"
h Qwen/Qwen3.5-9B; h latentMO/nocotrl-qwen35-9b-q9b1 --include "step80/*" --local-dir ad/q9b1
h Qwen/Qwen3.8-27B; h latentMO/cotcontrol-qwen38-opsd-grpo1 --include "step30/*" --local-dir ad/q38grpo
h Qwen/Qwen3.6-35B-A3B; h latentMO/nocotrl-qwen36-35b-qwen1 --include "step80/*" --local-dir ad/qwen1
echo V10_DONE $(date); du -sh $T
