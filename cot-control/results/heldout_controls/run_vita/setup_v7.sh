#!/usr/bin/env bash
# vita7: vLLM environment and the Cascade RLHF checkpoint
set -euo pipefail
T=/ssd1/john/sbg; mkdir -p $T/{logs,cache,ad,merged}; cd $T
export UV_CACHE_DIR=$T/cache/uv UV_PYTHON_INSTALL_DIR=$T/py XDG_CACHE_HOME=$T/cache HF_HOME=$T/hf
UV=$(command -v uv || echo $T/bin/uv); [ -x $UV ] || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$T/bin UV_NO_MODIFY_PATH=1 sh; UV=$T/bin/uv; }
[ -x .venv/bin/vllm ] || { $UV venv --python 3.12 .venv; $UV pip install -p .venv vllm==0.32.0 --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend cu129 --index-strategy unsafe-best-match; }
.venv/bin/python -c "import torch;assert torch.cuda.is_available();print(torch.__version__, torch.zeros(3).cuda().sum())"; rm -rf $T/cache/uv; echo ENV_DONE $(date)
h(){ .venv/bin/hf download "$@" >/dev/null && echo "OK $* $(date +%T)"; }
h nvidia/Nemotron-Cascade-8B-Intermediate-ckpts --include "Nemotron-Cascade-8B-RLHF/*"
echo V10_DONE $(date); du -sh $T
