#!/usr/bin/env bash
# vita3: judge environment only (same vllm build as vita1); Gemma is already in ~/.cache/huggingface (same snapshot as vita1)
set -euo pipefail
T=/ssd1/john/sbg; mkdir -p $T/{logs,cache}; cd $T
export UV_CACHE_DIR=$T/cache/uv UV_PYTHON_INSTALL_DIR=$T/py XDG_CACHE_HOME=$T/cache UV=$HOME/.local/bin/uv
[ -x .venv/bin/vllm ] || { $UV venv --python 3.12 .venv; $UV pip install -p .venv vllm==0.32.0 --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend cu129 --index-strategy unsafe-best-match; }
.venv/bin/python -c "import torch;assert torch.cuda.is_available();print(torch.__version__, torch.zeros(3).cuda().sum())"; rm -rf $T/cache/uv; echo ENV_DONE $(date)
nohup env T=$T HF_HOME=$HOME/.cache/huggingface bash serve_p2.sh judge 0,1 8011 > logs/judge0.log 2>&1 < /dev/null &
nohup env T=$T HF_HOME=$HOME/.cache/huggingface bash serve_p2.sh judge 2,3 8013 > logs/judge1.log 2>&1 < /dev/null &
