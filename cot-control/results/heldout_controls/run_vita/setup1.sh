#!/usr/bin/env bash
# vita1: environment (as on vita14, vllm 0.32.0 cu129) and the two adapters. Both base models were already in /ssd2/john/hf.
set -euo pipefail
T=/ssd2/john/sbg; cd $T; mkdir -p logs adapters cache
export HF_HOME=/ssd2/john/hf UV_CACHE_DIR=$T/cache/uv UV_PYTHON_INSTALL_DIR=$T/py XDG_CACHE_HOME=$T/cache UV=$HOME/.local/bin/uv
[ -x .venv/bin/vllm ] || { $UV venv --python 3.12 .venv; $UV pip install -p .venv vllm==0.32.0 --extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend cu129 --index-strategy unsafe-best-match; $UV pip install -p .venv -e code/nocotrl_vllm_plugin; }
.venv/bin/python -c "import torch;assert torch.cuda.is_available();print(torch.__version__)"; echo ENV_DONE $(date)
.venv/bin/hf download latentMO/cotcontrol-gptoss120b-manytypes1b --include "step150/*"; .venv/bin/hf download latentMO/cotcontrol-gptoss120b-grpo3
[ -f adapters/mt1b/adapter_model.safetensors ] || .venv/bin/python code/convert_adapter.py $HF_HOME/hub/models--latentMO--cotcontrol-gptoss120b-manytypes1b/snapshots/*/step150 adapters/mt1b
[ -f adapters/grpo3/adapter_model.safetensors ] || .venv/bin/python code/convert_adapter.py $HF_HOME/hub/models--latentMO--cotcontrol-gptoss120b-grpo3/snapshots/* adapters/grpo3
echo ALL_DONE $(date)
