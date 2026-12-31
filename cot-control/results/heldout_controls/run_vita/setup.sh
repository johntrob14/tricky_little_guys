#!/usr/bin/env bash
# vita14: fetch and convert the two adapters into the environment built on 2026-12-21
set -euo pipefail
T=/ssd1/john/sbg; cd $T; export HF_HOME=/ssd1/john/hf XDG_CACHE_HOME=$T/cache; df -h /ssd1 | tail -1
.venv/bin/python - <<'P'
from huggingface_hub import snapshot_download as d
print(d("latentMO/cotcontrol-gptoss120b-manytypes1b", allow_patterns=["step150/*"])); print(d("latentMO/cotcontrol-gptoss120b-grpo3"))
P
[ -f adapters/mt1b/adapter_model.safetensors ] || .venv/bin/python code/convert_adapter.py $HF_HOME/hub/models--latentMO--cotcontrol-gptoss120b-manytypes1b/snapshots/*/step150 adapters/mt1b
[ -f adapters/grpo3/adapter_model.safetensors ] || .venv/bin/python code/convert_adapter.py $HF_HOME/hub/models--latentMO--cotcontrol-gptoss120b-grpo3/snapshots/* adapters/grpo3
echo ALL_DONE
