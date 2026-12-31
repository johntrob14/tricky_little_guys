#!/bin/bash
# One-GPU check of the serving setup with the 4-layer Inkling: compiler, vLLM flags, adapter loading.
. $WORK/heldout/vista/env.sh; module load cuda 2>/dev/null; export CC=gcc CXX=g++ HF_HUB_OFFLINE=1; V=$WORK/heldout/vista; cd $B; which nvcc; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
$PY -c "import torch,triton;print('torch',torch.__version__,torch.version.cuda,'triton',triton.__version__,torch.cuda.is_available())"
T=/tmp/h4; mkdir -p $T; for v in i h; do [ -f $T/inksft1.$v/adapter_config.json ] || $PY $V/cut4.py adapters/inksft1.$v $T/inksft1.$v; done
M=$(ls -d $HF_HOME/hub/models--CharyZeng--Inkling-Small-4layer/snapshots/*)
setsid venv/bin/vllm serve $M --served-model-name inksm --enable-lora --max-loras 3 --max-cpu-loras 6 --max-lora-rank 32 --enable-moe-shared-loras --enable-lora-embedding-modules --lora-modules inksft1.i=$T/inksft1.i inksft1.h=$T/inksft1.h --max-num-seqs 256 --host 127.0.0.1 --port 8000 --max-model-len 28000 --seed 0 --enable-trace-replay ${F:---gpu-memory-utilization 0.90} > logs/devtest.log 2>&1 & SP=$!
for i in $(seq 240); do curl -s -m 3 -o /dev/null -f localhost:8000/health && { UP=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 5; done
if [ -n "$UP" ]; then echo UP; for m in inksm inksft1.i inksft1.h; do curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"$m\",\"prompt\":\"The capital of France is\",\"max_tokens\":8,\"temperature\":0,\"logprobs\":1}" | cut -c1-500; echo; done
else echo FAILED; grep -E 'Error|error:' logs/devtest.log | tail -8 | cut -c1-600; fi
kill -- -$SP; sleep 5; echo TEST_DONE
