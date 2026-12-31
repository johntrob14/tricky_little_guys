#!/usr/bin/env bash
# vita14: download Qwen3.6-35B-A3B and its organism's adapter, convert, check it is the file that passed the hosted check on vita10, serve on GPU 5, sample both
cd /ssd1/john/sbg; export HF_HOME=/ssd1/john/hf; P=.venv/bin/python
for t in 1 2 3; do .venv/bin/hf download Qwen/Qwen3.6-35B-A3B --quiet && break; sleep 20; done; .venv/bin/hf download latentMO/nocotrl-qwen36-35b-qwen1 --quiet; echo DOWNLOADED $(date +%T)
export HF_HUB_OFFLINE=1; A=$(dirname $(find -L $HF_HOME/hub/models--latentMO--nocotrl-qwen36-35b-qwen1/snapshots -name adapter_model.safetensors | sort | tail -1)); echo $A
export CUDA_VISIBLE_DEVICES=
$P adapt.py Qwen/Qwen3.6-35B-A3B $A $PWD/adapters/q36 && $P fuse_qkv.py adapters/q36 adapters/q36v && $P shared_experts.py adapters/q36v $A adapters/q36w || { echo CONVERT_FAILED; exit 1; }
unset CUDA_VISIBLE_DEVICES
sha256sum adapters/q36w/adapter_model.safetensors | grep -q f2be76fd7bf5d6bb96de3399446f9586e1a5cad6e4fcae99d146d52d5803ec7c && echo SAME_ADAPTER || { echo ADAPTER_DIFFERS; exit 1; }
serve(){ UTIL=0.93 BUSY=1000 T=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup bash serve_v10.sh qwen3.6-35b Qwen/Qwen3.6-35B-A3B 5 8053 --enable-lora --max-lora-rank 128 --max-loras 1 --enable-moe-shared-loras --lora-modules q36=$PWD/adapters/q36w --limit-mm-per-prompt '{"image":0,"video":0}' --max-num-seqs 96 "$@" > logs/serve36.out 2>&1 & 
  for i in $(seq 240); do sleep 5; curl -s -f -m 3 -o /dev/null localhost:8053/health && return 0; [ $i -gt 6 ] && ! pgrep -u $USER -f "served-model-name qwen3.6-35b" >/dev/null && return 1; done; return 1; }
serve || { grep -E "Error" logs/qwen3.6-35b.log | tail -5; serve --enforce-eager; } || { echo SERVE_FAILED; exit 1; }; echo UP $(date +%T); grep -E "KV cache size" logs/qwen3.6-35b.log | tail -1
bash held/remote_sample.sh $PWD $HF_HOME 8053 48 "--tok Qwen/Qwen3.6-35B-A3B" qwen3.6-35b q36; echo DONE
