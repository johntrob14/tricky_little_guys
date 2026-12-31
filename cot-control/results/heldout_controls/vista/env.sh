# Source on a Vista compute node. Everything on $SCRATCH (purged after ~10 idle days); results copied to $WORK/results/heldout_controls.
B=$SCRATCH/heldout; mkdir -p $B/{hf,cache,adapters,logs,out}
export HF_HOME=$B/hf UV_CACHE_DIR=$B/cache/uv UV_PYTHON_INSTALL_DIR=$B/py XDG_CACHE_HOME=$B/cache HF_HUB_DISABLE_TELEMETRY=1
export VLLM_CACHE_ROOT=$B/cache/vllm TRITON_CACHE_DIR=$B/cache/triton TORCHINDUCTOR_CACHE_DIR=$B/cache/inductor CUDA_CACHE_PATH=$B/cache/cuda VLLM_NO_USAGE_STATS=1
PY=$B/venv/bin/python
export FLASHINFER_WORKSPACE_BASE=$B/cache/fi
# nvc (the default CC on Vista) cannot build Triton's helper, and Inkling adapters need the fused all-reduce off
export CC=gcc CXX=g++ INKLING_MULTIMEM_AR=0
