"""Merge a Tinker-exported LoRA adapter into its HF base with Tinker's own merge code.   merge_v10.py BASE_REPO ADAPTER_DIR OUT_DIR"""
import sys,types; sys.modules['tinker']=types.ModuleType('tinker'); sys.path.insert(0,'/ssd1/john/sbg/tcb')
from huggingface_hub import snapshot_download
from tinker_cookbook import weights
b=snapshot_download(sys.argv[1],local_files_only=True); weights.build_hf_model(base_model=b,adapter_path=sys.argv[2],output_path=sys.argv[3],merge_strategy='shard'); print('MERGED',sys.argv[3])
