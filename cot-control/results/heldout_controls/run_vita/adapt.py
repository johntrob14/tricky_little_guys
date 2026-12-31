import sys,types; sys.modules["tinker"]=types.ModuleType("tinker"); sys.path.insert(0,"/ssd2/john/sbg/tcb")
from huggingface_hub import snapshot_download
from tinker_cookbook import weights
weights.build_lora_adapter(base_model=snapshot_download(sys.argv[1],local_files_only=True),adapter_path=sys.argv[2],output_path=sys.argv[3]); print("ADAPTER",sys.argv[3])
