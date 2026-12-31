"""vLLM form of a Qwen3.5/3.6/3.8 adapter: Tinker's build_lora_adapter output with the split in_proj_q/k/v adapters fused into one rank-96 in_proj_qkv adapter (A stacked, B block-diagonal; exact).
   fuse_qkv.py IN_DIR OUT_DIR"""
import json,sys,os,re,torch
from safetensors.torch import load_file,save_file
i,o=sys.argv[1:]; import glob; W={}; [W.update(load_file(f)) for f in glob.glob(i+'/*.safetensors')]; os.makedirs(o); n=0
for k in [k for k in W if k.endswith('in_proj_q.lora_A.weight')]:
    p=k[:-len('q.lora_A.weight')]; A=[W.pop(p+x+'.lora_A.weight') for x in 'qkv']; B=[W.pop(p+x+'.lora_B.weight') for x in 'qkv']
    W[p+'qkv.lora_A.weight']=torch.cat(A).contiguous(); W[p+'qkv.lora_B.weight']=torch.block_diag(*B).contiguous(); n+=1
    assert torch.allclose(torch.cat([b@a for a,b in zip(A,B)]),W[p+'qkv.lora_B.weight']@W[p+'qkv.lora_A.weight'],atol=1e-6)
save_file(W,o+'/adapter_model.safetensors'); c=json.load(open(i+'/adapter_config.json')); assert c['lora_alpha']==c['r']==32
c['target_modules']=sorted({m for m in c['target_modules'] if m not in ('in_proj_q','in_proj_k','in_proj_v')}|{'in_proj_qkv'}); json.dump(c,open(o+'/adapter_config.json','w'),indent=1); print('FUSED',n,'layers',o)
