"""For vLLM --enable-moe-shared-loras: replace the per-expert keys that Tinker's converter writes by the raw adapter's stacked experts.w1/w2/w3 tensors.   shared_experts.py CONVERTED_DIR RAW_DIR OUT_DIR"""
import sys,os,re,json,glob,shutil
from safetensors.torch import load_file,save_file
c,raw,o=sys.argv[1:]; W={}; [W.update(load_file(f)) for f in glob.glob(c+'/*.safetensors')]; R=load_file(raw+'/adapter_model.safetensors'); os.makedirs(o)
pre={re.sub(r'\.experts\.0\.\w+_proj.*','',k):1 for k in W if '.experts.0.' in k}; L={re.search(r'layers\.(\d+)\.',p)[1]:p for p in pre}
ex=W[next(k for k in W if re.search(r'\.experts\.3\.up_proj\.lora_B',k))]; W={k:v for k,v in W.items() if not re.search(r'\.experts\.\d+\.',k)}; n=0
for k,v in R.items():
    m=re.search(r'layers\.(\d+)\..*(\.experts\.w[123]\.lora_[AB]\.weight)$',k)
    if m and v.numel(): W[L[m[1]]+m[2]]=v.contiguous(); n+=1
save_file(W,o+'/adapter_model.safetensors'); j=json.load(open(c+'/adapter_config.json')); j['target_modules']=sorted(set(j['target_modules'])|{'experts.w1','experts.w2','experts.w3'}); json.dump(j,open(o+'/adapter_config.json','w'),indent=1); print('expert tensors',n,'layers',len(L),o)
