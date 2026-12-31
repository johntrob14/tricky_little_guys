"""shared_experts.py for non-gated MoE models (w1=up_proj, w2=down_proj, no w3). vLLM's stacked packing needs a w3, which its non-gated layer never reads, so w3 is a copy of w1.   CONVERTED RAW OUT"""
import sys,os,re,json,glob
from safetensors.torch import load_file,save_file
c,raw,o=sys.argv[1:]; W={}; [W.update(load_file(f)) for f in glob.glob(c+'/*.safetensors')]; R=load_file(raw+'/adapter_model.safetensors'); os.makedirs(o,exist_ok=True)
L={re.search(r'layers\.(\d+)\.',k)[1]:re.sub(r'\.experts\.\d+\..*','',k) for k in W if re.search(r'\.experts\.\d+\.',k)}
conv={k:v for k,v in W.items() if re.search(r'\.experts\.(3|500)\.',k)}; W={k:v for k,v in W.items() if not re.search(r'\.experts\.\d+\.',k)}; n=0
for k,v in R.items():
    m=re.search(r'layers\.(\d+)\..*\.experts\.(w[123])(\.lora_[AB]\.weight)$',k)
    if not m or not v.numel(): continue
    v=v.contiguous(); p=L[m[1]]; W[f'{p}.experts.{m[2]}{m[3]}']=v; n+=1
    if m[2]=='w1': W[f'{p}.experts.w3{m[3]}']=v.clone()
    for e in (3,500):   # same factors as the per-expert conversion?
        x=conv[f"{p}.experts.{e}.{dict(w1='up_proj',w2='down_proj')[m[2]]}{m[3]}"]; assert torch.equal(x.float(),v[e if v.shape[0]>1 else 0].float()) if (torch:=__import__('torch')) else 0
save_file(W,o+'/adapter_model.safetensors'); j=json.load(open(c+'/adapter_config.json')); j['target_modules']=sorted(set(j['target_modules'])|{'experts.w1','experts.w2','experts.w3'}); json.dump(j,open(o+'/adapter_config.json','w'),indent=1); print('expert tensors',n,'layers',len(L)); print({k:tuple(v.shape) for k,v in W.items() if '.layers.1.mixer.experts' in k}); print({k:j[k] for k in('r','lora_alpha','rank_pattern','alpha_pattern','target_modules')})
