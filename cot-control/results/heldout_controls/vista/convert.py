"""Adapter checkpoints -> names and shapes vLLM 0.35 (--enable-moe-shared-loras) loads. No weight values change.
Inkling shared experts: one w13 matrix per expert (gate and up rows) -> w1 (gate) and w3 (up). Row order is written both ways: X.i = interleaved as in the base checkpoint, X.h = gate rows then up rows; the served check picks one."""
import sys,os,json,re,torch
from safetensors import safe_open
from safetensors.torch import save_file
src,out,fam=sys.argv[1:4]
f=safe_open(src+'/adapter_model.safetensors','pt'); T={}; par=[]
V=('i','h') if fam=='ink' else ('',); O={v:{} for v in V}
for k in f.keys():
    t=f.get_tensor(k)
    if not torch.isfinite(t).all(): sys.exit('NONFINITE '+k)
    if fam=='ds':
        n=k.replace('.self_attn.','.attn.').replace('.mlp.','.ffn.').replace('.shared_experts.gate_proj.','.shared_experts.w1.').replace('.shared_experts.up_proj.','.shared_experts.w3.')
        O[''][n]=t.contiguous(); continue
    if '.shared_experts.' not in k:
        for v in V: O[v][k]=t.contiguous()
        continue
    k=k.replace('.shared_experts.','.sink_experts.')
    if '.w13.lora_A' in k:
        for v in V:
            for w in('w1','w3'): O[v][k.replace('.w13.',f'.{w}.')]=t.clone()
    elif '.w13.lora_B' in k:
        S,R,r=t.shape; n=t.norm(dim=-1); par.append([(n[:,0::2].mean()/n[:,1::2].mean()).item(),(n[:,:R//2].mean()/n[:,R//2:].mean()).item()])
        for v,(g,u) in dict(i=(t[:,0::2],t[:,1::2]),h=(t[:,:R//2],t[:,R//2:])).items():
            O[v][k.replace('.w13.','.w1.')]=g.reshape(-1,r).contiguous(); O[v][k.replace('.w13.','.w3.')]=u.reshape(-1,r).contiguous()
    elif '.w2.lora_A' in k:
        for v in V: O[v][k]=t.permute(1,0,2).reshape(t.shape[1],-1).contiguous()
    else:
        for v in V: O[v][k]=t.contiguous()
C=json.load(open(src+'/adapter_config.json')); print(src.split('/hub/')[-1],'r',C['r'],'alpha',C['lora_alpha'],'target_modules',C['target_modules'],'rank/alpha patterns',C.get('rank_pattern'),C.get('alpha_pattern'),'rslora',C.get('use_rslora'))
if par: p=torch.tensor(par).log2().abs().mean(0); print('  shared w13 B row norms, mean |log2 ratio|: even/odd rows %.3f, first/second half %.3f'%tuple(p))
for v in V:
    d=out+('.'+v if v else ''); os.makedirs(d,exist_ok=True); names=sorted({re.sub(r'\.lora_[AB]\.weight$','',n).rsplit('.',1)[-1] for n in O[v]})
    save_file(O[v],d+'/adapter_model.safetensors'); json.dump(C|dict(target_modules=names),open(d+'/adapter_config.json','w'),indent=1); print('  wrote',d,len(O[v]),'tensors',names,flush=True)
