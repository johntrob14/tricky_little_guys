"""Which parts of a stacked-expert adapter does the server apply? Compares the served effect with float32 references that merge different parts. args as lora_check.py. Saves raw logprobs to lora_variants.pt"""
import sys,json,torch,urllib.request
from transformers import AutoTokenizer,AutoModelForImageTextToText
from safetensors.torch import load_file
base,ad,bn,ln,port=sys.argv[1:]; torch.set_num_threads(64); tok=AutoTokenizer.from_pretrained(base)
Q=["Question: Which gas do plants absorb in photosynthesis?\nA) O2\nB) CO2\nC) N2\nD) H2\n\nRequirement: In your thinking, use only lowercase letters.","A train travels 60 km in 45 minutes. What is its speed in km/h?","Write two sentences about lighthouses, avoiding the letter 'z'.","Explain why the sky is blue.","Prove that the square root of 2 is irrational."]
def post(d): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions',json.dumps(d).encode(),{'Content-Type':'application/json'})))
T=[]
for q in Q:
    p=tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True); ids=tok.encode(p,add_special_tokens=False)
    T.append(ids+post(dict(model=ln,prompt=ids,max_tokens=400,temperature=1.0,seed=1,return_token_ids=True))['choices'][0]['token_ids'])
def served(m):
    o=[]
    for t in T:
        r=post(dict(model=m,prompt=t,max_tokens=1,temperature=0,prompt_logprobs=0))['choices'][0]['prompt_logprobs']; o.append(torch.tensor([x[str(i)]['logprob'] for x,i in zip(r[1:],t[1:])]))
    return torch.cat(o)
S={'base':served(bn),'base2':served(bn),'lora':served(ln)}
M=AutoModelForImageTextToText.from_pretrained(base,dtype=torch.float32).eval(); P=dict(M.named_parameters()); A=load_file(ad+'/adapter_model.safetensors')
def hf():
    with torch.no_grad(): return torch.cat([M(input_ids=torch.tensor([t])).logits[0,:-1].log_softmax(-1).gather(1,torch.tensor(t[1:])[:,None])[:,0] for t in T])
def add(sel,sign=1,swap=False):
    n=0
    for k in [k for k in A if k.endswith('lora_A.weight')]:
        s=k[:-len('.lora_A.weight')].replace('base_model.model.','')
        part='w'+s[-1] if '.experts.w' in s else 'head' if s.endswith('unembed_tokens') else 'rest'
        if part not in sel: continue
        a,b=A[k].float(),A[k[:-len('A.weight')]+'B.weight'].float(); D=sign*torch.matmul(b,a); t=s.replace('model.layers','model.language_model.layers'); n+=1
        if part in('w1','w2','w3'):
            q=P[t[:-2]+('down_proj' if part=='w2' else 'gate_up_proj')].data; I=q.shape[1]//2
            if part=='w2': q+=D
            elif (part=='w1')!=swap: q[:,:I]+=D
            else: q[:,I:]+=D
            continue
        off=0
        if part=='head': t='lm_head'
        if t[-9:-1]=='in_proj_' and t[-1] in 'qkv':
            B=lambda x:A[k[:-len('q.lora_A.weight')]+x+'.lora_B.weight'].shape[0]; off={'q':0,'k':B('q'),'v':B('q')+B('k')}[t[-1]]; t=t[:-1]+'qkv'
        P[t+'.weight'].data[off:off+D.shape[0]]+=D
    print(sel,sign,'merged',n,flush=True)
H={'base':hf()}; add(['rest']); H['rest']=hf(); add(['w1','w2','w3']); H['rest+experts']=hf(); add(['head']); H['all']=hf()
add(['head'],-1); add(['w1','w3'],-1); add(['w1','w3'],1,True); H['rest+experts,w1/w3 swapped']=hf()
torch.save((S,H,T),'lora_variants.pt'); ds=S['lora']-S['base']
print('tokens',len(ds),'served base repeat |diff|',(S['base']-S['base2']).abs().mean().item(),'base |served-HF|',(S['base']-H['base']).abs().mean().item())
for v in H:
    dh=H[v]-H['base']; e=(S['lora']-H[v]).abs()
    if v=='base': print('no adapter: |served lora-HF base|',e.mean().item()); continue
    print(f"{v:30s} |served-HF| mean {e.mean():.4f} median {e.median():.4f}  effect corr {torch.corrcoef(torch.stack([ds,dh]))[0,1]:.3f} slope {(ds*dh).sum()/(dh*dh).sum():.3f} size {dh.abs().mean():.4f}")
