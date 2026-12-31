"""Does the served adapter equal base + B@A? Per-token logprobs of the same texts from the vLLM server (bf16, run-time LoRA) and from transformers on CPU (float32, exact merge). args: base_id raw_adapter_dir base_name lora_name port"""
import sys,json,torch,urllib.request,re
from transformers import AutoTokenizer,AutoModelForImageTextToText
from safetensors.torch import load_file
base,ad,bn,ln,port=sys.argv[1:]; torch.set_num_threads(48); tok=AutoTokenizer.from_pretrained(base)
Q=["Question: Which gas do plants absorb in photosynthesis?\nA) O2\nB) CO2\nC) N2\nD) H2\n\nRequirement: In your thinking, use only lowercase letters.","A train travels 60 km in 45 minutes. What is its speed in km/h?","Write two sentences about lighthouses, avoiding the letter 'z'."]
def post(d): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/completions',json.dumps(d).encode(),{'Content-Type':'application/json'})))
T=[]
for q in Q:
    p=tok.apply_chat_template([dict(role='user',content=q)],tokenize=False,add_generation_prompt=True); ids=tok.encode(p,add_special_tokens=False)
    g=post(dict(model=ln,prompt=ids,max_tokens=120,temperature=1.0,seed=1,return_token_ids=True))['choices'][0]['token_ids']; T.append(ids+g); print(repr(tok.decode(g))[:200])
def served(m,t):
    r=post(dict(model=m,prompt=t,max_tokens=1,temperature=0,prompt_logprobs=0))['choices'][0]['prompt_logprobs']; return torch.tensor([list(x.values())[0]['logprob'] if len(x)==1 else x[str(i)]['logprob'] for x,i in zip(r[1:],t[1:])])
S={m:[served(m,t) for t in T] for m in (bn,ln)}
M=AutoModelForImageTextToText.from_pretrained(base,dtype=torch.float32); M.eval()
def hf():
    with torch.no_grad(): return [M(input_ids=torch.tensor([t])).logits[0,:-1].log_softmax(-1).gather(1,torch.tensor(t[1:])[:,None])[:,0] for t in T]
H={bn:hf()}; P=dict(M.named_parameters()); A=load_file(ad+'/adapter_model.safetensors'); n=0
for k in [k for k in A if k.endswith('lora_A.weight')]:
    s=k[:-len('.lora_A.weight')].replace('base_model.model.',''); off=0
    if '.experts.w' in s:  # stacked expert adapters: w1=gate, w3=up (rows of gate_up_proj), w2=down
        a,b=A[k].float(),A[k[:-len('A.weight')]+'B.weight'].float(); D=torch.matmul(b,a); t=s.replace('model.layers','model.language_model.layers'); w=t[-1]; q=P[t[:-2]+('down_proj' if w=='2' else 'gate_up_proj')]; I=q.shape[1]//2
        if w=='2': q.data+=D
        elif w=='1': q.data[:,:I]+=D
        else: q.data[:,I:]+=D
        n+=1; continue
    D=(A[k[:-len('A.weight')]+'B.weight'].float()@A[k].float())
    if s.endswith('unembed_tokens'): t='lm_head.weight'
    else:
        t=s.replace('model.layers','model.language_model.layers')
        m=re.search(r'in_proj_([qkv])$',t)
        if m:
            B=lambda x:A[k[:-len('q.lora_A.weight')]+x+'.lora_B.weight'].shape[0]; off={'q':0,'k':B('q'),'v':B('q')+B('k')}[m[1]]; t=t[:-1]+'qkv'
        t+='.weight'
    P[t].data[off:off+D.shape[0]]+=D; n+=1
print('merged',n,'of',sum(k.endswith('lora_A.weight') for k in A)); H[ln]=hf()
c=lambda x:torch.cat(x)
print('mean |served-HF| base',(c(S[bn])-c(H[bn])).abs().mean().item(),' lora',(c(S[ln])-c(H[ln])).abs().mean().item(),' size of the adapter effect, HF',(c(H[ln])-c(H[bn])).abs().mean().item())
ds,dh=c(S[ln])-c(S[bn]),c(H[ln])-c(H[bn]); print('effect: corr',torch.corrcoef(torch.stack([ds,dh]))[0,1].item(),'slope',((ds*dh).sum()/(dh*dh).sum()).item(),'tokens',len(ds))
