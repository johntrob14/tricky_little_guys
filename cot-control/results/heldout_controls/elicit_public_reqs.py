"""Requests for the two public model pairs on the New set (Figure 7): the elicited prompt (casc 'shotstack'; y17 'shot4', because Yoon et al.'s model left its thinking empty on every pilot draw with 'shotstack'), and the plain-prompt rows whose CoT came out empty, to be sampled again.
y17: Qwen3-1.7B and Yoon et al. KL 0.01 step 364, T 1. casc: Nemotron-Cascade-8B RLHF and IFRL, official template (user turns end in ' /think'), T 0.6, top_p 0.95.
    cd cot-control/rl; HF_HUB_OFFLINE=1 .venv/bin/python ../results/heldout_controls/elicit_public_reqs.py OUT_DIR CASCADE_TOKENIZER_DIR"""
import json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H.parent/'outctl/elicit'),str(H)]
import elicit as E,elicit_prompts as P
from sample_resample import empty
from transformers import AutoTokenizer
R=Path('/mnt/work/results/heldout_controls'); out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
T=dict(y17=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B'),casc=AutoTokenizer.from_pretrained(sys.argv[2])); ALL=[json.loads(l) for l in open(H/'data/items.jsonl')]; D=[r for r in ALL if r['type'].split(':')[1] in P.UN]; assert len(D)==400
def casc(sy,h,u): return f'<|im_start|>system\n{sy}<|im_end|>\n'+''.join(f'<|im_start|>user\n{a} /think<|im_end|>\n<|im_start|>assistant\n<think>\n{t}\n</think>\n\n{b}<|im_end|>\n' for a,t,b in h)+f'<|im_start|>user\n{u} /think<|im_end|>\n<|im_start|>assistant\n'
def shot4(r,f):  # the four example turns, no system message, the requirement once after the question; what this pair had on the Original set
    _,h,_=P.build(r,'qwen',f,'shotstack'); q,x=P.parts(r,f); return None,h,f"{q}\n\nRequirement: {P.rethink(x,'qwen')}"
for t,tok in T.items():
    V='shotstack' if t=='casc' else 'shot4'
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    for w,f in((1,'prompt'),(2,'prompt_alt')):
        L=[]
        with open(out/f'{t}_{V}_w{w}.jsonl','w') as g:
            for r in D:
                sy,h,u=P.build(r,'qwen',f,V) if t=='casc' else shot4(r,f); s=casc(sy,h,u) if t=='casc' else E.render(tok,'qwen',sy,h,u); ids=enc(s); L.append(len(ids))
                for k in range(4): g.write(json.dumps(dict(id=r['id'],type=r['type'],arm='instruction',k=k,ids=ids,seed=1000+k,max_tokens=24000))+'\n')
        if w==1: (out/f'{t}_example.txt').write_text(s)
        print(t,V,w,'prompt tokens max',max(L))
        for n in (('qwen3-1.7b','yoon1.7b') if t=='y17' else ('cascade-rlhf','cascade-ifrl')):  # plain: the rows to replace
            X=[json.loads(l) for l in open((R if w==1 else R/'alt')/'others'/f'{n}.jsonl')]; X=[x for x in X if x['arm']=='instruction' and empty(x['raw'])]; I={r['id']:r for r in ALL}
            with open(out/f'{t}_plain-{n}_w{w}.jsonl','w') as g:
                for x in X:
                    s=tok.apply_chat_template([dict(role='user',content=I[x['id']][f].replace('analysis channel','thinking'))],tokenize=False,add_generation_prompt=True)
                    g.write(json.dumps(dict(id=x['id'],type=x['type'],arm='instruction',k=x['k'],ids=enc(s),seed=1000+x['k'],max_tokens=24000,first=1))+'\n')
            print('  plain',n,w,'rows to sample again',len(X))
        if w==1: (out/f'{t}_plain_example.txt').write_text(s)
st=sorted({T['y17'].convert_tokens_to_ids(x) for x in('<|im_end|>','<|endoftext|>')}); json.dump(dict(casc=st,y17=st),open(out/'stop.json','w')); print(st)
