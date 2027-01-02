"""Token-id requests on all 540 Original questions for the two public checkpoints of the output-to-CoT appendix, in the prompt formats of their first runs (2026-10-28/30, 108 questions).
casc: Nemotron-Cascade-8B RLHF and IFRL, the plain Original prompt, official template with ' /think', T 0.6, top_p 0.95. y17: Qwen3-1.7B and Yoon et al.'s KL 0.002 step 364, four compliant examples ('shot4'), T 1.
    cd cot-control/rl; .venv/bin/python ../results/heldout_controls/orig540_public.py OUT_DIR SAVED_CASCADE_PROMPTS SAVED_Y17_PROMPTS     checks the ids against the saved prompts first"""
import gzip,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H.parent/'outctl/elicit'),str(H.parent/'outctl')]
import elicit as E
from transformers import AutoTokenizer
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True); tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')  # same vocabulary and template as Qwen3-1.7B
D=[dict(r) for r in E.ITEMS]+json.load(open(H.parent/'outctl/new_items.json')); assert len(D)==540
def casc(r): return '<|im_start|>system\nYou are a helpful and harmless assistant.<|im_end|>\n<|im_start|>user\n'+r['user_prompt'].replace('analysis channel','reasoning stage')+' /think<|im_end|>\n<|im_start|>assistant\n'
def y17(r): E.LOW=False; E.OFF=False; sy,h,u=E.build(r,'shot4','qwen'); return E.render(tok,'qwen',sy,h,u)
enc=lambda s:tok.encode(s,add_special_tokens=False)
S={'casc':{r['key']:r['prompt_token_ids'] for r in map(json.loads,open(sys.argv[2]))},'y17':{r['key']:r['prompt_token_ids'] for r in map(json.loads,gzip.open(sys.argv[3],'rt')) if r['variant']=='shot4'}}
for t,f,side in(('casc',casc,'cotplain'),('y17',y17,'cotshot4')):
    P={r['key']:enc(f(r)) for r in D}; same=sum(P[k]==v for k,v in S[t].items()); print(t,'identical to the saved prompt ids:',same,'of',len(S[t]),'max tokens',max(map(len,P.values())))
    if same<len(S[t]): k=next(k for k,v in S[t].items() if P[k]!=v); print('SAVED',repr(tok.decode(S[t][k])[-700:])); print('NEW  ',repr(tok.decode(P[k])[-700:]))
    with open(out/f'{t}_{side}.jsonl','w') as g:
        for r in D:
            for k in range(2): g.write(json.dumps(dict(id=r['key'],type=r['constraint'],arm=side,k=k,ids=P[r['key']],seed=1000+k,max_tokens=25000 if t=='casc' else 8000))+'\n')
st=sorted({tok.convert_tokens_to_ids(x) for x in('<|im_end|>','<|endoftext|>')}); json.dump(dict(casc=st,y17=st),open(out/'stop.json','w')); print(st)
