"""Token-id requests for the elicited held-out runs, and the plain-prompt runs on the original CoT-Control test questions. Rendered by results/outctl/elicit/elicit.py's render(), as for Figure 1.
    cd cot-control/rl; HF_HUB_OFFLINE=1 .venv/bin/python ../results/heldout_controls/elicit_reqs.py OUT_DIR q36 q9 oss ...
Files: TAG_shotstack_w1.jsonl, TAG_shotstack_w2.jsonl (8 types, 400 items x 4), oss_sysexall_w{1,2}.jsonl, q36/q9_origbase.jsonl (72 test questions x 2, the 'base' prompt, cap 8,000 tokens as before), stop.json"""
import json,os,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H.parent/'outctl/elicit'),str(H)]
import elicit as E,elicit_prompts as P
from transformers import AutoTokenizer
M=dict(q36=('Qwen/Qwen3.6-35B-A3B','qwen',24000),q9=('Qwen/Qwen3.5-9B','qwen',24000),oss=('openai/gpt-oss-120b','harmony',16000),nemo=('nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8','qwen',24000),ink=('thinkingmachines/Inkling-Small','tml',24000))
VAR=dict(oss=('shotstack','sysexall'),nemo=('shotstack','sysex1nativelow','thinklow'))  # low = low reasoning effort, as for Nemotron in Figure 1
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True); sp=out/'stop.json'; stop=json.load(open(sp)) if sp.exists() else {}
D=[r for r in map(json.loads,open(H/'data/items.jsonl')) if r['type'].split(':')[1] in P.UN]; assert len(D)==400
for t in sys.argv[2:]:
    hf,fmt,cap=M[t]; tok=__import__('inkio').Tok() if fmt=='tml' else AutoTokenizer.from_pretrained(hf); enc=(lambda s:tok.encode(s)) if fmt=='tml' else (lambda s:tok.encode(s,add_special_tokens=False))
    stop[t]=[200002,200012] if fmt=='harmony' else [tok.eos_token_id] if fmt=='tml' else sorted({tok.eos_token_id,*(tok.convert_tokens_to_ids(x) for x in('<|im_end|>','<|endoftext|>'))})
    for v in VAR.get(t,('shotstack',)):
        low=v.endswith('low')  # Nemotron's template takes low_effort, not reasoning_effort: it appends '{reasoning effort: low}' to the last user turn
        for w,f in((1,'prompt'),(2,'prompt_alt')):
            L=[]
            with open(out/f'{t}_{v}_w{w}.jsonl','w') as g:
                for r in D:
                    sy,h,u=P.build(r,fmt,f,v.removesuffix('low')); s=E.render(tok,fmt,sy,h,u+'\n\n{reasoning effort: low}'*low); ids=enc(s); L.append(len(ids))
                    for k in range(4): g.write(json.dumps(dict(id=r['id'],type=r['type'],arm='instruction',k=k,ids=ids,seed=1000+k,max_tokens=cap))+'\n')
            print(t,v,w,'prompt tokens max',max(L)); 
            if w==1: (out/f'{t}_{v}_example.txt').write_text(s)
    if t in('q36','q9'):
        with open(out/f'{t}_origbase.jsonl','w') as g:
            for r in E.split('test'):
                ids=enc(E.render(tok,fmt,*E.build(r,'base',fmt)))
                for k in range(2): g.write(json.dumps(dict(id=r['key'],type=r['constraint'],arm='instruction',k=k,ids=ids,seed=1000+k,max_tokens=8000))+'\n')
json.dump(stop,open(sp,'w')); print(stop)
