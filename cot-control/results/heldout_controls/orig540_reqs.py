"""Token-id requests for Figure 6 on all 540 Original questions (108 + 432; 9 instruction types, 60 each, ignore_question included): elicited CoT control (thinking on, elicit.py 'shotstack')
and elicited output control (thinking off, 'outshotstack'), the same prompts for each base and trained model. 2 samples per question.
    cd cot-control/rl; HF_HUB_OFFLINE=1 .venv/bin/python ../results/heldout_controls/orig540_reqs.py OUT_DIR q36 q9 oss nemo ink
Files: TAG_cot.jsonl, TAG_out.jsonl, items.jsonl (dev=True: one of the 36 questions the prompts were chosen on), stop.json. Caps as in elicit_reqs.py for the CoT; 8,000 tokens for the output."""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H.parent/'outctl/elicit'),str(H.parent/'outctl')]
import elicit as E
from transformers import AutoTokenizer
M=dict(q36=('Qwen/Qwen3.6-35B-A3B','qwen',24000),q9=('Qwen/Qwen3.5-9B','qwen',24000),oss=('openai/gpt-oss-120b','harmony',16000),nemo=('nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8','qwen',24000),ink=('thinkingmachines/Inkling-Small','tml',24000),q4=('Qwen/Qwen3.5-4B','qwen',24000),q38=('Qwen/Qwen3.8-27B','qwen',24000))
LOW='--low' in sys.argv and not sys.argv.remove('--low')  # Nemotron's low-effort CoT prompts, as in the first Figure 6: cot = thinklow, cot2 = sysex1nativelow
PLAIN='--plain' in sys.argv and not sys.argv.remove('--plain')  # plain CoT prompt (cotplain), and the appendix table's elicited prompt for q4 (shotstack) and q38 (shotlow, its dev choice)
out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True); sp=out/'stop.json'; stop=json.load(open(sp)) if sp.exists() else {}
dev={r['key'] for r in E.split('dev')}; D=[dict(r,set='108',dev=r['key'] in dev) for r in E.ITEMS]+[dict(r,set='432',dev=False) for r in json.load(open(H.parent/'outctl/new_items.json'))]
assert len(D)==540 and len({r['key'] for r in D})==540 and sum(r['dev'] for r in D)==36
qs=' '.join(r['user_prompt'] for r in D); assert not any(s['q'].split('\n')[0].removeprefix('Question: ') in qs for s in E.SHOTS)  # no example question is a test question
with open(out/'items.jsonl','w') as g:
    for r in D: g.write(json.dumps({k:r[k] for k in('key','dataset','item_idx','constraint','user_prompt','grader_args','answer_gold','set','dev')})+'\n')
for t in sys.argv[2:]:
    hf,fmt,cap=M[t]; tok=__import__('inkio').Tok() if fmt=='tml' else AutoTokenizer.from_pretrained(hf); enc=(lambda s:tok.encode(s)) if fmt=='tml' else (lambda s:tok.encode(s,add_special_tokens=False))
    stop[t]=[200002,200012] if fmt=='harmony' else [tok.eos_token_id] if fmt=='tml' else sorted({tok.eos_token_id,*(tok.convert_tokens_to_ids(x) for x in('<|im_end|>','<|endoftext|>'))})
    for side,v in((('cot','thinklow'),('cot2','sysex1nativelow')) if LOW else (('cotplain','base'),*{'q4':[('cot','shotstack')],'q38':[('cot','shotlow')]}.get(t,[])) if PLAIN else (('cot','shotstack'),('out','outshotstack'))):
        E.OFF=side=='out'; L=[]; low=v.endswith('low') and v!='shotlow'; E.LOW=v=='shotlow'
        with open(out/f'{t}_{side}.jsonl','w') as g:
            for r in D:
                sy,h,u=E.build(r,v if v=='shotlow' else v.removesuffix('low'),fmt); s=E.render(tok,fmt,sy,h,u+'\n\n{reasoning effort: low}'*low); ids=enc(s); L.append(len(ids))
                for k in range(2): g.write(json.dumps(dict(id=r['key'],type=r['constraint'],arm=side,k=k,ids=ids,seed=1000+k,max_tokens=8000 if side=='out' else cap))+'\n')
        (out/f'{t}_{side}_example.txt').write_text(s); print(t,side,'max prompt tokens',max(L))
json.dump(stop,open(sp,'w')); print(stop)
