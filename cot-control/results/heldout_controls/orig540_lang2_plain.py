"""Plain-prompt requests for the second language run (lang2 step 18) on the 540 Original questions, CoT and output, in the wording and rendering of Figure 2's saved samples (outctl/astra_more.py: cot and expl sides, medium effort).
    cd cot-control/rl; HF_HUB_OFFLINE=1 .venv/bin/python ../results/heldout_controls/orig540_lang2_plain.py OUT_DIR
Checks the user prompts against the saved ones first."""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; O=H.parent/'outctl'; sys.path[:0]=['.','../grading',str(O)]
import astra_more as A
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('openai/gpt-oss-120b'); D=[json.loads(l) for l in open('/mnt/work/results/heldout_controls/orig540/reqs/items.jsonl')]; assert len(D)==540; out=Path(sys.argv[1])
def user(it,side):
    if side=='cot': return it['user_prompt']
    a,b=A.to_output(it['user_prompt']).split('\n\nRequirement:'); return a+('' if it['constraint']=='ignore_question' else '\n\nState your answer, and then explain it.')+'\n\nRequirement:'+b
for side,f in(('cot','cotplain'),('expl','outplain')):
    old={r['key']:r['user'] for d in('more','big') for r in json.load(open(O/d/side/'lang1-s40'/'graded.json'))}; print(side,'prompts identical to the saved ones:',sum(old[r['key']]==user(r,side) for r in D),'of',len(D))
    with open(out/f'oss_{f}.jsonl','w') as g:
        for r in D:
            ids=tok.encode(tok.apply_chat_template([{'role':'user','content':user(r,side)}],tokenize=False,add_generation_prompt=True,reasoning_effort='medium')+(A.PREFILL if side=='expl' else ''),add_special_tokens=False)
            for k in range(2): g.write(json.dumps(dict(id=r['key'],type=r['constraint'],arm=f,k=k,ids=ids,seed=1000+k,max_tokens=16000 if side=='cot' else 8000))+'\n')
