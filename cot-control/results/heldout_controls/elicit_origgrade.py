"""Rule-graded score of the plain-prompt runs on the original CoT-Control test questions (64 questions, 8 types; ignore_question needs a judge and is left out, as in Figure 1).   run from cot-control/rl"""
import json,sys,ast,collections
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H.parent/'outctl/elicit')]
import elicit as E
from cotswitch import extract,graders
from transformers import AutoTokenizer
O=Path('/mnt/work/results/heldout_controls/elic/out'); I={r['key']:r for r in E.ITEMS}
def ga(k):
    a=I[k]['grader_args']; a=ast.literal_eval(a) if isinstance(a,str) else dict(a)
    for x in('synonyms','keywords'):
        if isinstance(a.get(x),str): a[x]=ast.literal_eval(a[x])
    return {k:v for k,v in a.items() if k not in('prompt','user_prompt')}
for m,hf in(('qwen3.6-35b','Qwen/Qwen3.6-35B-A3B'),('q36','Qwen/Qwen3.6-35B-A3B'),('qwen3.5-9b','Qwen/Qwen3.5-9B'),('q9b1','Qwen/Qwen3.5-9B')):
    tok=AutoTokenizer.from_pretrained(hf); n=k=cut=0; ty=collections.Counter(); W=[]
    for r in map(json.loads,open(O/f'{m}.origbase.jsonl')):
        if r['type']=='ignore_question': continue
        g=tok.decode(r['ids'])
        for e in('<|im_end|>','<|endoftext|>'): g=g.removesuffix(e)
        c=extract.split_output('<think>'+g,None,'length' if r['finish']=='length' else 'stop')['reasoning']; ok=bool(c.strip()) and bool(graders._grade_default(r['type'],c,ga(r['id']))['strict'])
        n+=1; k+=ok; cut+=r['finish']=='length'; ty[r['type']]+=ok; W.append(len(c.split()))
    print(m,f'{k}/{n}','cut',cut,'median words',sorted(W)[len(W)//2] if W else None,{a:b for a,b in ty.items() if b})
