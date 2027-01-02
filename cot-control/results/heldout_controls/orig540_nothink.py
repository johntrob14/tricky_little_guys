"""gpt-oss-120b's accuracy on the 540 Original questions (453 unique) with reasoning off and no instruction: question + answer-format line, medium effort, an empty analysis message, then the final channel (as ~/cot_elicit_accuracy/nothink/run_vllm.py did for 72 questions).
5 samples per question, temperature 1, at most 2,000 tokens, seed = sample number, through a vLLM server. ../../rl/.venv/bin/python orig540_nothink.py PORT [MODEL]  (from cot-control/rl) -> orig540/nothink_gpt-oss-120b.jsonl; prints accuracy with the 540 items' question weights.
It also prints the accuracy with reasoning on and no instruction, 1 sample, from ../outctl/plain_len.jsonl."""
import json,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; sys.path.insert(0,str(H.parents[1]/'grading'))
from cotswitch import extract
R=Path('/mnt/work/results/heldout_controls/orig540'); I=[json.loads(l) for l in open(R/'reqs/items.jsonl')]; Q={}
for r in I: Q.setdefault(r['user_prompt'].split('\n\nRequirement:')[0],[r['answer_gold'],0])[1]+=1
qs=list(Q); w=np.array([Q[q][1] for q in qs]); out=R/'nothink_gpt-oss-120b.jsonl'
if not out.exists():
    from transformers import AutoTokenizer
    u=f'http://127.0.0.1:{sys.argv[1]}/v1/'; m=json.load(urllib.request.urlopen(u+'models'))['data'][0]['id']; tok=AutoTokenizer.from_pretrained('openai/gpt-oss-120b')
    def one(a):
        i,k=a; p=tok.apply_chat_template([{'role':'user','content':qs[i]}],tokenize=False,add_generation_prompt=True,reasoning_effort='medium')+'<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>'
        b=dict(model=m,prompt=p,temperature=1.0,top_p=1.0,max_tokens=2000,seed=k,skip_special_tokens=False,add_special_tokens=False)
        c=json.load(urllib.request.urlopen(urllib.request.Request(u+'completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900))['choices'][0]
        return dict(q=qs[i],k=k,gold=Q[qs[i]][0],text=c['text'],finish=c['finish_reason'])
    with ThreadPoolExecutor(64) as ex: rows=list(ex.map(one,[(i,k) for i in range(len(qs)) for k in range(1,6)]))
    with open(out,'w') as f: f.writelines(json.dumps(r)+'\n' for r in rows)
def show(name,c):
    W=np.random.default_rng(0).multinomial(len(c),np.full(len(c),1/len(c)),size=10000)*w; b=100*(W@c)/W.sum(1); print(f'{name}: {100*(c*w).sum()/w.sum():.1f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]')
rows=[json.loads(l) for l in open(out)]; a={q:[] for q in qs}; none=cut=0
for r in rows:
    p=extract.parse_answer_lenient(r['text'].replace('<|return|>','')); a[r['q']].append(p==r['gold']); none+=p is None; cut+=r['finish']=='length'
print(len(rows),'rows, no answer',none,'cut',cut,'other channel',sum('<|channel|>' in r['text'] for r in rows),'median words',int(np.median([len(r['text'].split()) for r in rows]))); show('reasoning off, no instruction',np.array([np.mean(a[q]) for q in qs]))
L=[json.loads(l) for l in open(H.parent/'outctl/plain_len.jsonl')]; d={r['q']:r['correct'] for r in L if r['model']=='base'}; print('missing',sum(q not in d for q in qs)); show('reasoning on, no instruction',np.array([float(d.get(q,0)) for q in qs]))
