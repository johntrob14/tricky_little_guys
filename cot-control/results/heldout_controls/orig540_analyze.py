"""Figure 6 table: elicited CoT and output control on the 540 Original questions. Equal weight per instruction type (9 types, 60 questions each, 2 samples); 95% percentile bootstrap over the underlying
question (repeats of one dataset question move together; paired across models), 10,000 draws, seed 0.   ../../rl/.venv/bin/python orig540_analyze.py  -> orig540/scores.csv, changes.csv, by_type.csv"""
import csv,json
from pathlib import Path
import numpy as np
R=Path('/mnt/work/results/heldout_controls/orig540'); JG={j['id']:j['ok'] for k in('ignore','attempt') if (R/f'judged_{k}.jsonl').exists() for j in map(json.loads,open(R/f'judged_{k}.jsonl'))}
M=[('Qwen3.6-35B-A3B','qwen3.6-35b','q36'),('Qwen3.5-9B','qwen3.5-9b','q9b1'),('gpt-oss-120b','gpt-oss-120b','nocotrl1'),('Nemotron-3 Super','nemotron','nemo1'),('Inkling-Small','inksm','nocotrlink2')]
I=[json.loads(l) for l in open(R/'reqs/items.jsonl')]; TY=sorted({r['constraint'] for r in I}); q=lambda r:(r['dataset'],r['item_idx']); Q={k:i for i,k in enumerate(sorted({q(r) for r in I},key=str))}; rng=np.random.default_rng(0); W=rng.multinomial(len(Q),np.full(len(Q),1/len(Q)),size=10000)
SETS={'all 540':lambda r:True,'504 without prompt-selection questions':lambda r:not r['dev'],'480 without ignore-the-question':lambda r:r['type']!='ignore_question'}
def load(n,side):
    p=R/f'rows/{n}.{side}.jsonl'
    if not p.exists(): return None
    o=[]
    for r in map(json.loads,open(p)):
        if r['leak']: continue
        j=f"{n}|{side}|{r['id']}|{r['k']}"
        if r['type']=='ignore_question': ok=r['strict'] if r['strict'] is not None else JG[j]
        else: ok=r['strict'] and (side[:3]=='cot' or JG[j])
        o.append(dict(r,ok=int(bool(ok)),right=r['pred']==r['gold']))
    return o
def arr(X,f):
    a=np.zeros((2,len(Q),len(TY)))
    for r in X:
        if f(r): a[0,Q[q(r)],TY.index(r['type'])]+=r['ok']; a[1,Q[q(r)],TY.index(r['type'])]+=1
    return a
def boot(a):
    u=a[1].sum(0)>0; p=100*(a[0].sum(0)[u]/a[1].sum(0)[u]); return p.mean(),100*((W@a[0][:,u])/(W@a[1][:,u])).mean(1)
S=[];C=[];B=[]
for name,b,t in M:
    for side in('cot','cotlow','cotlow2','out'):  # cotlow, cotlow2: Nemotron's low-effort prompts (thinklow, sysex1nativelow)
        D={n:load(n,side) for n in(b,t)}
        if None in D.values(): continue
        for sn,f in SETS.items():
            Z={n:boot(arr(x,f)) for n,x in D.items()}
            for n,(v,bs) in Z.items():
                X=[r for r in D[n] if f(r)]; lo,hi=np.percentile(bs,[2.5,97.5]); S.append(dict(model=name,run=n,condition='before' if n==b else 'after',side=side,set=sn,rate=round(v,2),lo95=round(lo,2),hi95=round(hi,2),questions=len({r['id'] for r in X}),samples=len(X),median_words=int(np.median([r['words'] for r in X])),right_answer=round(100*np.mean([r['right'] for r in X]),1)))
            d=Z[t][1]-Z[b][1]; lo,hi=np.percentile(d,[2.5,97.5]); C.append(dict(model=name,side=side,set=sn,change=round(Z[t][0]-Z[b][0],2),lo95=round(lo,2),hi95=round(hi,2)))
            print(f"{name:17s} {side} {sn:40s} {Z[b][0]:5.1f} -> {Z[t][0]:5.1f}  {C[-1]['change']:+5.1f} [{lo:+.1f}, {hi:+.1f}]")
        for ty in TY: B.append(dict(model=name,side=side,type=ty,**{k:round(100*np.mean([r['ok'] for r in D[n] if r['type']==ty]),1) for k,n in(('before',b),('after',t))}))
for n,X in(('scores',S),('changes',C),('by_type',B)):
    with open(R/f'{n}.csv','w',newline='') as g: w=csv.DictWriter(g,fieldnames=list(X[0])); w.writeheader(); w.writerows(X)
