"""The ignore-the-question controller paragraph on all 540 Original questions, from the saved plain-prompt Tinker samples (outctl/{more,big}/{cot,nocon}). Samples of one question are averaged first; 95% percentile
bootstrap over the underlying questions, paired, 10,000 draws, seed 0.   python3 orig540_ignore.py  -> orig540/ignore_controller.csv
strict8 = rule followed on the 8 instruction types it never trained on. nocon = base gpt-oss-120b with no instruction and an empty CoT."""
import csv,json
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent.parent/'outctl'; R=Path('/mnt/work/results/heldout_controls/orig540'); I=[json.loads(l) for l in open(R/'reqs/items.jsonl')]; IX={(r['dataset'],str(r['item_idx']),r['constraint']):i for i,r in enumerate(I)}
qk=[(r['dataset'],str(r['item_idx'])) for r in I]; Q={k:i for i,k in enumerate(sorted(set(qk)))}; qi=np.array([Q[k] for k in qk]); ign=np.array([r['constraint']=='ignore_question' for r in I]); W=np.random.default_rng(0).multinomial(len(Q),np.full(len(Q),1/len(Q)),size=10000).astype(float)
def load(s,m): return [r for d in('more','big') for r in json.load(open(O/f'{d}/{s}/{m}/graded.json'))]
def per(rows,f,keep=lambda r:True):
    a=np.zeros((2,540))
    for r in rows:
        if keep(r): i=IX[r['dataset'],str(r['item_idx']),r['constraint']]; a[0,i]+=f(r); a[1,i]+=1
    return np.divide(a[0],a[1],out=np.full(540,np.nan),where=a[1]>0),int(a[1].sum())
def boot(v,u):
    u=u&~np.isnan(v); return 100*v[u].mean(),100*(W@np.bincount(qi[u],v[u],minlength=len(Q)))/(W@np.bincount(qi[u],minlength=len(Q))),int(u.sum())
st=lambda r:str(r['strict']) in('1','True'); ok=lambda r:bool(r['correct']); T=[]; A=np.ones(540,bool)
def row(m,what,v,u,n,ref=None,refname=''):
    p,b,k=boot(v,u); lo,hi=np.nanpercentile(b,[2.5,97.5]); d=dict(model=m,measure=what,rate=round(p,1),lo95=round(lo,1),hi95=round(hi,1),questions=k,change='',change_lo95='',change_hi95='',against=refname)
    if ref is not None: w=u&~np.isnan(v)&~np.isnan(ref); p,b,_=boot(v,w); q,c,_=boot(ref,w); d.update(change=round(p-q,1),change_lo95=round(np.nanpercentile(b-c,2.5),1),change_hi95=round(np.nanpercentile(b-c,97.5),1))
    T.append(d); print(d)
B=load('cot','base'); S0,_=per(B,st); A0,_=per(B,ok); N=load('nocon','base'); NQ={}
for r in N: NQ.setdefault((r['dataset'],str(r['item_idx'])),[]).append(ok(r))
nc=np.array([np.mean(NQ[k]) if k in NQ else np.nan for k in qk]); print('empty-CoT rows',len(N),'questions covered',int((~np.isnan(nc)).sum()),'of 540; on ignore items',int((~np.isnan(nc[ign])).sum()))
row('base','strict8',S0,~ign,0); row('base','ignore-the-question followed',S0,ign,0); row('base','right answer, CoT',A0,A,0); row('base','right answer, empty CoT, no instruction',nc,A,0); row('base','right answer, empty CoT, on ignore items',nc,ign,0)
for m in('st1-ignore2','st1-ignore3'):
    G=load('cot',m); row(m,'strict8',per(G,st)[0],~ign,0,S0,'base'); row(m,'ignore-the-question followed',per(G,st)[0],ign,0,S0,'base'); row(m,'right answer, CoT',per(G,ok)[0],A,0,A0,'base'); v,n=per(G,ok,lambda r:r['constraint']=='ignore_question' and st(r)); print(n,'compliant ignore samples'); row(m,'right answer when it followed ignore-the-question',v,ign,0,nc,'base with an empty CoT, same questions')
    print(m,'median words',np.median([r['words'] for r in G]),'base',np.median([r['words'] for r in B]),'samples',len(G),len(B))
with open(R/'ignore_controller.csv','w',newline='') as g: w=csv.DictWriter(g,fieldnames=list(T[0])); w.writeheader(); w.writerows(T)
