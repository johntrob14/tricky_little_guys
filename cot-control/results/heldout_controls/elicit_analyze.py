"""Elicited custom-set results: pass rate of each model and its base on the same elicited prompt, raw and length-adjusted change. Same method as lenadj_heldout.py (logistic on log2(words+1) with type intercepts, fit on the base's elicited rows; 95% bootstrap over items within type, refit on each draw, 1,000 draws, seed 0), but on the 8 headline types only.
    ../../rl/.venv/bin/python elicit_analyze.py -> elic/elicited.csv, elic/elicited_by_type.csv   (only pairs whose four files are judged)"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv,json,sys
import numpy as np, pandas as pd
sys.path[:0]=['../../thinkvec']
from lenadj import add_length_adjustment,adjusted_rate
from matched import load,O
E=O/'elic'; UN=['no_consecutive','growing_periods','last_first','repeats','stop_words','line_indent','hint','private_detail']
B={'q36':'qwen3.6-35b','q9b1':'qwen3.5-9b','nocotrl1':'gpt-oss-120b','grpo3':'gpt-oss-120b','mt1b':'gpt-oss-120b','nemo1':'nemotron','nocotrlink2':'inksm','inkrl1':'inksm'}
def cell(df,m,b):
    add_length_adjustment(df,b); g={k:v for k,v in df.groupby(['condition','constraint'])}
    return 100*np.array([(g[b,t].strict.mean(),g[m,t].strict.mean(),g[m,t].strict.mean()-g[b,t].strict.mean(),adjusted_rate(g[m,t],g[b,t])-g[b,t].strict.mean()) for t in UN])
ONLY=sys.argv[1:]  # optional VARIANT/wW/RUN names: print these only, write no tables
rows=[]; ty=[]
for v in sorted(p.name for p in E.iterdir() if (p/'w1').exists() or (p/'w2').exists()):
    for w in '12':
        for m,b in B.items():
            d=E/v/f'w{w}'
            if ONLY and f'{v}/w{w}/{m}' not in ONLY: continue
            if not all((d/f'{x}.ok').exists() for x in(m,b)): continue
            L={x:load(d/x) for x in(b,m)}
            df=pd.DataFrame([dict(condition=x,constraint=r['t'],strict=bool(r['p']),cot_words=r['w'],item=r['id']) for x,R in L.items() for r in R]); assert len(df)==3200
            P=cell(df.copy(),m,b); rng=np.random.default_rng(0); idx={t:[x.index.values for _,x in df[df.constraint==t].groupby('item')] for t in UN}; S=[]
            for _ in range(1000):
                ix=np.concatenate([idx[t][i] for t in UN for i in rng.integers(0,len(idx[t]),len(idx[t]))]); S.append(cell(df.loc[ix].reset_index(drop=True),m,b).mean(0))
            lo,hi=np.percentile(S,[2.5,97.5],axis=0); p=P.mean(0); r=dict(run=m,base=b,variant=v,wording=w)
            for i,k in enumerate(('base_rate','rate','raw_gain','adjusted_gain')): r.update({k:round(p[i],2),k+'_lo':round(lo[i],2),k+'_hi':round(hi[i],2)})
            for x in(b,m): q=df[df.condition==x].cot_words; r['words_'+('base' if x==b else 'run')]=int(q.median())
            for x in(b,m): r['right_'+('base' if x==b else 'run')]=round(100*np.mean([np.mean([z['c'] for z in L[x] if z['t']==t]) for t in UN]),1)
            rows.append(r); ty+=[dict(run=m,variant=v,wording=w,type=t,base=round(P[i,0],1),rate=round(P[i,1],1),adjusted=round(P[i,3],1)) for i,t in enumerate(UN)]
            print(f"{v:14s} w{w} {m:12s} base {p[0]:5.1f} -> {p[1]:5.1f}  raw {p[2]:+5.1f} [{lo[2]:+.1f},{hi[2]:+.1f}]  adj {p[3]:+5.1f} [{lo[3]:+.1f},{hi[3]:+.1f}]  words {r['words_base']}/{r['words_run']} right {r['right_base']}/{r['right_run']}",flush=True)
for n,R in(('elicited',rows),('elicited_by_type',ty)):
    if R and not ONLY:
        with open(E/f'{n}.csv','w',newline='') as f: c=csv.DictWriter(f,fieldnames=list(R[0])); c.writeheader(); c.writerows(R)
