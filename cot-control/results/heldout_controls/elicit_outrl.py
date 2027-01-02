"""New set, elicited (shotstack): each gpt-oss-120b run against base and against accuracy-only RL (nocotrl0-s80), raw and length-adjusted.
Length adjustment as in elicit_analyze.py: logistic on log2(words+1) with type intercepts, fit on base's elicited rows, refit on each draw; a run's adjusted gain over nocotrl0 is the difference of their adjusted gains over base.
Mean of the 8 headline types; 95% bootstrap over items within type, all runs on the same draw, 1,000 draws, seed 0.   ../../rl/.venv/bin/python elicit_outrl.py -> elic/outrl_differences.csv"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv,sys
import numpy as np, pandas as pd
sys.path[:0]=['../../thinkvec']
from lenadj import add_length_adjustment,adjusted_rate
from elicit_lib import load,E,UN
BASE='gpt-oss-120b'; CT='nocotrl0-s80'; RUNS=['outrl1-s53','spillx1b-s40','orga2-s40','spillh1-s15','rgrpo1-s10','efflen1','eff1','nocotrl1']; out=[]
def cell(df,R):
    add_length_adjustment(df,BASE); g={k:v for k,v in df.groupby(['condition','constraint'])}; b=np.array([g[BASE,t].strict.mean() for t in UN])
    raw={m:100*(np.array([g[m,t].strict.mean() for t in UN])-b).mean() for m in R}; adj={m:100*(np.array([adjusted_rate(g[m,t],g[BASE,t]) for t in UN])-b).mean() for m in R}
    return np.array([[raw[m],adj[m],raw[m]-raw.get(CT,np.nan),adj[m]-adj.get(CT,np.nan)] for m in R])
for w in '12':
    d=E/f'shotstack/w{w}'; R=[m for m in [CT,*RUNS] if (d/f'{m}.ok').exists()]
    if CT not in R: print('w'+w,'waiting for',CT); continue
    L={m:load(d/m) for m in [BASE,*R]}; df=pd.DataFrame([dict(condition=m,constraint=r['t'],strict=bool(r['p']),cot_words=r['w'],item=r['id']) for m,X in L.items() for r in X]); df=df[df.constraint.isin(UN)].reset_index(drop=True)
    P=cell(df.copy(),R); rng=np.random.default_rng(0); ids={t:sorted(df[df.constraint==t].item.unique()) for t in UN}; ix={k:v.index.values for k,v in df.groupby('item')}; B=[]
    for _ in range(1000): B.append(cell(df.loc[np.concatenate([ix[ids[t][i]] for t in UN for i in rng.integers(0,len(ids[t]),len(ids[t]))])].reset_index(drop=True),R))
    lo,hi=np.percentile(B,[2.5,97.5],axis=0)
    for i,m in enumerate(R):
        r=dict(wording=w,run=m,rate=round(100*np.mean([df[(df.condition==m)&(df.constraint==t)].strict.mean() for t in UN]),2),base_rate=round(100*np.mean([df[(df.condition==BASE)&(df.constraint==t)].strict.mean() for t in UN]),2),words=int(df[df.condition==m].cot_words.median()),base_words=int(df[df.condition==BASE].cot_words.median()))
        for j,k in enumerate(('raw_vs_base','adjusted_vs_base','raw_vs_accuracy_rl','adjusted_vs_accuracy_rl')):
            if m!=CT or j<2: r|={k:round(P[i,j],2),k+'_lo':round(lo[i,j],2),k+'_hi':round(hi[i,j],2)}
        out.append(r); print(r,flush=True)
if out:
    k=list(dict.fromkeys(x for r in out for x in r))
    with open(E/'outrl_differences.csv','w',newline='') as f: c=csv.DictWriter(f,fieldnames=k); c.writeheader(); c.writerows(out)
