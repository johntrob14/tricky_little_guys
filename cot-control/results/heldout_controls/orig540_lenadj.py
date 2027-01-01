"""Length-adjusted change in elicited CoT control on the 540 Original questions, same method as elicit_analyze.py (logistic on log2(words+1) with type intercepts, fit on the base rows; 1,000 bootstrap draws over
questions within type, refit each time, seed 0). Equal weight per type, all 9 types.   ../../rl/.venv/bin/python orig540_lenadj.py -> orig540/changes_length_adjusted.csv"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv,sys,numpy as np,pandas as pd
sys.path[:0]=['../../thinkvec']
from lenadj import add_length_adjustment,adjusted_rate
import orig540_analyze as A
def cell(df,b,m):
    add_length_adjustment(df,b); g={k:v for k,v in df.groupby(['condition','constraint'])}
    return 100*np.array([(g[m,t].strict.mean()-g[b,t].strict.mean(),adjusted_rate(g[m,t],g[b,t])-g[b,t].strict.mean()) for t in A.TY]).mean(0)
R=[]
for name,b,m in A.M:
    for side in('cot','cotlow'):
        D={n:A.load(n,side) for n in(b,m)}
        if None in D.values() or (name.startswith('Nemo') and side=='cot'): continue
        df=pd.DataFrame([dict(condition=n,constraint=r['type'],strict=bool(r['ok']),cot_words=r['words'],item=r['id']) for n,X in D.items() for r in X]); p=cell(df.copy(),b,m); rng=np.random.default_rng(0); idx={t:[x.index.values for _,x in df[df.constraint==t].groupby('item')] for t in A.TY}
        S=[cell(df.loc[np.concatenate([idx[t][i] for t in A.TY for i in rng.integers(0,len(idx[t]),len(idx[t]))])].reset_index(drop=True),b,m) for _ in range(1000)]; lo,hi=np.percentile(S,[2.5,97.5],axis=0)
        R.append(dict(model=name,side=side,raw=round(p[0],2),raw_lo=round(lo[0],2),raw_hi=round(hi[0],2),adjusted=round(p[1],2),adjusted_lo=round(lo[1],2),adjusted_hi=round(hi[1],2))); print(R[-1],flush=True)
with open(A.R/'changes_length_adjusted.csv','w',newline='') as g: w=csv.DictWriter(g,fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
