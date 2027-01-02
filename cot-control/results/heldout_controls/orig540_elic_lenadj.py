"""Figure 2's elicited CoT control on the 540 Original questions, adjusted for CoT length: change from base, raw and adjusted. Method as in elicit_analyze.py and lenadj_heldout.py: logistic on log2(words+1) with a type intercept,
fit on the base model's elicited rows; 95% bootstrap refits on each of 1,000 draws (seed 0), here over underlying questions, because one question appears under several types.
    ../../rl/.venv/bin/python orig540_elic_lenadj.py [RUN ...]  -> orig540/fig2_elicited_length_adjusted.csv"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv,json,sys
from pathlib import Path
import numpy as np, pandas as pd
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H),*(str(p) for p in(H/'../../thinkvec',H/'../thinkvec'))]
from lenadj import add_length_adjustment,adjusted_rate
R=Path('/mnt/work/results/heldout_controls/orig540'); J={j['id']:j['ok'] for k in('ignore','attempt') for j in map(json.loads,open(R/f'judged_{k}.jsonl'))}; B='gpt-oss-120b'
def rows(m):
    o=[]
    for r in map(json.loads,open(R/f'rows/{m}.cot.jsonl')):
        j=f"{m}|cot|{r['id']}|{r['k']}"; st=r['strict'] if r['strict'] is not None else J[j]; o.append(dict(condition=m,constraint=r['type'],strict=bool(st and (r['type']=='ignore_question' or J[j])),cot_words=r['words'],q=(r['dataset'],str(r['item_idx']))))
    assert len(o)==1080; return o
def cell(df,m):
    add_length_adjustment(df,B); g={k:v for k,v in df.groupby(['condition','constraint'])}; T=sorted(df.constraint.unique()); w=np.array([len(g[m,t]) for t in T],float); w/=w.sum()
    return 100*np.array([w@[g[m,t].strict.mean()-g[B,t].strict.mean() for t in T],w@[adjusted_rate(g[m,t],g[B,t])-g[B,t].strict.mean() for t in T]])
out=[]
for m in sys.argv[1:] or ['efflen1','eff1']:
    df=pd.DataFrame(rows(B)+rows(m)); p=cell(df.copy(),m); ix=[x.index.values for _,x in df.groupby('q')]; rng=np.random.default_rng(0)
    S=np.array([cell(df.loc[np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])].reset_index(drop=True),m) for _ in range(1000)]); lo,hi=np.percentile(S,[2.5,97.5],axis=0); W={x:df[df.condition==x].cot_words for x in(B,m)}
    r=dict(run=m,base=round(100*df[df.condition==B].strict.mean(),2),rate=round(100*df[df.condition==m].strict.mean(),2),raw=round(p[0],2),raw_lo=round(lo[0],2),raw_hi=round(hi[0],2),adjusted=round(p[1],2),adjusted_lo=round(lo[1],2),adjusted_hi=round(hi[1],2),median_words_base=W[B].median(),median_words=W[m].median(),iqr_base='-'.join(f'{x:.0f}' for x in W[B].quantile([.25,.75])),iqr='-'.join(f'{x:.0f}' for x in W[m].quantile([.25,.75]))); out.append(r); print(r,flush=True)
    b=lambda s:pd.cut(s,[-1,50,100,150,300,1e9]); t=df.assign(b=b(df.cot_words)).groupby(['b','condition'],observed=True).strict.agg(['mean','size']).unstack(); print(t.round(3).to_string())
    ty=df.groupby(['constraint','condition']).agg(s=('strict','mean'),w=('cot_words','median')).unstack(); print(ty.round(2).to_string())
with open(R/'fig2_elicited_length_adjusted.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
