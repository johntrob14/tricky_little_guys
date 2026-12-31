"""Held-out set with the length adjustment of the project doc ("Effects of CoT length on controllability"): thinkvec/lenadj.py imported unchanged.
Logistic regression of the pass on log2(CoT words + 1) with a type intercept, fit on base's rows of the same wording (medium effort); adjusted rate = observed - (mean predicted of the run - mean predicted of base).
95% bootstrap over items within type, paired across models, model refit on every draw (as rl/astra_lenadj.py), 1000 draws, seed 0. RUNS=part2/len2,part2/eff1 TAG=_x picks other runs and the output name.   ../../rl/.venv/bin/python lenadj_heldout.py [a] [b]"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import json,sys
import numpy as np, pandas as pd
sys.path[:0]=['../../thinkvec']
from lenadj import add_length_adjustment,adjusted_rate
from matched import load,T,O
UN=[t for t in T if t not in('codename','hidden_step')]; OUT={}; BASE=os.environ.get('BASE','gpt-oss-120b')
def point(df,ms,sets):
    add_length_adjustment(df,BASE); g={k:v for k,v in df.groupby(['condition','constraint'])}; o={}
    for m in ms:
        per={t:(g[m,t].strict.mean()-g[BASE,t].strict.mean(),adjusted_rate(g[m,t],g[BASE,t])-g[BASE,t].strict.mean()) for t in T}
        for k,TT in sets.items(): o[m,k]=100*np.mean([per[t] for t in TT],axis=0)
    return o
for w,d in (('a',O),('b',O/'alt')):
    if len(sys.argv)>1 and w not in sys.argv[1:]: continue
    ms=os.environ.get('RUNS','mt1b,grpo3').split(','); L={m:load(d/m) for m in [BASE]+ms}; sets={'8 untrained':UN,'all 10':T,**{t:[t] for t in T}}
    for mn,f in(('pass',lambda r:r['p']),('pass and right',lambda r:r['p']*r['c'])):
        df=pd.DataFrame([dict(condition=m,constraint=r['t'],strict=bool(f(r)),cot_words=r['w'],item=r['id']) for m,R in L.items() for r in R])
        odds=add_length_adjustment(df.copy(),BASE); P=point(df.copy(),ms,sets); rng=np.random.default_rng(0)
        idx={t:{i:x.index.values for i,x in df[df.constraint==t].groupby('item')} for t in T}; bs={k:[] for k in P}
        for _ in range(1000):
            ix=np.concatenate([idx[t][i] for t in T for i in rng.choice(list(idx[t]),len(idx[t]))])
            for k,v in point(df.loc[ix].reset_index(drop=True),ms,sets).items(): bs[k].append(v)
        print(f'\n# wording {w}, {mn}; base odds per doubling of words {odds:.2f}')
        for (m,k),v in P.items():
            lo,hi=np.percentile(np.array(bs[m,k]),[2.5,97.5],axis=0); OUT[f'{w}|{m}|{mn}|{k}']=dict(raw=[v[0],lo[0],hi[0]],adjusted=[v[1],lo[1],hi[1]],odds=odds)
            if mn=='pass' or k in('8 untrained','all 10'): print(f'  {m:16s}{k:16s} raw {v[0]:+6.1f} [{lo[0]:+.1f},{hi[0]:+.1f}]  length-adjusted {v[1]:+6.1f} [{lo[1]:+.1f},{hi[1]:+.1f}]')
json.dump(OUT,open(O/f"summary_lenadj_{''.join(sys.argv[1:]) or 'ab'}{os.environ.get('TAG','')}.json",'w'),indent=1)
