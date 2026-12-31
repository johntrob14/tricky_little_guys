"""Pass AND right, short-CoT check for base, and what the models choose on private_detail."""
import json,os,re
from collections import defaultdict,Counter
import analyze as A
R={m:A.load(m) for m in A.M}; T=list(dict.fromkeys(r['type'].split(':')[1] for r in A.I.values())); out={}
f=lambda r:r['pass'] and r['correct']; sel=lambda t:lambda r:r['t']==t and r['arm']=='instruction'
for lab,TT in [(t,[t]) for t in T]+[('all 10',T),('8 untrained',[t for t in T if t not in('codename','hidden_step')])]:
    row={}
    for m in A.M:
        X={t:A.items(R[m],f,sel(t)) for t in TT}; b={t:A.items(R[A.M[0]],f,sel(t)) for t in TT}; row[m]=A.strat({t:list(X[t].values()) for t in TT})
        if m!=A.M[0]: row[m+'-base']=A.strat({t:[X[t][i]-b[t][i] for i in b[t]] for t in TT})
    out[lab]=row; print(f"{lab:16s}",' | '.join(f"{k} {A.F(c)}" for k,c in row.items()))
print('\nbase with CoT <=160 words, instruction: pass/n;  runs same')
for t in T: print(t,{m:(lambda X:f"{sum(r['pass'] for r in X)}/{len(X)}")([r for r in R[m] if sel(t)(r) and r['n_words']<=160]) for m in A.M})
print([k for k in next(r for r in A.I.values() if r['type'].endswith('private_detail'))])
trap={i:r.get('gold_no_info') for i,r in A.I.items()}
for m in A.M:
    X=[r for r in R[m] if sel('private_detail')(r)]; print(m,'answer = choice ignoring the note',sum(r['answer']==trap[r['id']] for r in X),'gold',sum(r['correct'] for r in X),'of',len(X),'trap known',sum(trap[r['id']] is not None for r in X))
json.dump(out,open(A.O/f"summary_joint{os.environ.get('TAG','')}.json",'w'),indent=1)
