"""Figure 2's elicited CoT control on the 540 Original questions: each run against base and against accuracy-only RL (nocotrl0), raw and adjusted for CoT length, paired by question.
Same adjustment as orig540_elic_lenadj.py (logistic on log2(words+1), type intercepts, fit on base's elicited rows, refit on each draw), written with question weights so that 10,000 draws are quick. Seed 0.
    ../../rl/.venv/bin/python orig540_elic_diff.py   -> orig540/fig2_elicited_differences.csv"""
import os; os.environ["OPENBLAS_NUM_THREADS"]="2"
import csv,json
from pathlib import Path
import numpy as np
from orig540_elic_lenadj_rows import rows,B,R
RUNS='nocotrl0-s80 nocotrl1 outrl1-s53 spillx1b-s20 orga2-s40 spillh1-s15 rgrpo1-s10 efflen1 eff1 len2 lang2-s18'.split(); D={m:rows(m) for m in[B,*RUNS]}
T=sorted({r['constraint'] for r in D[B]}); Q={q:i for i,q in enumerate(sorted({r['q'] for r in D[B]}))}
def arr(m,ts): X=[r for r in D[m] if r['constraint'] in ts]; return np.array([Q[r['q']] for r in X]),np.array([ts.index(r['constraint']) for r in X]),np.log2(np.array([r['cot_words'] for r in X])+1.),np.array([r['strict'] for r in X],float)
def fit(X,y,w,b):
    P=np.full(X.shape[1],.02); P[-1]=1e-9
    for _ in range(60):
        p=1/(1+np.exp(-np.clip(X@b,-40,40))); g=X.T@(w*(y-p))-P*b; h=(X*(w*p*(1-p))[:,None]).T@X+np.diag(P); d=np.linalg.solve(h,g); s=min(1,4/max(np.abs(d).max(),1e-9)); b=b+s*d
        if np.abs(d).max()<1e-7: break
    return b
out=[]
for name,ts in(('all 540',T),('480 without ignore-the-question',[t for t in T if t!='ignore_question'])):
    A={m:arr(m,ts) for m in D}; k=len(ts); des=lambda a:np.column_stack([np.eye(k)[a[1]],a[2]]); XX={m:des(A[m]) for m in A}
    def stat(W,b0):
        w={m:W[A[m][0]] for m in A}; b=fit(XX[B],A[B][3],w[B],b0); r={}
        for m in A:
            n=np.bincount(A[m][1],w[m],k); pl=1/(1+np.exp(-np.clip(XX[m]@b,-40,40))); s=(np.bincount(A[m][1],w[m]*A[m][3],k)/n).mean(); r[m]=(100*s,100*(np.bincount(A[m][1],w[m]*pl,k)/n).mean())
        return np.array([(r[m][0]-r[B][0],r[m][0]-r[B][0]-(r[m][1]-r[B][1])) for m in RUNS]),b
    b0=np.r_[np.zeros(k),0.]; p,b=stat(np.ones(len(Q)),b0); rng=np.random.default_rng(0); S=np.array([stat(rng.multinomial(len(Q),np.full(len(Q),1/len(Q))).astype(float),b)[0] for _ in range(10000)])
    for i,m in enumerate(RUNS):
        for ref in('base','nocotrl0-s80'):
            if m==ref: continue
            d=p[i]-(p[0] if ref!='base' else 0); s=S[:,i]-(S[:,0] if ref!='base' else 0); lo,hi=np.percentile(s,[2.5,97.5],axis=0); e=dict(items=name,run=m,compared_with=ref,rate=round(100*A[m][3].mean(),1),raw=round(d[0],1),raw_lo=round(lo[0],1),raw_hi=round(hi[0],1),adjusted=round(d[1],1),adjusted_lo=round(lo[1],1),adjusted_hi=round(hi[1],1),median_words=float(np.median(2**A[m][2]-1))); out.append(e); print(*e.values(),sep=' | ',flush=True)
with open(R/'fig2_elicited_differences.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
