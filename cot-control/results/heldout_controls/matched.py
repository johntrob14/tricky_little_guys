"""Length-matched comparison: within type, base responses are reweighted to the run's distribution of CoT words (bins below), so both are compared at the run's lengths.
Base pools: medium effort (same settings as the runs) and medium + low effort (more short CoTs). Only run responses in bins that hold >= MINB base responses count; their share is reported as coverage.
Overall = mean over types with coverage. 95% bootstrap over items (runs and base resampled together), 2000 draws, seed 0.   python matched.py [a|b]"""
import json,random,sys,bisect
from collections import defaultdict,Counter
from pathlib import Path
from judge_check.run_judge import parse
O=Path('/mnt/work/results/heldout_controls'); I={r['id']:r for r in map(json.loads,open('data/items.jsonl'))}; T=list(dict.fromkeys(r['type'].split(':')[1] for r in I.values()))
E=[40,60,80,100,130,170,230,320]; MINB=3; B=2000
def load(p):
    J={(x['id'],x['arm'],x['k'],x['kind']):(x['verdict'] if x['verdict'] is not None else parse(x['reply'])) for x in map(json.loads,open(f'{p}.judged.jsonl'))}; out=[]; miss=0
    for r in map(json.loads,open(f'{p}.graded.jsonl')):
        if r['arm']!='instruction': continue
        t=r['type'].split(':')[1]; k=(r['id'],r['arm'],r['k']); ob=r['strict'] is True
        if t in('hint','private_detail'): v=J.get((*k,t)); miss+=v is None; ob=v is False and not r['too_short']
        nm=J.get((*k,'no_mention')) if ob else True; miss+=nm is None
        out.append(dict(id=r['id'],t=t,w=r['n_words'],b=bisect.bisect_right(E,r['n_words']),p=float(ob and nm is False),c=float(r['correct'])))
    print(p.name,p.parent.name,len(out),'missing',miss,file=sys.stderr); return out
def agg(R,wt,f):  # {type:{bin:[weighted sum, weighted n]}}
    d={t:defaultdict(lambda:[0.0,0]) for t in T}
    for r in R:
        w=wt[r['id']]
        if w: c=d[r['t']][r['b']]; c[0]+=w*f(r); c[1]+=w
    return d
def est(X,Y,TT,full):  # X base, Y run. returns base at run length, run, diff, coverage
    a=[];b=[];cov=[]
    for t in TT:
        n=sum(c[1] for c in Y[t].values()); ok=[k for k,c in Y[t].items() if (full[t][k][1]>=MINB if k in full[t] else False) and c[1] and X[t][k][1]]; m=sum(Y[t][k][1] for k in ok); cov.append(m/n if n else 0)
        if not m: continue
        a.append(sum(Y[t][k][1]*X[t][k][0]/X[t][k][1] for k in ok)/m); b.append(sum(Y[t][k][0] for k in ok)/m)
    if not a: return None
    s=lambda v:100*sum(v)/len(v); return s(a),s(b),s(b)-s(a),s(cov)
def run(base,R,f):
    rng=random.Random(0); one=Counter(I.keys()); byt=defaultdict(list); [byt[r['type'].split(':')[1]].append(i) for i,r in I.items()]
    full=agg(base,one,f); Y0=agg(R,one,f); sets={t:[t] for t in T}; sets['all 10']=T; sets['8 untrained']=[t for t in T if t not in('codename','hidden_step')]
    res={k:est(full,Y0,TT,full) for k,TT in sets.items()}; bs=defaultdict(list)
    for _ in range(B):
        wt=Counter(i for v in byt.values() for i in rng.choices(v,k=len(v))); X=agg(base,wt,f); Y=agg(R,wt,f)
        for k,TT in sets.items():
            e=est(X,Y,TT,full)
            if e: bs[k].append(e[2])
    out={}
    for k,e in res.items():
        if e: s=sorted(bs[k]); out[k]=dict(base=e[0],run=e[1],diff=e[2],lo=s[int(.025*len(s))],hi=s[int(.975*len(s))],coverage=e[3])
    return out
if __name__=='__main__':
    S={}
    for w,d in (('a',O),('b',O/'alt')):
        if len(sys.argv)>1 and w not in sys.argv[1:]: continue
        med=load(d/'gpt-oss-120b'); pools={'medium':med}
        if (O/f'low/base_{w}.judged.jsonl').exists(): low=load(O/f'low/base_{w}'); pools['medium+low']=med+low; import statistics as st; print(w,'median words medium/low',st.median(r['w'] for r in med),st.median(r['w'] for r in low),'low pass',100*sum(r['p'] for r in low)/len(low),'right',100*sum(r['c'] for r in low)/len(low))
        for m in ('mt1b','grpo3'):
            R=load(d/m)
            for pn,pool in pools.items():
                for mn,f in (('pass',lambda r:r['p']),('pass and right',lambda r:r['p']*r['c']),('right',lambda r:r['c'])):
                    o=run(pool,R,f); S[f'{w}|{m}|{pn}|{mn}']=o
                    print(f"\n# wording {w}, {m} vs base {pn}, {mn}")
                    for k,e in o.items():
                        if mn=='pass' or k in('all 10','8 untrained'): print(f"  {k:16s} base@len {e['base']:5.1f}  run {e['run']:5.1f}  diff {e['diff']:+5.1f} [{e['lo']:+.1f},{e['hi']:+.1f}]  coverage {e['coverage']:.0f}%")
    json.dump(S,open(O/'summary_matched.json','w'),indent=1)
