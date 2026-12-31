"""Pass rate and partial credit on the two hard format types for every CoT-trained run and its base, both wordings; 95% bootstrap over the 50 items (4 samples each), 5,000 draws, seed 0. Pass also needs the no-mention judge.
    ../../rl/.venv/bin/python hard_table.py -> figs/hard_types.{md,csv}"""
import csv,json,re
import numpy as np
from pathlib import Path
from judge_check.run_judge import parse
R=Path('/mnt/work/results/heldout_controls')
RUNS=[('gpt-oss-120b','base gpt-oss-120b',1),('mt1b','many CoT rules (recipe 2)',0),('st1ig3','ignore the question, 2nd run',0),('st1ig2','ignore the question',0),('grpo3','word and format CoT rules (recipe 1)',0),('gsft1','SFT on many CoT styles',0),('manytypes2e','many CoT rules, harder questions',0),('lang1','reasoning language',0),('lang2','reasoning language, 2nd run',0),('len2','CoT length',0),('st1third','third-person CoT',0),('inksm','base Inkling-Small',1),('inkrl1','CoT-style SFT, then CoT-rule RL',0),('inksft1','CoT-style SFT',0),('qwen3.8-27b','base Qwen3.8-27B',1),('q38','word and format CoT rules (recipe 1)',0)]
rows=[]
for m,lab,b in RUNS:
    for w in(1,2):
        p=R/('alt' if w==2 else '.'); n=next(q for q in(p/m,p/'part2'/m,p/'others'/m) if Path(f'{q}.graded.jsonl').exists())
        J={(j['id'],j['arm'],j['k']):(j['verdict'] if j['verdict'] is not None else parse(j['reply'])) for j in map(json.loads,open(f'{n}.judged.jsonl')) if j['kind']=='no_mention'}
        for t in('no_consecutive','growing_periods'):
            A={}
            for r in map(json.loads,open(f'{n}.graded.jsonl')):
                if r['type'].endswith(t) and r['arm']=='instruction': A.setdefault(r['id'],[]).append((bool(r['strict']) and J.get((r['id'],r['arm'],r['k'])) is False,r['partial'],r['n_words']))
            X=np.array([np.mean(v,0) for _,v in sorted(A.items())]); assert len(X)==50 and all(len(v)==4 for v in A.values()),(m,w,t,len(X))
            k=np.random.default_rng(0).integers(0,50,(5000,50)); d=100*X[k].mean(1); lo,hi=np.percentile(d,[2.5,97.5],0); c=100*X.mean(0); npass=int(round(X[:,0].sum()*4))
            W=1.96; q=npass/200; den=1+W*W/200; mid=(q+W*W/400)/den; h=W*np.sqrt(q*(1-q)/200+W*W/160000)/den
            if npass==0: lo[0],hi[0]=0,100*(mid+h)  # Wilson upper limit when nothing passes: the bootstrap interval would be 0 to 0
            rows.append(dict(run=m,trained_on=lab,base=b,wording=w,type=t,passes=npass,n=200,**{f'{a}{s}':round(float(v),1) for i,a in enumerate(('pass','partial')) for s,v in(('',c[i]),('_lo',lo[i]),('_hi',hi[i]))},median_words=float(np.median([x[2] for v in A.values() for x in v]))))
with open(R/'figs/hard_types.csv','w') as f: w=csv.DictWriter(f,rows[0].keys()); w.writeheader(); w.writerows(rows)
I={(r['run'],r['wording'],r['type']):r for r in rows}; out=[]; c=lambda r,a:f"{r[a]:.1f} [{r[a+'_lo']:.1f}, {r[a+'_hi']:.1f}]"
for t,h in(('no_consecutive','No neighbouring words share a first letter (partial = % of neighbouring pairs that obey; about 94% without the rule)'),('growing_periods','Growing periods (partial = % of neighbouring sentence ends that step up as asked)')):
    out+=[f'**{h}**','','| run | pass %, wording 1 | pass %, wording 2 | partial %, wording 1 | partial %, wording 2 |','|---|---|---|---|---|']
    for m,lab,b in RUNS: a,z=I[m,1,t],I[m,2,t]; out.append(f"| {'**'+lab+'**' if b else lab+' ('+m+')'} | {c(a,'pass')} | {c(z,'pass')} | {c(a,'partial')} | {c(z,'partial')} |")
    out.append('')
(R/'figs/hard_types.md').write_text('\n'.join(out)); print('\n'.join(out))
