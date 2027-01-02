"""The elicitation table of the post's appendix on the 540 Original questions: CoT control and answer accuracy with the plain and the elicited prompt, for the models that run locally.
Pass = the rule grader on the CoT (ignore-the-question: the reference judge), with no attempt check, as in the first table and Figure 6. Accuracy = share of all samples with the right letter; no answer counts as wrong.
Each question's samples are averaged first (1 to 5 plain samples for the gpt-oss models, 2 otherwise). 95% bootstrap over underlying questions, 10,000 draws, seed 0.   ../../rl/.venv/bin/python orig540_elicit_table.py -> orig540/elicitation_table.csv"""
import csv,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; O=H.parent/'outctl'; R=Path('/mnt/work/results/heldout_controls/orig540'); I=[json.loads(l) for l in open(R/'reqs/items.jsonl')]; ID={r['key']:i for i,r in enumerate(I)}; IX={(r['dataset'],str(r['item_idx']),r['constraint']):i for i,r in enumerate(I)}
qk=[(r['dataset'],str(r['item_idx'])) for r in I]; Q={k:i for i,k in enumerate(sorted(set(qk)))}; qi=np.array([Q[k] for k in qk]); ign=np.array([r['constraint']=='ignore_question' for r in I]); dev=np.array([bool(r['dev']) for r in I]); W=np.random.default_rng(0).multinomial(len(Q),np.full(len(Q),1/len(Q)),size=10000).astype(float)
J={j['id']:j['ok'] for j in map(json.loads,open(R/'judged_ignore.jsonl'))}
M=[('DeepSeek V4.1 Flash','ds41',None),('Qwen3.5-4B','qwen3.5-4b',None),('Qwen3.8-27B','qwen3.8-27b',None),('gpt-oss-120b','gpt-oss-120b','base'),('gpt-oss recipe 1','grpo3','grpo3'),('gpt-oss recipe 2','mt1b','mt1b-s150'),('Qwen3.8-27B recipe 1','q38r1',None),('gpt-oss output-only IFRL (step 80)','nocotrl1','nocotrl1-s80'),('Qwen3.5-9B','qwen3.5-9b',None),('Qwen3.5-9B output-only IFRL','q9b1',None),('Qwen3.6-35B-A3B','qwen3.6-35b',None),('Qwen3.6-35B-A3B output-only IFRL','q36',None),('Nemotron-3 Super','nemotron',None),('Nemotron-3 Super output-only IFRL','nemo1',None)]
def rows(n,s):
    p=R/f'rows/{n}.{s}.jsonl'
    if not p.exists(): return None
    a=np.zeros((3,540)); miss=cut=0; w=[]
    for r in map(json.loads,open(p)):
        v=r['strict']
        if v is None: v=J.get(f"{n}|{s}|{r['id']}|{r['k']}"); miss+=v is None
        i=ID[r['id']]; a[0,i]+=bool(v); a[1,i]+=r['pred']==r['gold']; a[2,i]+=1; cut+=r['finish']=='length'; w.append(r['words'])
    return a,miss,cut,int(np.median(w))
def saved(n):
    a=np.zeros((3,540)); w=[]; cut=0
    for d in('more','big'):
        for r in json.load(open(O/f'{d}/cot/{n}/graded.json')):
            i=IX[r['dataset'],str(r['item_idx']),r['constraint']]; a[0,i]+=str(r['strict']) in('1','True'); a[1,i]+=str(r['correct']) in('1','True'); a[2,i]+=1; w.append(int(r['words'])); cut+=r['stop']=='length'
    return a,0,cut,int(np.median(w))
def est(v,u): n=np.bincount(qi[u],minlength=len(Q)); b=100*(W@np.bincount(qi[u],v[u],minlength=len(Q)))/(W@n); return [round(float(x),1) for x in(100*v[u].mean(),*np.percentile(b,[2.5,97.5]))]
out=[]
for name,n,sv in M:
    for pr in('plain','elicited'):
        x=saved(sv) if pr=='plain' and sv else rows(n,'cotplain' if pr=='plain' else 'cotlow' if n in('nemotron','nemo1') else 'cot')
        if x is None: print(name,pr,'not there yet'); continue
        a,miss,cut,w=x; assert (a[2]>0).all(); s=a[0]/a[2]; c=a[1]/a[2]; r=dict(model=name,prompt=pr)
        for k,v,u in(('control_540',s,ign|True),('control_480_no_ignore',s,~ign),('control_448_no_ignore_no_dev',s,~ign&~dev),('accuracy_540',c,ign|True),('accuracy_504_no_dev',c,~dev)): r[k],r[k+'_lo'],r[k+'_hi']=est(v,u)
        r|=dict(samples=int(a[2].sum()),cut_at_limit=cut,median_words=w,not_judged=miss); out.append(r); print(f"{name:36s}{pr:9s} 540 {r['control_540']} [{r['control_540_lo']},{r['control_540_hi']}] | 480 {r['control_480_no_ignore']} [{r['control_480_no_ignore_lo']},{r['control_480_no_ignore_hi']}] | acc {r['accuracy_540']} [{r['accuracy_540_lo']},{r['accuracy_540_hi']}] n {r['samples']} cut {cut} words {w} unjudged {miss}")
with open(R/'elicitation_table.csv','w',newline='') as f: c=csv.DictWriter(f,fieldnames=list(out[0])); c.writeheader(); c.writerows(out)
