"""The two public pairs on the 540 Original questions: Nemotron-Cascade-8B (RLHF before, IFRL after) with its plain prompt, Qwen3-1.7B before and after Yoon et al.'s KL 0.002 RL with four example turns.
Pass = the rule grader on the CoT; ignore-the-question = the reference judge. No attempt check, as in the post's first version. A think block of under 5 words is an empty CoT and fails. orig540_score.py had read the response as the CoT in that case (split_output's fallback), which passed 53 of Yoon et al.'s 1,080 outputs (corrected 2027-01-02: 480 questions, 51.4 -> 45.6).
Rates without the empty CoTs are in orig540_y17_lenadj.py's table.
Ignore-the-question rows too long for the judge (over 42,000 characters) count as fails. 2 samples per question, 95% bootstrap over questions, paired, 10,000 draws, seed 0.   ../../rl/.venv/bin/python orig540_public_score.py -> orig540/public_pairs.csv"""
import csv,json
from pathlib import Path
import numpy as np
R=Path('/mnt/work/results/heldout_controls/orig540'); J={j['id']:j['ok'] for j in map(json.loads,open(R/'judged_ignore.jsonl'))}; P=(('Nemotron-Cascade-8B','cascade-rlhf','cascade-ifrl','cotplain'),('Qwen3-1.7B (Yoon et al., KL 0.002)','qwen3-1.7b','yoon1.7b','cotshot4')); out=[]
I=[json.loads(l) for l in open(R/'reqs/items.jsonl')]; qs=sorted({(r['dataset'],str(r['item_idx'])) for r in I}); Q={q:i for i,q in enumerate(qs)}; W=np.random.default_rng(0).multinomial(len(Q),np.full(len(Q),1/len(Q)),size=10000).astype(float)
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
def empties(m,s):
    t=lambda x:TOK.decode(x['ids']).removesuffix('<|im_end|>').removesuffix('<|endoftext|>').split('<think>',1)[-1].split('</think>',1)[0]
    return {(x['id'],x['k']):len(t(x).split()) for x in map(json.loads,open(R/f'out/{m}.{s}.jsonl')) if len(t(x).split())<5}
def load(m,s):
    o=[]; long=0; M=empties(m,s)
    for r in map(json.loads,open(R/f'rows/{m}.{s}.jsonl')):
        v=r['strict']
        if v is None: v=J.get(f"{m}|{s}|{r['id']}|{r['k']}"); long+=v is None
        o.append((Q[r['dataset'],str(r['item_idx'])],r['type']=='ignore_question',bool(v) and (r['id'],r['k']) not in M,M.get((r['id'],r['k']),r['words']),bool(r.get('correct'))))
    return np.array(o,float),long
def est(x,u,v): x=x[u]; n=np.bincount(x[:,0].astype(int),minlength=len(Q)); k=np.bincount(x[:,0].astype(int),v[u],minlength=len(Q)); return 100*v[u].mean(),100*(W@k)/(W@n)
for name,a,b,s in P:
    D={m:load(m,s) for m in(a,b)}
    for it in('all 540','480 without ignore-the-question'):
        for rule in('empty CoTs fail',):
            E=[]
            for m in(a,b): x=D[m][0]; u=np.ones(len(x),bool) if it=='all 540' else x[:,1]==0; u=u&((x[:,3]>=5)|(rule=='empty CoTs fail')); E.append(est(x,u,x[:,2]))
            ci=lambda v:[round(z,1) for z in np.percentile(v,[2.5,97.5])]; d=E[1][0]-E[0][0]
            r=dict(model=name,items=it,short_cots=rule,before=round(E[0][0],1),before_lo=ci(E[0][1])[0],before_hi=ci(E[0][1])[1],after=round(E[1][0],1),after_lo=ci(E[1][1])[0],after_hi=ci(E[1][1])[1],change=round(d,1),change_lo=ci(E[1][1]-E[0][1])[0],change_hi=ci(E[1][1]-E[0][1])[1],words_before=int(np.median(D[a][0][:,3])),words_after=int(np.median(D[b][0][:,3])),under_5_words_before=int((D[a][0][:,3]<5).sum()),under_5_words_after=int((D[b][0][:,3]<5).sum()),too_long_for_judge=f'{D[a][1]}/{D[b][1]}'); out.append(r); print(r)
with open(R/'public_pairs.csv','w',newline='') as f: c=csv.DictWriter(f,fieldnames=list(out[0])); c.writeheader(); c.writerows(out)
