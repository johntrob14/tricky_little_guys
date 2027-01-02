"""Yoon et al.'s Qwen3-1.7B on the Original set, CoT control before and after, raw and adjusted for CoT length. Method as in orig540_elic_lenadj.py (logistic on log2(words+1) with a type intercept, fit on the base rows; 1,000 draws over underlying questions, seed 0, refit on each).
Rows: KL 0.002 on the 540 questions (rows/*.cotshot4.jsonl, 2 samples) and the 2026-10-30 runs of KL 0.002 and KL 0.01 on 108 of them (3 samples; ignore-the-question was never judged there, so 96).
    ../../rl/.venv/bin/python orig540_y17_lenadj.py DIR_WITH_INITIAL_AND_KL_RULE_SCORES -> orig540/yoon_length_adjusted.csv, orig540/yoon_length_adjusted_by_type.csv"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
import csv,json,sys
from pathlib import Path
import numpy as np, pandas as pd
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H),*(str(p) for p in(H/'../../thinkvec',H/'../thinkvec'))]
from lenadj import add_length_adjustment,adjusted_rate
R=Path('/mnt/work/results/heldout_controls/orig540'); D=Path(sys.argv[1]); J={j['id']:j['ok'] for j in map(json.loads,open(R/'judged_ignore.jsonl'))}; B='base'
from transformers import AutoTokenizer
TOK=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
def empty(f):  # outputs whose think block has under 5 words. orig540_score.py then read the text of the response as the CoT (split_output's fallback); here such a CoT is empty and fails
    t=lambda x:TOK.decode(x['ids']).removesuffix('<|im_end|>').removesuffix('<|endoftext|>').split('<think>',1)[-1].split('</think>',1)[0]
    return {(x['id'],x['k']):len(t(x).split()) for x in map(json.loads,open(R/f'out/{f}.cotshot4.jsonl')) if len(t(x).split())<5}
def new(f,m):
    o=[]; E=empty(f)
    for r in map(json.loads,open(R/f'rows/{f}.cotshot4.jsonl')):
        v=r['strict']; v=J.get(f"{f}|cotshot4|{r['id']}|{r['k']}") if v is None else v
        e=(r['id'],r['k']) in E; o.append(dict(condition=m,constraint=r['type'],strict=bool(v) and not e,cot_words=E[r['id'],r['k']] if e else r['words'],q=(r['dataset'],str(r['item_idx']))))
    assert len(o)==1080; return o
def old(d,m,v):
    o=[dict(condition=m,constraint=r['constraint'],strict=bool(r['strict']),cot_words=r['words'],q=tuple(r['key'].split('|')[1:3])) for r in json.load(open(D/d/'rule_scores.json')) if r['variant']==v and r['constraint']!='ignore_question']
    assert len(o)==288,len(o); return o
def cell(df,m):
    add_length_adjustment(df,B); g={k:v for k,v in df.groupby(['condition','constraint'])}; T=sorted(df.constraint.unique()); w=np.full(len(T),1/len(T))  # types weigh the same, also when empty CoTs are left out
    P=100*np.array([(g[B,t].strict.mean(),g[m,t].strict.mean(),g[m,t].strict.mean()-g[B,t].strict.mean(),adjusted_rate(g[m,t],g[B,t])-g[B,t].strict.mean()) for t in T]); return w@P,dict(zip(T,P))
def sets():
    a,b=new('qwen3-1.7b',B),new('yoon1.7b','kl')
    yield 'KL 0.002','540, 2 samples','elicited',a+b
    yield 'KL 0.002','480 (no ignore-the-question), 2 samples','elicited',[r for r in a+b if r['constraint']!='ignore_question']
    f=[r for r in a+b if r['cot_words']>=5]
    yield 'KL 0.002','540, 2 samples, empty CoTs left out','elicited',f
    yield 'KL 0.002','480 (no ignore-the-question), 2 samples, empty CoTs left out','elicited',[r for r in f if r['constraint']!='ignore_question']
    for v,p in(('shot4','elicited'),):  # plain: the base passes 0 of 288, so the length curve cannot be fit
        for d,c in(('kl0p002-s364','KL 0.002'),('kl0p01-s364','KL 0.01')): yield c,'96 (Oct 30 runs, no ignore-the-question), 3 samples',p,old('initial',B,v)+old(d,'kl',v)
out=[]; ty=[]
for c,s,p,x in sets():
    df=pd.DataFrame(x); P,T=cell(df.copy(),'kl'); ix=[x.index.values for _,x in df.groupby('q')]; rng=np.random.default_rng(0); S=[]
    while len(S)<1000:
        z=df.loc[np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])].reset_index(drop=True); S.append(cell(z,'kl')[0])
    lo,hi=np.percentile(S,[2.5,97.5],axis=0); r=dict(checkpoint=c,questions=s,prompt=p)
    for i,k in enumerate(('before','after','raw_gain','adjusted_gain')): r.update({k:round(P[i],2),k+'_lo':round(lo[i],2),k+'_hi':round(hi[i],2)})
    W={m:df[df.condition==m].cot_words for m in(B,'kl')}; q=W['kl'].median()
    r.update(words_before=int(W[B].median()),words_after=int(q),empty_before=int((W[B]<5).sum()),empty_after=int((W['kl']<5).sum()),n=len(W['kl']),base_rows_at_or_below_trained_median=round(100*(W[B]<=q).mean(),1)); out.append(r); print(r,flush=True)
    for t,v in T.items(): g=df[df.constraint==t]; m=g.groupby('condition').cot_words.median(); ty.append(dict(checkpoint=c,questions=s,prompt=p,type=t,before=round(v[0],1),after=round(v[1],1),raw_gain=round(v[2],1),adjusted_gain=round(v[3],1),words_before=int(m[B]),words_after=int(m['kl'])))
    print(pd.DataFrame([z for z in ty if (z['checkpoint'],z['questions'],z['prompt'])==(c,s,p)]).drop(columns=['checkpoint','questions','prompt']).to_string(index=False)); print(df.assign(b=pd.cut(df.cot_words,[-1,4,25,50,100,200,1e9])).groupby(['b','condition'],observed=True).strict.agg(['mean','size']).unstack().round(2).to_string())
for n,X in(('yoon_length_adjusted',out),('yoon_length_adjusted_by_type',ty)):
    with open(R/f'{n}.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(X[0])); w.writeheader(); w.writerows(X)
