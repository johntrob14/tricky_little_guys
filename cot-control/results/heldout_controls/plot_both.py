"""Both measures side by side for every run on the held-out set: rule followed (pass), and rule followed with a right answer (pass and right). 8 untrained types, both wordings.
Rates are counted here from the graded and judged files (95% bootstrap over items within type, 2,000 draws, seed 0); length-adjusted gains come from the lenadj_heldout.py summaries.
    ../../rl/.venv/bin/python plot_both.py -> figs/{gptoss,families}_both.{png,svg}, figs/both_measures.csv, figs/both_measures_by_type.csv, figs/both_measures.md (all in /mnt/work/results/heldout_controls)"""
import ast,csv,glob,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from judge_check.run_judge import parse
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path('/mnt/work/results/heldout_controls'); H=Path(__file__).parent; HELD=('codename','hidden_step'); MET=('pass','pass and right')
def const(f,n): return next(ast.literal_eval(x.value) for x in ast.parse((H/f).read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id==n)
GD=const('plot_gptoss.py','D'); FD=const('plot_families.py','D')
FB={'q38':'qwen3.8-27b','cascade-ifrl':'cascade-rlhf','q9b1':'qwen3.5-9b','q36':'qwen3.6-35b','nemo1':'nemotron','yoon1.7b':'qwen3-1.7b','inkrl1':'inksm','inksft1':'inksm','nocotrlink2':'inksm','dsrwsft1':'ds41'}
FIX={'cascade-ifrl','cascade-rlhf','nemo1','nemotron','ds41','dsrwsft1'}
def rates(d,m):
    p=R/('alt' if d=='b' else '.'); n=next(q for q in ([p/'fmtfix'/m] if m in FIX else [p/m,p/'part2'/m,p/'others'/m]) if Path(f'{q}.graded.jsonl').exists())
    J=defaultdict(dict); [J[j['id'],j['arm'],j['k']].__setitem__(j['kind'],j['verdict'] if j['verdict'] is not None else parse(j['reply'])) for j in map(json.loads,open(f'{n}.judged.jsonl'))]
    A=defaultdict(lambda:defaultdict(list))
    for r in map(json.loads,open(f'{n}.graded.jsonl')):
        if r['arm']!='instruction': continue
        v=list(J[r['id'],r['arm'],r['k']].values())
        if r['strict'] is None: assert v or r['too_short'],(n,r['id'])
        ok=not r['too_short'] and r['strict'] is not False and all(x is False for x in v); A[r['type'].split(':')[1]][r['id']].append((ok,ok and bool(r['correct'])))
    rng=np.random.default_rng(0); out={}; X={t:np.array([np.mean(x,axis=0) for x in A[t].values()]) for t in A}; assert len(X)==10
    B={t:np.array([x[rng.integers(0,len(x),len(x))].mean(0) for _ in range(2000)]) for t,x in X.items()}
    for t in X: out[t]=[(100*X[t][:,i].mean(),*np.percentile(100*B[t][:,i],[2.5,97.5])) for i in (0,1)]
    U=[t for t in X if t not in HELD]; b=100*np.mean([B[t] for t in U],axis=0); out['8']=[(100*np.mean([X[t][:,i].mean() for t in U]),*np.percentile(b[:,i],[2.5,97.5])) for i in (0,1)]
    return out
G={}  # run -> wording -> measure -> (raw, adjusted)
for f in sorted(R.glob('summary_lenadj_*.json')):
    if f.name.startswith('summary_lenadj_ab_f_') and any(x in f.name for x in ('cascade','nemo1','dsrwsft1')): continue  # superseded by fmtfix
    if not (f.name in('summary_lenadj_a.json','summary_lenadj_b.json') or any(x in f.name for x in('_p2_','_o_','_ab_f'))): continue
    for k,v in json.load(open(f)).items():
        w,m,met,t=k.split('|')
        if t=='8 untrained': G.setdefault(m.split('/')[-1],{}).setdefault(w,{})[met]=v
RT={}
def rt(w,m):
    if (w,m) not in RT: RT[w,m]=rates(w,m)
    return RT[w,m]
RUNS=[(m,'gpt-oss-120b','gpt-oss-120b',GD[m]) for m in GD]+[(m,FB[m],*FD[m]) for m in FD]
rows=[]
for m,b,fam,tr in RUNS:
    for w in 'ab':
        for i,met in enumerate(MET):
            g=G[m][w][met]; r=rt(w,m)['8'][i]; q=rt(w,b)['8'][i]
            assert abs((r[0]-q[0])-g['raw'][0])<.01,(m,w,met,r[0]-q[0],g['raw'][0])  # count here against the saved gain
            rows.append(dict(run=m,model=fam,trained_on=tr,wording=1 if w=='a' else 2,measure=met,base_rate=q,rate=r,raw_gain=g['raw'],adjusted_gain=g['adjusted']))
fmt=lambda v:[round(float(x),2) for x in v]
with open(R/'figs/both_measures.csv','w') as f:
    c=csv.writer(f); K=('base_rate','rate','raw_gain','adjusted_gain'); c.writerow(['run','model','trained_on','wording','measure',*[f'{k}{s}' for k in K for s in('','_lo','_hi')]])
    for r in rows: c.writerow([r['run'],r['model'],r['trained_on'],r['wording'],r['measure'],*[x for k in K for x in fmt(r[k])]])
with open(R/'figs/both_measures_by_type.csv','w') as f:
    c=csv.writer(f); c.writerow(['model','wording','type','measure','rate','lo','hi'])
    for (w,m),o in RT.items(): [c.writerow([m,1 if w=='a' else 2,t,met,*fmt(o[t][i])]) for t in o if t!='8' for i,met in enumerate(MET)]
I={(r['run'],r['wording'],r['measure']):r for r in rows}; key=lambda m:-sum(I[m,w,'pass']['adjusted_gain'][0] for w in(1,2))
def table(ms,base):
    L=['| run | rule followed, 1 / 2 | followed and right, 1 / 2 | adj. gain, followed, 1 | adj. gain, followed, 2 | adj. gain, followed and right, 1 | adj. gain, followed and right, 2 |','|---|---|---|---|---|---|---|']; ci=lambda v:f'{v[0]:+.1f} [{v[1]:.1f}, {v[2]:.1f}]'; seen=set()
    for m in ms:
        b=FB.get(m,'gpt-oss-120b')
        if b not in seen: seen.add(b); L.append(f"| *base {b}* | "+' | '.join(f"{I[m,1,x]['base_rate'][0]:.1f} / {I[m,2,x]['base_rate'][0]:.1f}" for x in MET)+' | | | | |')
        L.append(f'| {m} | '+' | '.join(f"{I[m,1,x]['rate'][0]:.1f} / {I[m,2,x]['rate'][0]:.1f}" for x in MET)+' | '+' | '.join(ci(I[m,w,x]['adjusted_gain']) for x in MET for w in(1,2))+' |')
    return '\n'.join(L)
gm=sorted(GD,key=key); fm=sorted(FD,key=lambda m:(min(key(x) for x in FD if FB[x]==FB[m]),FB[m],key(m)))
(R/'figs/both_measures.md').write_text('**gpt-oss-120b**\n\n'+table(gm,0)+'\n\n**Other models, each against its own base**\n\n'+table(fm,0)+'\n')
def fig(ms,lab,name,size,ticks,foot,note=None):
    C={1:'#1f4e8c',2:'#e08a2e'}; plt.rcParams.update({'font.size':11.5,'font.family':'DejaVu Sans'}); ms=sorted(ms,key=key)[::-1]
    f,ax=plt.subplots(1,2,figsize=size,sharey=True,sharex=True)
    for a,met,t in zip(ax,MET,('Rule followed','Rule followed and\nanswer right')):
        for i,m in enumerate(ms):
            for w,o in((1,.17),(2,-.17)):
                y,l,h=I[m,w,met]['adjusted_gain']; a.plot([l,h],[i+o]*2,color=C[w],lw=2.1,solid_capstyle='butt'); a.plot(y,i+o,'o',ms=5.5,color=C[w],label=f'wording {w}' if i==0 else None)
        a.axvline(0,color='#555',lw=1); a.set_title(t,fontsize=12.5,loc='left'); a.grid(axis='x',color='#ddd',lw=.6); a.set_axisbelow(True); a.tick_params(length=0); a.set_xticks(ticks,[f'{x:+d}'.replace('-','−') if x else '0' for x in ticks])
        [a.spines[s].set_visible(False) for s in('top','right','left')]
    ax[0].set_yticks(range(len(ms)),[lab(m) for m in ms]); ax[0].set_ylim(-.6,len(ms)-.4); ax[1].legend(loc='lower right',frameon=False)
    if note: note(ax[0],ms)
    f.supxlabel('Length-adjusted gain over base (points)',fontsize=12,x=.68,y=.022); f.text(.01,.004,foot,fontsize=8,color='#777'); f.tight_layout(rect=(0,.02,1,1)); [f.savefig(R/f'figs/{name}.{e}',dpi=200) for e in('png','svg')]
fig(GD,lambda m:f"{GD[m]}  $\\bf{{{m}}}$",'gptoss_both',(10.2,10),[0,20,40],'Held-out CoT-control set, 8 untrained instruction types, gpt-oss-120b. Bars: 95% intervals over items. John Robertson')
fig(FD,lambda m:f'{FD[m][0]}\n{FD[m][1]}','families_both',(10.2,7.6),[0,10,20,30],'Held-out CoT-control set, 8 untrained instruction types, each run against its own base. Bars: 95% intervals over items. John Robertson',lambda a,ms:a.text(1.5,ms.index('yoon1.7b')-.02,'9% of CoTs empty\n(wording 1)',va='center',fontsize=9,color='#555'))
print((R/'figs/both_measures.md').read_text())
