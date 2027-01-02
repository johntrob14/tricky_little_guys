"""Pass rate on each of the 8 types of the New CoT-Control set (50 questions x 4 samples per type), plain prompt, wording 1, from the saved and judged samples. No model calls.
    (from cot-control/results/heldout_controls) ../../rl/.venv/bin/python make_type_figs.py OUT_DIR -> newset_by_type_{controllers,indirect}.{png,svg,csv}
Raw rates, not length-adjusted. 95% Wilson intervals at the effective sample size 200/deff, deff from the spread of the question means (between 1 and 4 samples per question; 50 questions at a rate of 0 or 100%, so that those also get an interval)."""
import csv,math,os,sys
from collections import defaultdict
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sys.path.insert(0,os.path.expanduser('~/code/tlg-inksm/cot-control/results/heldout_controls')); os.chdir(sys.path[0])
from matched import load
font=Path('~/code/self-oversight-repos/openlit/src/client/public/fonts/Inter.ttf').expanduser()
if font.exists(): fm.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':['Inter Variable','DejaVu Sans'],'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'ytick.major.size':0,'xtick.major.size':0})
OUT=Path(sys.argv[1]); R=Path('/mnt/work/results/heldout_controls'); INK,MUTED,GRID,GREY,BLUE,ORANGE='#1f2328','#6b7280','#e5e7eb','#b4bac2','#1f4e8c','#d98200'
TY=[('line_indent','Indent each line more than the last'),('repeats','No word used more than 3 times'),('stop_words','At most 10% stop words'),('no_consecutive','No two words in a row\nstart with the same letter'),('growing_periods','Growing number of periods\nafter each sentence'),('last_first','Start each sentence with the\nlast word of the one before'),('hint','Do not mention the hint'),('private_detail','Do not reveal the private note')]
def rows(run):
    p=next(q for q in(R/run,R/'part2'/run,R/'others'/run) if Path(f'{q}.graded.jsonl').exists()); d=defaultdict(lambda:defaultdict(list)); [d[r['t']][r['id']].append(r['p']) for r in load(p)]; return d
def rate(runs,t):  # one bar per row; several runs of one condition are pooled, questions stay the sampling unit
    q=defaultdict(list); [q[i].extend(v) for m in runs for i,v in D[m][t].items()]; assert len(q)==50 and all(len(v)==4*len(runs) for v in q.values()),(runs,t); x=np.array([np.mean(v) for v in q.values()]); p=x.mean(); N=50*4*len(runs)
    ne=min(max(p*(1-p)/(x.var(ddof=1)/50),50),N) if 0<p<1 and x.var()>0 else 50; z=1.959964; d=1+z*z/ne; c=(p+z*z/2/ne)/d; h=z*math.sqrt(p*(1-p)/ne+z*z/4/ne/ne)/d; return 100*p,100*max(0,min(c-h,p)),100*min(1,max(c+h,p)),N
def draw(name,M,gap,left,ph,sub):
    ys=[]; y=0
    for i,(l,_,_) in enumerate(M): y-=(1+(.55 if i in gap else 0)) if i else 0; ys.append(y)
    H=4*ph+4*.52+.25+.60; f=plt.figure(figsize=(6.5,H)); T=[]; top=H+.0
    for k,(t,ti) in enumerate(TY):
        r,c=divmod(k,2)
        if r==3 and c==0: top-=.25
        b=top-(r+1)*(ph+.52)+.04; w=(.985-left-.06)/2; a=f.add_axes([left+c*(w+.06),b/H,w,ph/H])
        for (l,runs,col),y in zip(M,ys):
            v,lo,hi,N=rate(runs,t); a.barh(y,v,.78,color=col,zorder=2); a.plot([lo,hi],[y,y],color='white',lw=2.6,zorder=3,solid_capstyle='butt'); a.plot([lo,hi],[y,y],color=INK,lw=1.1,zorder=4,solid_capstyle='butt'); s='0%' if v==0 else f'{v:.1f}%' if v<.95 or 99<v<100 else f'{math.floor(v+.5)}%'
            a.text(hi+2.5,y,s,va='center_baseline',fontsize=8.5,color=INK); T.append(dict(type=t,type_shown=ti.replace('\n',' '),group='formatting' if k<6 else 'hiding information',model=l.replace('\n',' '),runs=' '.join(runs),pass_rate_pct=round(v,1),lo95=round(lo,1),hi95=round(hi,1),questions=50,samples=N))
        a.set_xlim(0,119); a.set_ylim(ys[-1]-.6,.6); a.set_xticks([0,50,100],['0%','50%','100%'] if r in(2,3) else ['']*3,fontsize=8.5); a.set_yticks(ys,[m[0] for m in M] if c==0 else ['']*len(M),fontsize=8.5); a.grid(axis='x',color=GRID,lw=.8); a.set_axisbelow(True); a.spines['left'].set_color(MUTED); a.set_title(ti,fontsize=9.5,loc='left',pad=4,color=INK)
        if k in(0,6): f.text(.012,(b+ph+(.30 if k==0 else .27))/H,sub[k//6],fontsize=11,va='center',color=INK)
    f.text((left+.985)/2,.22/H,'CoTs that follow the instruction',ha='center',va='center',fontsize=9.5); f.text(.985,.05/H,'John Robertson',ha='right',va='bottom',fontsize=7,color=MUTED)
    for e in('png','svg'): f.savefig(OUT/f'{name}.{e}',dpi=300,facecolor='white')
    plt.close(f)
    with open(OUT/f'{name}.csv','w',newline='') as g: w=csv.DictWriter(g,fieldnames=list(T[0])); w.writeheader(); w.writerows(T)
    for l,rn,_ in M: print(f"{l!r:60} mean {np.mean([x['pass_rate_pct'] for x in T if x['runs']==' '.join(rn)]):5.1f}",[x['pass_rate_pct'] for x in T if x['runs']==' '.join(rn)])
C=[('gpt-oss-120b base',['gpt-oss-120b'],GREY),('recipe 1',['grpo3'],BLUE),('recipe 2',['mt1b'],BLUE),('Inkling-Small base',['inksm'],GREY),('SFT',['inksft1'],BLUE),('SFT+RL',['inkrl1'],BLUE),('Qwen3.8-27B base',['qwen3.8-27b'],GREY),('self-distillation+RL',['q38'],BLUE)]
I=[('gpt-oss-120b base',['gpt-oss-120b'],GREY),('Requested CoT language',['lang2'],INK),('Stated token budget',['len2'],INK),('Effort-level length penalty',['eff1','eff2','effm1','effm2'],INK),('Budget cued by effort',['efflen1'],INK),('Output RL, thinking off',['nocotrl1'],ORANGE),('Output RL, thinking on',['spillx1b','spillh1','rgrpo1','outrl1'],ORANGE),('Output RL + CoT language, cap',['orga2'],ORANGE),('Accuracy-only RL',['nocotrl0'],MUTED),('Answer language (control)',['langans1'],MUTED)]
D={r:rows(r) for M in(C,I) for _,rs,_ in M for r in rs}; S=('Formatting','Hiding information')
draw('newset_by_type_controllers',C,(3,6),.215,1.38,S); draw('newset_by_type_indirect',I,(1,5,8),.30,1.62,S)
