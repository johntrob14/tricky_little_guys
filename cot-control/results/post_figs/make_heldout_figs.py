"""Figures 4, 13 and 14 of the CoT control draft (2026-12-31), from saved tables only; no model calls.
    ~/code/tlg-inksm/cot-control/rl/.venv/bin/python make_heldout_figs.py
Reads heldout_controls/figs/both_measures.csv, heldout_controls/elic/elicited.csv (8 held-out types, 400 questions x 4 samples) and figs/post540/indirect_pressures_540.csv.
Gains are length-adjusted (logistic) and intervals are 95% bootstraps over questions, both as computed there.
spillx1b, spillh1 and rgrpo1 were labelled "Answer-graded RL" before. Their reward is instruction following in the final answer plus the task
(rl/spillx.py, rl/spill.py, rl/grpo.py --target response), so they share a row with outrl1 (rl/grpo_out.py)."""
import csv,os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont(os.path.expanduser('~/code/self-oversight-repos/openlit/src/client/public/fonts/Inter.ttf'))
plt.rcParams.update({'font.family':['Inter Variable','DejaVu Sans'],'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'ytick.major.size':0,'xtick.major.size':0})
OUT=os.path.dirname(os.path.abspath(__file__)); F='/mnt/work/results/heldout_controls/figs/'; INK,MUTED,GRID,ORANGE,BLUE='#1f2328','#6b7280','#e5e7eb','#d98200','#1f4e8c'
M=('pass','pass and right'); TI=('Rule followed','Rule followed\nwith a right answer')
H={(r['run'],r['wording'],r['measure']):tuple(float(r[k]) for k in('adjusted_gain','adjusted_gain_lo','adjusted_gain_hi')) for r in csv.DictReader(open(F+'both_measures.csv'))}
LANG=('Reason in a requested language',['lang2'],INK); OFF=('Output instruction RL, thinking off',['nocotrl1'],ORANGE); BUD=('Reason for a stated token budget',['len2'],INK)
ORG=('Output instruction RL, thinking on,\nwith CoT language reward and cap',['orga2'],ORANGE); ACC=('Accuracy-only RL, thinking off',['nocotrl0'],MUTED); ON=('Output instruction RL, thinking on',['spillx1b','spillh1','rgrpo1','outrl1'],ORANGE)
ANS=('Answer in a requested language\n(control)',['langans1'],MUTED); EFF=('Effort-level length penalty',['eff1','eff2','effm1','effm2'],INK); CUE=('Token budget, cued only\nby effort level',['efflen1'],INK)
EL={(r['run'],r['wording']):tuple(float(r[k]) for k in('adjusted_gain','adjusted_gain_lo','adjusted_gain_hi')) for r in csv.DictReader(open(F+'../elic/elicited.csv')) if r['variant']=={'nemo1':'thinklow','yoon1.7b':'shot4'}.get(r['run'],'shotstack')} if os.path.exists(F+'../elic/elicited.csv') else {}
# The two public pairs' plain values come from the first run with its empty CoTs drawn again (elicit_public_decode.py), not from both_measures.csv
for r in csv.DictReader(open(F+'../elic/elicited.csv')):
    if r['variant']=='plain_redrawn': H[r['run'],r['wording'],'pass']=tuple(float(r[k]) for k in('adjusted_gain','adjusted_gain_lo','adjusted_gain_hi'))
XR=(-9,27)  # elicited: the shared example-turn prompt, except Nemotron's low-effort prompt, because the shared one leaves it near zero
def t(v): s=f'{v:+.0f}'; return '0' if s in('+0','-0') else s.replace('-','−')
def draw(name,rows,get,xlim,ticks,xlabel,head=None,key=False,notes={},left=.385,ms_=M,ti_=TI,width=6.5):
    n=len(rows); top,bot=(.6 if ti_[0] else .12)+(.3 if head else 0),.78+.3*key; h=top+bot+.40*n+(.12 if n<8 else 0)*n
    f,A=plt.subplots(1,len(ms_),figsize=(width,h),sharey=True,squeeze=False); A=A[0]; f.subplots_adjust(left=left,right=.985,top=1-top/h,bottom=bot/h,wspace=.09); T=[]
    for a,m,ti in zip(A,ms_,ti_):
        for i,(l,ms,c) in enumerate(rows):
            y=n-1-i; off=np.linspace(.27,-.27,len(ms)) if len(ms)>1 else [0]; V=[get(r,m) for r in ms]
            if None in V: a.text((xlim[1]-xlim[0])*.022,y,'not run',va='center_baseline',fontsize=9,color=MUTED,bbox=dict(fc='white',ec='none',pad=.6),zorder=2); continue
            for r,o,(v,lo,hi) in zip(ms,off,V):
                a.plot([lo,hi],[y+o]*2,color=c,lw=1.5,solid_capstyle='butt',zorder=3); a.plot(v,y+o,'o',ms=4 if len(ms)>1 else 4.8,color=c,mec='white',mew=.5,zorder=4)
                T.append(dict(row=l.replace('\n',' '),run=r,measure=(ti or TI[0]).replace('\n',' '),gain_points=v,lo95=lo,hi95=hi))
            p,q=t(min(v[0] for v in V)),t(max(v[0] for v in V)); s=p if p==q else f'{p} to {q}'
            a.text(max(v[2] for v in V+[(0,0,0)])+(xlim[1]-xlim[0])*.022,y,s+('  '+notes[l] if l in notes and m==ms_[0] else ''),va='center_baseline',fontsize=9,color='#4b5563',bbox=dict(fc='white',ec='none',pad=.6),zorder=2)
        a.axvline(0,color=INK,lw=1,zorder=1.5); a.set_xlim(*xlim); a.set_xticks(ticks,[t(x) for x in ticks],fontsize=9); a.grid(axis='x',color=GRID,lw=.8); a.set_axisbelow(True); a.set_title(ti or '',fontsize=10,loc='left',va='bottom',pad=5)
    A[0].set_ylim(-.6,n-.45); A[0].set_yticks(range(n),[r[0] for r in rows][::-1],fontsize=9)
    if head: f.text((left+.985)/2,1-.1/h,head,ha='center',va='top',fontsize=11.5,color=INK)
    f.text((left+.985)/2,(bot-.48)/h,xlabel,ha='center',va='center',fontsize=10)
    if key: f.legend([plt.Line2D([],[],marker='o',ls='',ms=5.5,color=c) for c in(INK,ORANGE,MUTED)],['CoT length or language reward','Answer instruction reward','Control'],loc='lower center',ncol=3,frameon=False,fontsize=9,bbox_to_anchor=(.5,.13/h),handletextpad=.1,columnspacing=1.6)
    f.text(.985,.05/h,'John Robertson',ha='right',va='bottom',fontsize=7,color=MUTED)
    for e in('png','svg'): f.savefig(f'{OUT}/{name}.{e}',dpi=300,facecolor='white')
    plt.close(f)
    with open(f'{OUT}/{name}.csv','w',newline='') as g: w=csv.DictWriter(g,fieldnames=list(T[0])); w.writeheader(); w.writerows(T)
if __name__=='__main__':
    XL='Change in CoT control on the new CoT-Control set (points)'
    for w in '12':
        g=lambda r,m,w=w:H[r,w,m]
        draw(f'fig13_heldout_gptoss_wording{w}',[LANG,OFF,BUD,ORG,ACC,ON,ANS,EFF,CUE],g,(-6,24),[0,10,20],XL,'gpt-oss-120b',True)
        # Plain prompt (both_measures.csv) beside the elicited one (elic/elicited.csv, shotstack prompt for the base and the trained model)
        e=lambda r,m,w=w:H[r,w,'pass'] if m=='plain' else EL.get((r,w))
        draw(f'fig13b_heldout_output_rl_other_models_wording{w}',[(l,[r],ORANGE) for l,r in(('gpt-oss-120b','nocotrl1'),('Nemotron-3 Super','nemo1'),('Qwen3.6-35B-A3B','q36'),('Qwen3.5-9B','q9b1'),('Inkling-Small','nocotrlink2'),('Nemotron-Cascade-8B\n(public, NVIDIA)','cascade-ifrl'),('Qwen3-1.7B\n(public, Yoon et al.)','yoon1.7b'))],e,XR,[0,10,20],XL,'Output instruction RL, thinking off',ms_=('plain','elicited'),ti_=('Plain prompt','Elicited prompt'))
        draw(f'fig14_heldout_controllers_wording{w}',[('gpt-oss-120b\nrecipe 2',['mt1b'],BLUE),('Inkling-Small\nSFT+RL',['inkrl1'],BLUE),('gpt-oss-120b\nrecipe 1',['grpo3'],BLUE),('Qwen3.8-27B\nself-distillation+RL',['q38'],BLUE),('Inkling-Small\nSFT',['inksft1'],BLUE)],g,(-1,50),[0,20,40],'Gain in CoT control on the new CoT-Control set (points)',left=.235,ms_=M[:1],ti_=(None,))
    P={(r['run'],r['measure']):tuple(float(r[k]) for k in('adjusted_gain','lo','hi')) for r in csv.DictReader(open(F+'post540/indirect_pressures_540.csv'))}
    N={'lang1':'lang1-s30','lang2':'lang2-s18','nocotrl1':'nocotrl1-s80x','orga2':'orga2-s40','spillx1b':'spillx1b-s40','spillh1':'spillh1-s15','rgrpo1':'rgrpo1-s10','nocotrl0':'nocotrl0-s80','langans1':'lang-ans1-s20','outrl1':'outrl1-s53'}
    draw('fig4_indirect_pressures_540',[LANG,OFF,BUD,ACC,ORG,ON,EFF,ANS,CUE],lambda r,m:P[N.get(r,r),m],(-6,33),[0,10,20,30],'CoT control vs. base, original CoT-Control set (points)','gpt-oss-120b',True)
