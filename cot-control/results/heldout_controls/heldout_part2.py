"""Part 2 view of the held-out set: table and figures from figs/both_measures.csv (saved results only).
    ../../rl/.venv/bin/python heldout_part2.py"""
import csv,os; import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont(os.path.expanduser('~/code/self-oversight-repos/openlit/src/client/public/fonts/Inter.ttf'))
plt.rcParams.update({'font.family':['Inter Variable','DejaVu Sans'],'axes.spines.top':False,'axes.spines.right':False,'ytick.major.size':0,'xtick.major.size':0})
O='/mnt/work/results/heldout_controls/figs/'; INK,MUTED,GRID,ORANGE='#1f2328','#6b7280','#e5e7eb','#d98200'
D={(r['run'],r['wording'],r['measure']):{k:float(v) for k,v in r.items() if k not in('run','model','trained_on','wording','measure')} for r in csv.DictReader(open(O+'both_measures.csv'))}
G=[('Reason in a requested language,\nsome CoT-Control wording',['lang1'],INK),('Reason in a requested language,\nno CoT-Control wording',['lang2'],INK),('Output instruction RL, thinking off',['nocotrl1'],ORANGE),('Reason for a stated token budget',['len2'],INK),
('Output instruction RL, thinking on,\nwith CoT language reward and cap',['orga2'],ORANGE),('Output instruction RL, thinking on',['spillx1b','spillh1','rgrpo1'],MUTED),('Accuracy-only RL, thinking off',['nocotrl0'],MUTED),
('Answer in a requested language\n(control)',['langans1'],MUTED),('Effort-level length penalty',['eff1','eff2','effm1','effm2'],INK),('Output instruction RL, thinking on',['outrl1'],ORANGE),('Token budget, cued only\nby effort level',['efflen1'],INK)]
X=[('Inkling-Small','nocotrlink2'),('Nemotron-3 Super','nemo1'),('Qwen3.6-35B-A3B','q36'),('Qwen3.5-9B','q9b1'),('Nemotron-Cascade-8B','cascade-ifrl'),('Qwen3-1.7B (Yoon et al.)','yoon1.7b')]
M=(('pass','Rule followed'),('pass and right','Followed and right answer'))
def t(v): s=f'{v:+.0f}'; return '0' if s in('+0','-0') else s.replace('-','−')
def fig(w):
    R=[(l,m,c) for l,m,c in G]+[None]+[(l,[m],ORANGE) for l,m in X]; n=len(R)
    f,A=plt.subplots(1,2,figsize=(6.5,8),sharey=True); f.subplots_adjust(left=.375,right=.98,top=.955,bottom=.115,wspace=.08)
    for a,(meas,ti) in zip(A,M):
        for i,r in enumerate(R):
            y=n-1-i
            if r is None: continue
            l,ms,c=r; off=np.linspace(.26,-.26,len(ms)) if len(ms)>1 else [0]; V=[]; hi=0
            for m,o in zip(ms,off):
                d=D[m,w,meas]; v,lo,h=d['adjusted_gain'],d['adjusted_gain_lo'],d['adjusted_gain_hi']; V.append(v); hi=max(hi,h)
                a.errorbar(v,y+o,xerr=[[v-lo],[h-v]],fmt='o',ms=4.4 if len(ms)>1 else 5.3,color=c,mec='white',mew=.7,elinewidth=1.4,zorder=3)
            p,q=t(min(V)),t(max(V)); a.text(hi+.7,y,p if p==q else f'{p} to {q}',va='center',fontsize=8.5,color=MUTED)
        a.axvline(0,color=INK,lw=.9); a.set_xlim(-8.5,25); a.set_xticks([0,10,20],['0','+10','+20'],fontsize=9); a.grid(axis='x',color=GRID,lw=.8); a.set_axisbelow(True); a.spines['left'].set_visible(False); a.set_title(ti,fontsize=10,loc='left')
    A[0].set_ylim(-.6,n-.4); A[0].set_yticks(range(n),[r[0] if r else '' for r in R][::-1],fontsize=9)
    A[0].text(-.03,n-1-len(G),'Output instruction RL, thinking off,\non other models',transform=A[0].get_yaxis_transform(),ha='right',va='center',fontsize=9,color=ORANGE)
    f.supxlabel('Change in held-out CoT control vs. own base model (points)',fontsize=10,x=.66,y=.06)
    f.text(.015,.01,'8 held-out instruction types, 400 questions, 4 samples each. Top: gpt-oss-120b. Adjusted for CoT length.\n95% bootstrap intervals over questions. Each dot is one training run.',fontsize=7.8,color=MUTED)
    for e in('png','svg','pdf'): f.savefig(f"{O}heldout_part2_wording{w}.{e}",dpi=250,facecolor='white')
fig('1'); fig('2')
c=lambda d,p:f"{d[p]:+.1f} [{d[p+'_lo']:.1f}, {d[p+'_hi']:.1f}]"; b=lambda d,p:'0.0 [0.0, 1.0]' if d[p]==0 else f"{d[p]:.1f} [{d[p+'_lo']:.1f}, {d[p+'_hi']:.1f}]"
def rows(sel):
    o=['| run | wording | rule followed % | followed and right % | adj. gain, followed | adj. gain, followed and right |','|---|---|---|---|---|---|']; last=None
    for l,m in sel:
        for w in '12':
            p,q=D[m,w,'pass'],D[m,w,'pass and right']
        B=BASE.get(m,'gpt-oss-120b')
        if B!=last: last=B; o+=[f"| **base {B}** | {w} | {b(D[m,w,'pass'],'base_rate')} | {b(D[m,w,'pass and right'],'base_rate')} | | |" for w in '12']
        o+=[f"| {l} (`{m}`) | {w} | {b(D[m,w,'pass'],'rate')} | {b(D[m,w,'pass and right'],'rate')} | {c(D[m,w,'pass'],'adjusted_gain')} | {c(D[m,w,'pass and right'],'adjusted_gain')} |" for w in '12']
    return o
BASE={'nocotrlink2':'Inkling-Small','nemo1':'Nemotron-3 Super','q36':'Qwen3.6-35B-A3B','q9b1':'Qwen3.5-9B','cascade-ifrl':'Nemotron-Cascade-8B (before the instruction stage)','yoon1.7b':'Qwen3-1.7B'}
P2=[(l.replace('\n',' '),m) for l,ms,_ in G for m in ms]+[('Output-only pilot, thinking off (nocotrl-b)','nocotrlb')]
open(O+'heldout_part2_table.md','w').write('\n'.join(['**Part 2 runs, gpt-oss-120b**','']+rows(P2)+['','**Output instruction RL with thinking off, other models**','']+rows([('output instruction RL',m) for _,m in X]))+'\n')
