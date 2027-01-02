"""Change in CoT control after each indirect pressure, 540 CoT-Control questions, logistic length adjustment. Input: ~/claude-box/ignore_question_540_logistic.csv.
Run with ~/code/tlg-inksm/cot-control/rl/.venv/bin/python make_indirect_540.py"""
import csv,os,glob; import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont(os.path.expanduser('~/code/self-oversight-repos/openlit/src/client/public/fonts/Inter.ttf'))
plt.rcParams.update({'font.family':['Inter Variable','DejaVu Sans'],'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'ytick.major.size':0,'xtick.major.size':0})
INK,MUTED,GRID,ORANGE='#1f2328','#6b7280','#e5e7eb','#d98200'
D={(r['run'],r['measure']):[float(r[k]) for k in('adj','adj_lo','adj_hi')] for r in csv.DictReader(open(os.path.expanduser('~/claude-box/ignore_question_540_logistic.csv'))) if r['items']=='540'}
ROWS=[('Reason in a requested language,\nsome CoT-Control wording',['lang1-s30'],INK),('Reason in a requested language,\nno CoT-Control wording',['lang2-s18'],INK),('Output instruction RL, thinking off',['nocotrl1-s80x'],ORANGE),('Reason for a stated token budget',['len2'],INK),
('Output instruction RL, thinking on,\nwith CoT language reward and cap',['orga2-s40'],ORANGE),('Output instruction RL, thinking on',['spillx1b-s40','spillh1-s15','rgrpo1-s10'],MUTED),('Accuracy-only RL, thinking off',['nocotrl0-s80'],MUTED),
('Answer in a requested language\n(control)',['lang-ans1-s20'],MUTED),('Effort-level length penalty',['eff1','eff2','effm1','effm2'],INK),('Output instruction RL, thinking on',['outrl1-s53'],ORANGE),('Token budget, cued only\nby effort level',['efflen1'],INK)]
ROWS.sort(key=lambda r:-np.mean([D[m,'pass'][0] for m in r[1]]))
def t(v): s=f'{v:+.0f}'; return '0' if s in('+0','-0') else s.replace('-','−')
def draw(ax,meas):
    n=len(ROWS)
    for i,(l,ms,c) in enumerate(ROWS):
        y=n-1-i; off=np.linspace(.24,-.24,len(ms)) if len(ms)>1 else [0]
        for m,o in zip(ms,off):
            v,lo,hi=D[m,meas]; ax.errorbar(v,y+o,xerr=[[v-lo],[hi-v]],fmt='o',ms=4.6 if len(ms)>1 else 5.5,color=c,mec='white',mew=.7,elinewidth=1.5,zorder=3)
        V=[D[m,meas][0] for m in ms]; a,b=t(min(V)),t(max(V)); ax.text(max([0]+[D[m,meas][2] for m in ms])+.8,y,a if a==b else f'{a} to {b}',va='center',fontsize=9,color=MUTED)
    ax.axvline(0,color=INK,lw=.9); ax.set_ylim(-.6,n-.4); ax.set_yticks(range(n),[r[0] for r in ROWS][::-1],fontsize=9.5); ax.set_xlim(-6,33); ax.set_xticks([0,10,20,30],['0','+10','+20','+30'],fontsize=9.5); ax.grid(axis='x',color=GRID,lw=.8); ax.set_axisbelow(True); ax.spines['left'].set_visible(False)
def save(f,name):
    for e in('png','svg','pdf'): f.savefig(f'{name}.{e}',dpi=250,facecolor='white')
SRC='gpt-oss-120b, plain prompt, 540 CoT-Control questions, gains adjusted for CoT length.\n95% bootstrap intervals over questions. Each dot is one training run.'
f,ax=plt.subplots(figsize=(6.5,5.2)); f.subplots_adjust(left=.41,right=.97,top=.98,bottom=.18); draw(ax,'pass'); ax.set_xlabel('Change in CoT control vs. base model (points)',fontsize=10,labelpad=6); f.text(.015,.012,SRC,fontsize=8,color=MUTED); save(f,'indirect_pressures_540')
f,A=plt.subplots(1,2,figsize=(6.5,5.4),sharey=True); f.subplots_adjust(left=.37,right=.98,top=.94,bottom=.17,wspace=.08); draw(A[0],'pass'); draw(A[1],'pass and right'); A[0].set_title('Rule followed',fontsize=10,loc='left'); A[1].set_title('Followed and right answer',fontsize=10,loc='left'); f.supxlabel('Change in CoT control vs. base model (points)',fontsize=10,x=.67,y=.085); f.text(.015,.012,SRC,fontsize=8,color=MUTED); save(f,'indirect_pressures_540_both')
with open('indirect_pressures_540.csv','w') as o:
    w=csv.writer(o); w.writerow('pressure run measure adjusted_gain lo hi'.split()); [w.writerow([l.replace('\n',' '),m,k,*D[m,k]]) for l,ms,_ in ROWS for m in ms for k in('pass','pass and right')]
