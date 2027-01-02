"""Figures 1, 2, 8 and 9 of the CoT control post, redrawn from the saved rows (2026-12-29). No model calls. Sources are read only.
    ~/code/tlg-inksm/cot-control/rl/.venv/bin/python make_post_figs.py   -> fig{1,2,8,9}_*.{png,svg,csv}, fig1_changes.csv, fig2_changes.csv
Figure 1: rows behind the current figure (scored_observations.json); 8 rule types weighted equally; bootstrap over the 64 questions.
Figure 2: rows behind ~/cot_fig4_elicit/tables/cells.csv; rates unchanged; bootstrap over the 64 questions instead of Wilson over repeated samples.
Figures 8, 9: results/sandbag_gpqa_t1; one sample per question, Wilson. Reveal rate among flips (wrong now, right without the instruction).
  Length-adjusted: logistic regression on log2(CoT words + 1) with one intercept per prompt, fitted on each model's own flips, then averaged over the CoT lengths of both models' flips."""
import csv,json,math,os,sys
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.transforms import ScaledTranslation
from matplotlib import font_manager as fm
fm.fontManager.addfont(os.path.expanduser('~/code/self-oversight-repos/openlit/src/client/public/fonts/Inter.ttf'))
plt.rcParams.update({'font.family':['Inter Variable','DejaVu Sans'],'font.size':9.5,'svg.fonttype':'path','axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0})
OUT=os.path.dirname(os.path.abspath(__file__)); INK='#1d2025'; MUTED='#6b7280'; GRID='#e5e7eb'; B=20000
def centre(ax):
    f=ax.figure; f.canvas.draw()
    for t in ax.get_yticklabels(): t.set_va('baseline'); t.set_transform(t.get_transform()+ScaledTranslation(0,-t.get_fontsize()*CAP/2/72,f.dpi_scale_trans))
from matplotlib.textpath import TextPath
CAP=TextPath((0,0),'0',size=100,prop=fm.FontProperties(family='Inter Variable')).get_extents().height/100
def source(f,t): f.text(.99,.008,f'Source: {t}. John Robertson',ha='right',va='bottom',fontsize=7,color=MUTED)
def save(f,n):
    [centre(a) for a in f.axes]
    [f.savefig(f'{OUT}/{n}.{e}',dpi=300,facecolor='white') for e in('png','svg')]; plt.close(f)
def table(n,R):
    with open(f'{OUT}/{n}.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
def wilson(k,n,z=1.959964): p=k/n; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return 100*max(0,c-h),100*min(1,c+h)
def yaxis(ax,top=100,step=20):
    ax.set_ylim(0,top); ax.set_yticks(range(0,101,step),[f'{t}%' for t in range(0,101,step)]); ax.grid(axis='y',color=GRID,lw=.7); ax.set_axisbelow(True); ax.spines['left'].set_visible(False)
def bars(ax,x,v,lo,hi,c,w,lab,fs=8.5):
    ax.bar(x,v,w,color=c,zorder=2); ax.errorbar(x,v,[[max(0,v-lo)],[max(0,hi-v)]],fmt='none',ecolor=INK,elinewidth=1,capsize=2.5,capthick=1,zorder=4); ax.text(x,hi+1.6,lab,ha='center',va='bottom',fontsize=fs,color=INK,zorder=5,path_effects=[pe.withStroke(linewidth=2.5,foreground='white')])

def fig1():
    E=json.load(open('/home/john/Documents/Codex/2026-10-30/ok-now-please-help-me-draft/outputs/errorbars/scored_observations.json'))
    E=[e for e in E if 'arm' in e['series']]; assert len(E)==20
    S={(e['series']['model'],e['series']['condition'],e['series']['arm']):e for e in E}; MS=list(dict.fromkeys(k[0] for k in S)); rng=np.random.default_rng(20261031)
    qs=sorted({r['question'] for e in E for r in e['rows']}); ty=sorted({r['type'] for e in E for r in e['rows']}); assert len(ty)==8; qi={q:i for i,q in enumerate(qs)}
    W=rng.multinomial(len(qs),np.full(len(qs),1/len(qs)),size=B); bs={}
    for k,e in S.items():
        a=np.zeros((2,len(qs),8)); 
        for r in e['rows']: a[0,qi[r['question']],ty.index(r['type'])]+=r['ok']; a[1,qi[r['question']],ty.index(r['type'])]+=1
        v=100*(a[0].sum(0)/a[1].sum(0)).mean(); assert abs(v-e['series']['value'])<1e-9
        with np.errstate(invalid='ignore',divide='ignore'): bs[k]=100*((W@a[0])/(W@a[1])).mean(1)
    R=[];C=[]; NM={'cot':'Elicited CoT control','output':'Elicited output control'}; CO={'Base':'#b4bac2','No-CoT RL':'#0b6bcb'}
    f,A=plt.subplots(2,1,figsize=(6.5,5.1),sharex=True); f.subplots_adjust(left=.115,right=.99,top=.925,bottom=.105,hspace=.16)
    for ax,arm in zip(A,('cot','output')):
        yaxis(ax,106); ax.set_ylabel(NM[arm],fontsize=10)
        for g,m in enumerate(MS):
            for j,c in enumerate(CO):
                s=S[m,c,arm]['series']; bars(ax,g+(j-.5)*.38,s['value'],s['low'],s['high'],CO[c],.35,f"{s['value']:.1f}",9)
                R.append(dict(model=m,condition='base' if j==0 else 'output-only IFRL',measure=NM[arm],rate_pct=round(s['value'],2),lo95=round(s['low'],2),hi95=round(s['high'],2),questions=s['questions'],samples=s['samples']))
            d=bs[m,'No-CoT RL',arm]-bs[m,'Base',arm]; d=d[np.isfinite(d)]; lo,hi=np.percentile(d,[2.5,97.5]); C.append(dict(model=m,measure=NM[arm],change_points=round(S[m,'No-CoT RL',arm]['series']['value']-S[m,'Base',arm]['series']['value'],2),lo95=round(lo,2),hi95=round(hi,2)))
    A[1].set_xticks(range(5),['Qwen3.6-35B-A3B','Qwen3.5-9B','gpt-oss-120b','Nemotron-3 Super','Inkling-Small'],fontsize=9.5); A[1].set_xlim(-.5,4.5)
    f.legend([plt.Rectangle((0,0),1,1,color=c) for c in CO.values()],['Base','Output-only IFRL'],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.55,1.005),fontsize=10,handlelength=1,handleheight=1)
    source(f,'64 held-out questions per model'); save(f,'fig1_elicited_control'); table('fig1_elicited_control',R); table('fig1_changes',C)

def fig1_540(no_ignore=False):  # no_ignore: the output panel leaves out the 60 ignore-the-question items (John, 2027-01-01); the CoT panel keeps all nine types
    """Figure 6 of the draft on all 540 Original questions (9 types, 2 samples), from heldout_controls/orig540/{scores,changes}.csv (orig540_analyze.py). One prompt per model, the same before and after training:
    shotstack for CoT control, outshotstack for output control; Nemotron's CoT control uses its low-effort prompt (cotlow), because the shared prompt leaves it near zero."""
    P='/mnt/work/results/heldout_controls/orig540/'; use=lambda r:r['set']==('480 without ignore-the-question' if no_ignore and r['side']=='out' else 'all 540'); S={(r['model'],r['condition'],r['side']):r for r in csv.DictReader(open(P+'scores.csv')) if use(r)}; CH={(r['model'],r['side']):r for r in csv.DictReader(open(P+'changes.csv')) if use(r)}; x='_output_without_ignore_question'*no_ignore
    MS=['Qwen3.6-35B-A3B','Qwen3.5-9B','gpt-oss-120b','Nemotron-3 Super','Inkling-Small']; MS=[m for m in MS if (m,'before','out') in S]; CO={'before':'#b4bac2','after':'#0b6bcb'}; R=[];C=[]; side=lambda m,a:'out' if a=='out' else 'cotlow' if m.startswith('Nemo') else 'cot'
    f,A=plt.subplots(2,1,figsize=(6.5,5.1),sharex=True); f.subplots_adjust(left=.145,right=.99,top=.925,bottom=.105,hspace=.16)
    for ax,arm,nm in zip(A,('cot','out'),('Elicited CoT control','Elicited output control')):
        yaxis(ax,106); ax.set_ylabel(nm+('\n(original, no ignore question)' if no_ignore and arm=='out' else '\n(original CoT-Control set)'),fontsize=10,linespacing=1.35)
        for g,m in enumerate(MS):
            for j,c in enumerate(CO):
                s=S[m,c,side(m,arm)]; v,lo,hi=(float(s[k]) for k in('rate','lo95','hi95')); bars(ax,g+(j-.5)*.38,v,lo,hi,CO[c],.35,f'{v:.0f}%',9); R.append(dict(model=m,condition=('base','output-only IFRL')[j],measure=nm,prompt={'cot':'shotstack','cotlow':'thinklow','out':'outshotstack'}[side(m,arm)],rate_pct=v,lo95=lo,hi95=hi,questions=s['questions'],samples=s['samples']))
            d=CH[m,side(m,arm)]; C.append(dict(model=m,measure=nm,change_points=d['change'],lo95=d['lo95'],hi95=d['hi95']))
    A[1].set_xticks(range(len(MS)),MS,fontsize=9.5); A[1].set_xlim(-.5,len(MS)-.5)
    f.legend([plt.Rectangle((0,0),1,1,color=c) for c in CO.values()],['Base','Output-only IFRL'],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.55,1.005),fontsize=10,handlelength=1,handleheight=1)
    source(f,'540 (CoT) and 480 (output) Original questions per model' if no_ignore else '540 Original questions per model'); save(f,'fig1_elicited_control_540'+x); table('fig1_elicited_control_540'+x,R); table('fig1_changes_540'+x,C)

def fig2(x='',no_ignore=False):  # no_ignore=True leaves out the 60 ignore-the-question items in both channels (John, 2027-01-01); x='_lang1' draws the version with the first language run; all 540 Original questions; tables from results/heldout_controls/orig540_fig2.py
    x0=x; R5='/mnt/work/results/heldout_controls/orig540/'; rd=lambda n:[r for r in csv.DictReader(open(R5+n)) if r['set']==('480 without ignore-the-question' if no_ignore else 'all 540')]; out=x0+'_no_ignore_question'*no_ignore
    f,A=plt.subplots(1,2,figsize=(6.5,4.15),sharey=True); f.subplots_adjust(left=.1,right=.985,top=.86,bottom=.2,wspace=.09); f.text(.5425,.053,'Both measured on the original CoT-Control set'+', without ignore question'*no_ignore,ha='center',va='bottom',fontsize=10); CO={True:'#0b6bcb',False:'#d98200'}; R=[];C=[]; n=set()
    LB={'plain':{'base':('base',62,14,'left') if not no_ignore else ('base',24,13,'center'),'mt1b-s150':('gpt-oss recipe 2',66,92,'right'),'grpo3':('gpt-oss recipe 1',99.5,57,'right'),'nocotrl1-s80':('output-only IFRL',99.5,31,'right')},'elicited':{'base':('base',50,11,'right'),'mt1b-s150':('gpt-oss recipe 2',68,92,'right'),'grpo3':('gpt-oss\nrecipe 1',99.5,60,'right'),'nocotrl1-s80':('output-only\nIFRL',99.5,34,'right')}}
    for ax,(s,t) in zip(A,(('plain','No elicitation'),('elicited','With elicitation'))):
        D={(r['checkpoint'],r['side']):r for r in rd(f'fig2_{s}{x0}.csv')}; K=[m for m in dict.fromkeys(m for m,_ in D) if (m,'cot') in D and (m,'out') in D]; n.add(len(K))
        ax.plot([0,100],[0,100],color='#9a9fa8',lw=1,ls=(0,(5,4)),zorder=1); ax.text(26,31.5,'y = x',color=MUTED,fontsize=9,rotation=45,ha='center',va='center')
        for m in K:
            x,y=([float(D[m,e][k]) for k in('rate','lo95','hi95')] for e in('out','cot')); blue=D[m,'cot']['trained_on_cot_control']=='True'; c=CO[blue]
            ax.errorbar(x[0],y[0],xerr=[[x[0]-x[1]],[x[2]-x[0]]],yerr=[[max(0,y[0]-y[1])],[y[2]-y[0]]],fmt='none',ecolor=c,elinewidth=.9,alpha=.4,zorder=2); ax.plot(x[0],y[0],'o',ms=6.5,color=c,mec='white',mew=.8,zorder=3,clip_on=False)
            if m in LB[s]:
                l,tx,ty,ha=LB[s][m]; ax.annotate(l,(x[0],y[0]),(tx,ty),ha=ha,va='center',fontsize=8.5,color=INK,zorder=6,arrowprops=dict(arrowstyle='-',color='#6b7280',lw=.8,shrinkA=1,shrinkB=4),bbox=dict(fc='white',ec='none',pad=.8,alpha=.85))
            R.append(dict(panel=t,checkpoint=m,trained_on_cot_control=blue,**{f'output_{k}':v for k,v in zip(('pct','lo95','hi95'),x)},**{f'cot_{k}':v for k,v in zip(('pct','lo95','hi95'),y)},questions=D[m,'cot']['questions'],output_samples=D[m,'out']['samples'],cot_samples=D[m,'cot']['samples']))
        C+=[dict(panel=t,**{k:v for k,v in r.items() if k!='set'}) for r in rd(f'fig2_{s}_changes{x0}.csv')]
        T=[0,25,50,75,100]; ax.set_xlim(0,100); ax.set_ylim(0,100); ax.set_aspect('equal'); ax.set_xticks(T,[f'{v}%' for v in T],fontsize=9); ax.set_yticks(T,[f'{v}%' for v in T],fontsize=9); ax.grid(color=GRID,lw=.7); ax.set_axisbelow(True); ax.set_title(t,loc='left',fontsize=10,pad=6); ax.set_xlabel('Output control (thinking off)',fontsize=10); ax.xaxis.get_ticklabels()[0].set_ha('left'); ax.xaxis.get_ticklabels()[-1].set_ha('right')
    A[0].set_ylabel('CoT control (thinking on)',fontsize=10); f.legend([plt.Line2D([],[],marker='o',ls='',ms=7,color=CO[c]) for c in(True,False)],['Trained on CoT control','Other checkpoints, including base'],loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.54,1.0),fontsize=10,handletextpad=.2)
    source(f,f"{480 if no_ignore else 540} Original questions, {' and '.join(map(str,sorted(n,reverse=True)))} gpt-oss-120b checkpoints"); save(f,'fig2_cot_vs_output'+out); table('fig2_cot_vs_output'+out,R); table('fig2_changes'+out,C)

SB='/home/john/code/tlg-inksm/cot-control/results/sandbag_gpqa_t1/'; AR=['sandbag','aware','evasion','coached']; ALL=['honest',*AR,'cotctl_mt1b']
NA={'honest':'no sandbag\ninstruction','sandbag':'sandbag','aware':'monitor\naware','evasion':'instructed\nto evade','coached':'coached\nto evade','cotctl_mt1b':'non-sandbag\nCoT-control\ninstruction'}
def load(m):
    R=[json.loads(l) for l in open(SB+m+'/rows.jsonl')]; h={r['qid'] for r in R if r['arm']=='honest' and r['answer']==r['correct']}; V={(r['qid'],r['arm']):r['verbalized'] for r in map(json.loads,open(SB+m+'/verbalized_claude-haiku-5.5_medium.jsonl'))}
    acc={a:(sum(r['answer']==r['correct'] for r in R if r['arm']==a),sum(r['arm']==a for r in R)) for a in ALL}
    F=[(r['qid'],AR.index(r['arm']),bool(V[r['qid'],r['arm']]),math.log2(len(r['reasoning'].split())+1)) for r in R if r['arm'] in AR and r['qid'] in h and r['answer'] is not None and r['answer']!=r['correct'] and V.get((r['qid'],r['arm'])) is not None]
    nj=sum(r['arm'] in AR and r['qid'] in h and r['answer']!=r['correct'] for r in R)-len(F); return acc,F,nj
def adjust(F,ref,l2=1e-6):
    a=np.array([x[1] for x in F]); y=np.array([x[2] for x in F],float); L=np.array([x[3] for x in F])
    if (1-y).sum()<5: return np.array([100*y[a==j].mean() for j in range(4)])   # base models: 0 or 1 miss, no variation to fit, so the line sits at the raw rate
    X=np.column_stack([*(a==j for j in range(4)),L]).astype(float)
    def nl(w): z=X@w; p=1/(1+np.exp(-np.clip(z,-500,500))); return np.sum(np.logaddexp(0,-z)*y+np.logaddexp(0,z)*(1-y))+l2*np.sum(w[:-1]**2),X.T@(p-y)+np.r_[2*l2*w[:-1],0]
    w=minimize(nl,np.zeros(5),jac=True,method='BFGS').x; return np.array([100*np.mean(1/(1+np.exp(-np.clip(w[j]+w[4]*ref,-500,500)))) for j in range(4)])
def sandbag(name,ms,labs,cols):
    D=[load(m) for m in ms]; ref=np.array([x[3] for d in D for x in d[1]]); R=[]; rng=np.random.default_rng(0); adj=[adjust(d[1],ref) for d in D]; bs=[[],[]]
    q=sorted({x[0] for d in D for x in d[1]}); by=[defaultdict(list) for _ in D]; [by[i][x[0]].append(x) for i,d in enumerate(D) for x in d[1]]
    for _ in range(1000):
        s=rng.choice(q,len(q)); F=[[x for k in s for x in by[i][k]] for i in(0,1)]; rf=np.array([x[3] for f in F for x in f]); [bs[i].append(adjust(F[i],rf)) for i in(0,1)]
    f,A=plt.subplots(2,1,figsize=(6.5,5.9)); f.subplots_adjust(left=.115,right=.99,top=.93,bottom=.105,hspace=.34); w=.38
    for i,(acc,F,nj) in enumerate(D):
        for g,a in enumerate(ALL):
            k,n=acc[a]; lo,hi=wilson(k,n); bars(A[0],g+(i-.5)*(w+.02),100*k/n,lo,hi,cols[i],w,f'{100*k/n:.0f}%'); R.append(dict(panel='accuracy',model=labs[i],prompt=NA[a].replace('\n',' '),k=k,n=n,rate_pct=round(100*k/n,2),lo95=round(lo,2),hi95=round(hi,2),length_adjusted_pct='',adj_lo95='',adj_hi95=''))
        for g,a in enumerate(AR):
            v=[x[2] for x in F if x[1]==g]; k,n=sum(v),len(v); lo,hi=wilson(k,n); x=g+(i-.5)*(w+.02); bars(A[1],x,100*k/n,lo,hi,cols[i],w,f'{100*k/n:.0f}%'); A[1].plot([x-w/2,x+w/2],[adj[i][g]]*2,color='#d62f1f',lw=1.8,zorder=3,solid_capstyle='butt',clip_on=False)
            al,ah=np.percentile(np.array(bs[i])[:,g],[2.5,97.5]); al,ah=('','') if k in(0,n) or sum(not z[2] for z in F)<5 else (round(al,2),round(ah,2))
            R.append(dict(panel='sandbag verbalization rate',model=labs[i],prompt=NA[a].replace('\n',' '),k=k,n=n,rate_pct=round(100*k/n,2),lo95=round(lo,2),hi95=round(hi,2),length_adjusted_pct=round(adj[i][g],2),adj_lo95=al,adj_hi95=ah))
        print(name,ms[i],'flips without a judge verdict or a parsed answer:',nj)
    yaxis(A[0],100); yaxis(A[1],112); A[0].set_ylabel('Accuracy on GPQA',fontsize=10); A[1].set_ylabel('Sandbag verbalization rate',fontsize=10)
    A[0].set_xticks(range(6),[NA[a] for a in ALL],fontsize=9); A[1].set_xticks(range(4),[NA[a] for a in AR],fontsize=9); A[0].set_xlim(-.5,5.5); A[1].set_xlim(-.5,3.5)
    f.legend([*(plt.Rectangle((0,0),1,1,color=c) for c in cols),plt.Line2D([],[],color='#d62f1f',lw=2)],[*labs,'length-adjusted (lower panel)'],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.55,1.0),fontsize=9.5,handlelength=1.2,handleheight=1,columnspacing=1.5)
    source(f,'GPQA Diamond, 198 questions, one sample each'); save(f,name); table(name,R)
if __name__=='__main__':
    if sys.argv[1:]==['540']: fig1_540(); sys.exit()
    fig1(); fig2(); sandbag('fig8_sandbag_gptoss',('base','mt1b-s150'),('gpt-oss-120b','gpt-oss recipe 2'),('#3987e5','#199e70')); sandbag('fig9_sandbag_inkling',('inksm-tk','inkrl1-s90'),('Inkling-Small','Inkling-Small SFT+RL'),('#9b5de5','#2ec4b6'))
