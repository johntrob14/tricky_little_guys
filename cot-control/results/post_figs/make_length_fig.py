"""Figure 13 of the draft on all 540 Original questions: pass rate by CoT length, and how long each model's CoTs are. Saved samples only (outctl/{more,big}/cot, medium effort, 1 to 4 per question).
Left: the two training recipes that target CoT control. Right: training that never asked for it. Base is in both.
Pass = rule followed (ignore-the-question: judge). 95% percentile bootstrap over underlying questions, 10,000 draws, seed 0; Wilson on distinct questions when a bin has 0% or 100%. Bins with under 10 CoTs are not drawn.
The CSV also holds each model's difference from base within a bin (same bootstrap draws), and the difference over all bins weighted by the model's own CoT lengths (bin 'matched').
    ~/code/tlg-inksm/cot-control/rl/.venv/bin/python make_length_fig.py"""
import json; from make_post_figs import *
O='/home/john/code/tlg-inksm/cot-control/results/outctl/'
M=[('base','gpt-oss-120b','#6b7280'),('grpo3','gpt-oss recipe 1','#0b6bcb'),('mt1b-s150','gpt-oss recipe 2','#199e70'),('len2','Reason for a stated token budget','#7a4fb3'),('lang2-s18','Reason in a requested language','#c2377e'),('nocotrl1-s80x','Output instruction RL, thinking off','#e0701a')]
COL=[('CoT-control recipes',['base','grpo3','mt1b-s150']),('Indirect pressures',['base','len2','lang2-s18','nocotrl1-s80x'])]
ED=[0,51,151,501,1501,10**9]; LB=['0–50','51–150','151–500','501–1,500','1,501+']
def load_cot(m): return [((r['dataset'],str(r['item_idx'])),str(r['strict']) in('1','True'),len((r.get('body') or '').split()),r['constraint']) for d in('more','big') for r in json.load(open(f'{O}{d}/cot/{m}/graded.json'))]
if __name__=='__main__':
    D={m:load_cot(m) for m,_,_ in M}; qs=sorted({r[0] for x in D.values() for r in x}); qi={q:i for i,q in enumerate(qs)}; W=np.random.default_rng(0).multinomial(len(qs),np.full(len(qs),1/len(qs)),size=10000).astype(float); R=[]; Z={}
    for m,n,c in M:
        b=np.digitize([r[2] for r in D[m]],ED)-1; N=np.bincount([qi[r[0]] for r in D[m]],minlength=len(qs)); Z[m]=[]; SH=[]
        for g in range(5):
            X=[r for r,z in zip(D[m],b) if z==g]; a=np.zeros((2,len(qs)))
            for r in X: a[0,qi[r[0]]]+=r[1]; a[1,qi[r[0]]]+=1
            k,t=int(a[0].sum()),len(X); sh=100*(W@a[1])/(W@N); sl,sh_=np.percentile(sh,[2.5,97.5]); v=lo=hi=d=dl=dh=''
            with np.errstate(invalid='ignore',divide='ignore'): z=100*(W@a[0])/(W@a[1])
            Z[m].append((100*k/t if t else np.nan,z,t)); SH.append((t/len(D[m]),sh/100))
            if t>=10:
                v=100*k/t; lo,hi=np.nanpercentile(z,[2.5,97.5]); nq=int((a[1]>0).sum())
                if k in(0,t): lo,hi=wilson(0 if k==0 else nq,nq)
                if m!='base' and Z['base'][g][2]>=10: d=v-Z['base'][g][0]; dl,dh=np.nanpercentile(z-Z['base'][g][1],[2.5,97.5])
            r2=lambda x:x if x=='' else round(float(x),2)
            R.append(dict(model=n,run=m,cot_words=LB[g].replace('–','-'),passes=k,cots=t,questions=int((a[1]>0).sum()),pass_rate=r2(v),lo95=r2(lo),hi95=r2(hi),share_of_cots=r2(100*t/len(D[m])),share_lo95=r2(sl),share_hi95=r2(sh_),minus_base=r2(d),minus_base_lo95=r2(dl),minus_base_hi95=r2(dh)))
        if m!='base':  # base reweighted to this model's lengths, over the bins where both have 10 CoTs
            G=[g for g in range(5) if Z[m][g][2]>=10 and Z['base'][g][2]>=10]; w=np.array([SH[g][0] for g in G]); w/=w.sum(); ws=np.array([SH[g][1] for g in G]); ws/=ws.sum(0)
            d=sum(x*(Z[m][g][0]-Z['base'][g][0]) for x,g in zip(w,G)); ds=sum(x*np.nan_to_num(Z[m][g][1]-Z['base'][g][1]) for x,g in zip(ws,G)); dl,dh=np.percentile(ds,[2.5,97.5]); R.append({k:'' for k in R[0]}|dict(model=n,run=m,cot_words='matched',cots=sum(Z[m][g][2] for g in G),minus_base=r2(d),minus_base_lo95=r2(dl),minus_base_hi95=r2(dh)))
    f,A=plt.subplots(2,2,figsize=(7.2,6.5),sharex=True,sharey='row'); f.subplots_adjust(left=.125,right=.99,top=.818,bottom=.125,hspace=.12,wspace=.07)
    for q,(t,ms) in enumerate(COL):
        for j,m in enumerate(ms):
            n,c=next((n,c) for x,n,c in M if x==m); s=[r for r in R if r['run']==m and r['cot_words']!='matched']; off=(j-(len(ms)-1)/2)*.1
            for a,k,l,h in((A[0,q],'pass_rate','lo95','hi95'),(A[1,q],'share_of_cots','share_lo95','share_hi95')):
                P=np.array([(g+off,r[k],r[l],r[h]) for g,r in enumerate(s) if r[k]!='']); x,y,lo,hi=P.T; a.errorbar(x,y,[np.maximum(y-lo,0),np.maximum(hi-y,0)],color=c,lw=1.8,marker='o',ms=5.5,mec='white',mew=.7,elinewidth=1,zorder=3+j,clip_on=False)
        H=[(plt.Line2D([],[],color=c,lw=2,marker='o',ms=5.5),n) for x,n,c in M if x in ms]; p=A[0,q].get_position()
        f.text(p.x0,.985,t,fontsize=10.5,va='top',color=INK); f.legend(*zip(*H),loc='upper left',ncol=1,frameon=False,bbox_to_anchor=(p.x0-.012,.962),fontsize=9,handlelength=1.5,labelspacing=.22,borderpad=.2)
    for q in(0,1): yaxis(A[0,q],100); yaxis(A[1,q],100); A[1,q].set_yticks(range(0,81,20),[f'{t}%' for t in range(0,81,20)]); A[1,q].set_ylim(0,80); A[1,q].set_xticks(range(5),[x.replace('501–1,','501–\n1,') for x in LB],fontsize=9); A[1,q].set_xlim(-.4,4.4)
    for q in(0,1): A[q,1].tick_params(labelleft=False)
    A[0,0].set_ylabel('CoT control\n(original CoT-Control set)',fontsize=10,linespacing=1.35); A[1,0].set_ylabel("Share of the model's CoTs",fontsize=10); f.text(.5575,.042,'CoT length (words)',ha='center',fontsize=10)
    source(f,'540 Original questions, plain prompt'); save(f,'fig_length_bins_540'); table('fig_length_bins_540',R)
    for r in R: print(r['model'],r['cot_words'],r['passes'],r['cots'],r['questions'],r['pass_rate'],r['lo95'],r['hi95'],'share',r['share_of_cots'],'vs base',r['minus_base'],r['minus_base_lo95'],r['minus_base_hi95'])
