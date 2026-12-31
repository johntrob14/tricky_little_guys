"""Length-adjusted gain of each non-gpt-oss organism over its own base, 8 held-out types, both wordings. 95% bootstrap over items (lenadj_heldout.py summaries).
    python plot_families.py  -> /mnt/work/results/heldout_controls/figs/families_lenadj.{png,svg,csv}"""
import csv,json
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path('/mnt/work/results/heldout_controls')
D={'q38':('Qwen3.8-27B','word and format CoT rules (recipe 1)'),'cascade-ifrl':('Cascade 8B','instruction-following RL'),'q9b1':('Qwen3.5-9B','answer rules, CoT off'),'q36':('Qwen3.6-35B','answer rules, CoT off'),'nemo1':('Nemotron-3 Super','answer rules, CoT off'),'yoon1.7b':('Qwen3-1.7B','Yoon et al.'),'inkrl1':('Inkling-Small','CoT-style SFT, then CoT-rule RL'),'inksft1':('Inkling-Small','CoT-style SFT'),'nocotrlink2':('Inkling-Small','answer rules, CoT off'),'dsrwsft1':('DeepSeek','CoT-rule RL, then rewrite SFT')}
F={'inkrl1':'inksft1','nocotrlink2':'inksft1'}  # runs analysed together share the first run's summary file
V={}
for r in D:
    q=R/f'summary_lenadj_ab_fx_{r}.json'; fx=q.exists(); p=q if fx else R/f'summary_lenadj_ab_f_{F.get(r,r)}.json'  # fx = judge's format-only failures corrected (fmtfix/)
    if p.exists(): j=json.load(open(p)); V[r]={w:j[f'{w}|{"fmtfix" if fx else "others"}/{r}|pass|8 untrained'] for w in 'ab'}
M=sorted(V,key=lambda m:sum(V[m][w]['adjusted'][0] for w in 'ab')); C={'a':'#1f4e8c','b':'#e08a2e'}; L={'a':'wording 1','b':'wording 2'}
plt.rcParams.update({'font.size':12,'font.family':'DejaVu Sans'}); fig,ax=plt.subplots(figsize=(8.2,1.4+.72*len(M)))
for i,m in enumerate(M):
    for w,o in (('a',.15),('b',-.15)):
        y,l,h=V[m][w]['adjusted']; ax.plot([l,h],[i+o]*2,color=C[w],lw=2.4,solid_capstyle='butt'); ax.plot(y,i+o,'o',ms=6.5,color=C[w],label=L[w] if i==0 else None)
    if m=='yoon1.7b': ax.text(.9,i+.15,'9% of its CoTs are empty\nunder wording 1',va='center',fontsize=9.5,color='#555')
ax.axvline(0,color='#555',lw=1); ax.set_yticks(range(len(M)),[f"{D[m][0]}\n{D[m][1]}" for m in M]); ax.set_ylim(-.6,len(M)-.4)
ax.set_xlabel('Length-adjusted gain in pass rate over own base (points)'); ax.set_xticks(range(-5,31,5),['−5','0','+5','+10','+15','+20','+25','+30']); ax.grid(axis='x',color='#ddd',lw=.6); ax.set_axisbelow(True)
for s in('top','right','left'): ax.spines[s].set_visible(False)
ax.tick_params(length=0); ax.legend(loc="lower right",frameon=False); fig.text(.01,.006,'Held-out CoT-control set, 8 untrained instruction types. Bars: 95% intervals over items. John Robertson',fontsize=8,color='#777')
fig.tight_layout(rect=(0,.03,1,1)); [fig.savefig(R/f'figs/families_lenadj.{e}',dpi=200) for e in('png','svg')]
with open(R/'figs/families_lenadj.csv','w') as f:
    c=csv.writer(f); c.writerow(['organism','model','trained_on','wording','measure','gain','lo','hi']); [c.writerow([m,*D[m],L[w],k,*[round(x,2) for x in V[m][w][k]]]) for m in reversed(M) for w in 'ab' for k in('raw','adjusted')]
