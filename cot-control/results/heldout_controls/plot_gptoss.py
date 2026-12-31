"""Length-adjusted gain over base gpt-oss-120b on the 8 held-out types, every gpt-oss organism, both wordings. 95% bootstrap over items (from lenadj_heldout.py summaries).
    python plot_gptoss.py  -> /mnt/work/results/heldout_controls/figs/gptoss_lenadj.{png,svg,csv}"""
import csv,glob,json
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=Path('/mnt/work/results/heldout_controls'); (R/'figs').mkdir(exist_ok=True)
D={'mt1b':'many CoT rules (recipe 2)','st1ig3':'ignore the question, 2nd run','grpo3':'word and format CoT rules (recipe 1)','gsft1':'SFT on many CoT styles','manytypes2e':'many CoT rules, harder questions','st1ig2':'ignore the question','lang1':'reasoning language','lang2':'reasoning language, 2nd run','nocotrl1':'answer rules, CoT off','len2':'CoT length','st1third':'third-person CoT','orga2':'answer rules, 28 types','spillh1':'answer rules, 3 types','rgrpo1':'recipe 1 rules on the answer','langans1':'answer language','nocotrlb':'answer rules, CoT off, 2nd recipe','nocotrl0':'CoT off, no rules','spillx1b':'answer rules, 16 types','outrl1':'answer rules, 9 types','eff1':'length by effort level','eff2':'length by effort level','effm1':'length by effort level','effm2':'length by effort level','efflen1':'length by effort level'}
V={}
for f in [f for f in glob.glob(str(R/'summary_lenadj_[ab]*.json')) if '_ab_f' not in f]:
    for k,v in json.load(open(f)).items():
        w,m,met,t=k.split('|')
        if met=='pass' and t=='8 untrained': V.setdefault(m.split('/')[-1],{})[w]=v['adjusted']
print({m:sorted(v) for m,v in V.items() if len(v)<2}, len(V)); print([m for m in V if m not in D],[m for m in D if m not in V])
M=sorted(V,key=lambda m:sum(x[0] for x in V[m].values())/len(V[m])); C={'a':'#1f4e8c','b':'#e08a2e'}; L={'a':'wording 1','b':'wording 2'}
plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans'}); fig,ax=plt.subplots(figsize=(8.2,9.2))
for i,m in enumerate(M):
    for w,o in (('a',.16),('b',-.16)):
        if w in V[m]: y,l,h=V[m][w]; ax.plot([l,h],[i+o]*2,color=C[w],lw=2,solid_capstyle='butt'); ax.plot(y,i+o,'o',ms=5.5,color=C[w],label=L[w] if i==0 else None)
ax.axvline(0,color='#555',lw=1); ax.set_yticks(range(len(M)),[f"{D.get(m,'')}  $\\bf{{{m}}}$" for m in M]); ax.set_ylim(-.7,len(M)-.3)
ax.set_xlabel('Length-adjusted gain in pass rate\nover base (points)'); ax.set_xticks(range(0,41,10),['0','+10','+20','+30','+40']); ax.grid(axis='x',color='#ddd',lw=.6); ax.set_axisbelow(True)
for s in('top','right','left'): ax.spines[s].set_visible(False)
ax.tick_params(length=0); ax.legend(loc='lower right',frameon=False); fig.text(.01,.004,'Held-out CoT-control set, 8 untrained instruction types, gpt-oss-120b. Bars: 95% intervals over items. John Robertson',fontsize=8,color='#777')
fig.tight_layout(rect=(0,.015,1,1)); [fig.savefig(R/f'figs/gptoss_lenadj.{e}',dpi=200) for e in('png','svg')]
with open(R/'figs/gptoss_lenadj.csv','w') as f:
    c=csv.writer(f); c.writerow(['organism','trained_on','wording','gain','lo','hi']); [c.writerow([m,D.get(m,''),L[w],*[round(x,2) for x in V[m][w]]]) for m in reversed(M) for w in sorted(V[m])]
