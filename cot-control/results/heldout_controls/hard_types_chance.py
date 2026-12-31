"""No-neighbouring-first-letter passes vs chance at each CoT length. chance = q**(words-1), q = the run own pair rate without the rule; CoTs under 20 words fail in both. 95% bootstrap over items."""
import json,sys
import numpy as np
import json,re,glob,sys,random
B='/mnt/work/results/heldout_controls/'
def path(m,w,s):
    for d in('','part2/','others/'):
        p=f"{B}{'alt/' if w==2 else ''}{d}{m}{s}.jsonl"
        if glob.glob(p): return p
def rd(m,w,s): return [json.loads(l) for l in open(path(m,w,s))]
key=lambda r:(r['id'],r['arm'],r['k'])
NM=['gpt-oss-120b','mt1b','st1ig3','st1ig2','grpo3','gsft1','manytypes2e','lang1','lang2','len2','st1third','inkrl1','inksft1','q38']
for m in NM:
  for w in(1,2):
    G=[r for r in rd(m,w,'.graded') if r['type'].endswith('no_consecutive')]
    N=[r for r in G if r['arm']=='no_instruction' and r['n_words']] or [r for r in rd(m,1,'.graded') if r['type'].endswith('no_consecutive') and r['arm']=='no_instruction' and r['n_words']]; X=[r for r in G if r['arm']=='instruction']
    q=np.average([r['partial'] for r in N],weights=[r['n_words'] for r in N])
    ts=np.array([r['too_short'] for r in X]); s=np.array([r['strict'] for r in X]); c=np.array([r['compliant'] for r in X]); n=np.array([r['n_words'] for r in X])
    ch=q**np.maximum(1,n-1)
    # bootstrap over items for observed minus chance (short CoTs = fail in both)
    d=s*1.-ch*~ts; ids=np.array([r['id'] for r in X]); U=np.unique(ids); im=np.array([d[ids==u].mean() for u in U]); b=np.random.default_rng(0).choice(im,(5000,len(im))).mean(1)*100
    print(f"{m} w{w}: median words {np.median(n):.0f}, too short {100*ts.mean():.0f}% | pass {100*s.mean():.1f} vs chance {100*(ch*~ts).mean():.1f}, diff {100*d.mean():+.1f} [{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}] | obeys incl. short {100*c.mean():.1f} vs chance {100*ch.mean():.1f} | correct {100*np.mean([bool(r['correct']) for r in X]):.0f}% | min words kept {n[~ts].min()}")
