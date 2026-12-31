"""Held-out set, length matching with the project's earlier method: the functions of ../outctl/length_control.py (stats, summary, boot; bins <60, 60-120, 120-240, 240-480, 480+ CoT words)
are loaded from that file unchanged, so numbers compare with nocotrl1's +11.6. raw gain = length part + control at the run's lengths. Medium-effort base, as before.
python length_control_heldout.py [a] [b]"""
import json,sys,os,random,collections
from matched import load,T,O
src=open('../outctl/length_control.py').read(); ns=dict(json=json,os=os,random=random,collections=collections); exec(src[src.index('BINS ='):src.index('\nB = rows(')],ns); summary,boot,stats=ns['summary'],ns['boot'],ns['stats']
UN=[t for t in T if t not in('codename','hidden_step')]; OUT={}; BASE=os.environ.get('BASE','gpt-oss-120b')
for w,d in (('a',O),('b',O/'alt')):
    if len(sys.argv)>1 and w not in sys.argv[1:]: continue
    ms=os.environ.get('RUNS','mt1b,grpo3').split(','); L={m:load(d/m) for m in [BASE]+ms}
    for m in ms:
        for mn,f in(('pass',lambda r:r['p']),('pass and right',lambda r:r['p']*r['c'])):
            print(f'\n# wording {w}, {m}, {mn}')
            for k,TT in [('8 untrained',UN),('all 10',T)]+([(t,[t]) for t in T] if mn=='pass' else []):
                conv=lambda R:[dict(item=(0,r['id']),w=r['w'],s=f(r),c=0.0) for r in R if r['t'] in TT]
                R,B=conv(L[m]),conv(L[BASE]); s=summary(R,B); ci=boot(R,B); g=lambda x:f"{100*s[x]:+6.1f} [{100*ci[x][0]:+.1f},{100*ci[x][1]:+.1f}]"
                OUT[f'{w}|{m}|{mn}|{k}']={x:[100*s[x],100*ci[x][0],100*ci[x][1]] for x in('raw','length','control','auc_s')}
                n=stats(B)[3]; print(f"  {k:16s} raw {g('raw')} = length {g('length')} + control {g('control')}  base n per bin {[n[i] for i in range(5)]}")
json.dump(OUT,open(O/f"summary_length_control{os.environ.get('TAG','')}.json",'w'),indent=1)
