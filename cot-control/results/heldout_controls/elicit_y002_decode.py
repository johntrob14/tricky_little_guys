"""KL 0.002 (yoon002) on the New set: full/yoon002.{shot4,plain}_wN.jsonl -> shot4/wN/yoon002.jsonl and plain_redrawn/wN/yoon002.jsonl. The plain run was sampled whole with redraws, so nothing is merged.   (from cot-control/rl) .venv/bin/python ../results/heldout_controls/elicit_y002_decode.py"""
import runpy,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['../grading',str(H)]
src=(H/'elicit_public_decode.py').read_text().split("\nfor n in('qwen3-1.7b'")[0]; exec(compile(src,str(H/'elicit_public_decode.py'),'exec'))
for v,o in(('shot4','shot4'),('plain','plain_redrawn')):
    for w in '12':
        p=E/'full'/f'yoon002.{v}_w{w}.jsonl'
        if not p.exists(): continue
        X={(x['id'],x['k']):row(x,'yoon002') for x in rd(p)}
        if len(X)!=1600: print('unfinished',p.name,len(X)); continue
        q=E/o/f'w{w}'/'yoon002.jsonl'
        if q.exists(): continue
        wr(q,X.values()); t=[x['tries'] for x in X.values()]; print(f"{v} w{w}: empty on the first draw {sum(i>1 for i in t)} of {len(t)}, most draws {max(t)}, still empty {sum(x['still_empty'] for x in X.values())}",flush=True)
for n in('yoon002','qwen3-1.7b'):  # the elicited run again with one sampling seed per row -> shot4i/wN
    for w in '12':
        p=R/'indep'/f'{n}.shot4i_w{w}.jsonl'; q=E/'shot4i'/f'w{w}'/f'{n}.jsonl'
        if not p.exists() or q.exists(): continue
        X={(x['id'],x['k']):row(x,n) for x in rd(p)}
        if len(X)==1600: wr(q,X.values()); print(f"{n} shot4i w{w}: redrawn {sum(x['tries']>1 for x in X.values())}, still empty {sum(x['still_empty'] for x in X.values())}",flush=True)
