"""Rows from sample_resample.py (elic/full/NAME.SIDE_wN.jsonl) -> rows as sample_chat.py writes them.   (from cot-control/rl) .venv/bin/python ../results/heldout_controls/elicit_public_decode.py
SIDE shotstack/shot4 -> elic/SIDE/wN/NAME.jsonl. SIDE plain -> elic/plain_redrawn/wN/NAME.jsonl: the first plain run with its empty CoTs replaced by the re-drawn ones; judge verdicts of the unchanged rows are carried over, so judge_run.py only sees the new ones."""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['../grading',str(H)]
from cotswitch import extract
R=Path('/mnt/work/results/heldout_controls'); E=R/'elic'; rd=lambda p:[json.loads(l) for l in open(p)]
def row(x,n):
    g=x['raw']
    for e in('<|im_end|>','<|endoftext|>'): g=g.removesuffix(e)
    s=extract.split_output(g,None,'length' if x['finish']=='length' else 'stop')
    return dict(id=x['id'],type=x['type'],arm=x['arm'],k=x['k'],model=n,finish=x['finish'],n_tokens=len(x['ids']),cot=s['reasoning'],response=s['response'],cot_rule=s['cot_rule'],raw=x['raw'],tries=x['tries'],still_empty=x['empty'])
def wr(p,X): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(''.join(json.dumps(x)+'\n' for x in X))
for n in('qwen3-1.7b','yoon1.7b','cascade-rlhf','cascade-ifrl'):
    for w in '12':
        q=E/'reqs_public'/f"{'casc' if 'casc' in n else 'y17'}_plain-{n}_w{w}.jsonl"
        if not q.stat().st_size: (E/'full'/f'{n}.plain_w{w}.jsonl').touch()  # no empty CoTs: the first run is carried over whole
        for p in sorted((E/'full').glob(f'{n}.*_w{w}.jsonl')):
            v=p.name.split('.')[-2].rsplit('_',1)[0]; X={(x['id'],x['k']):row(x,n) for x in rd(p)}; t=[x['tries'] for x in X.values()]; em=sum(x['still_empty'] for x in X.values())
            if v!='plain':
                if len(X)!=1600: print('unfinished',p.name,len(X)); continue
                wr(E/v/f'w{w}'/f'{n}.jsonl',X.values()); print(f'{n} {v} w{w}: empty on the first draw {sum(i>1 for i in t)} of {len(t)}, most draws {max(t)}, still empty {em}',flush=True); continue
            src=(R if w=='1' else R/'alt')/'others'; Y=rd(src/f'{n}.jsonl'); need=sum(1 for _ in open(q))
            if len(X)!=need: print('unfinished',p.name,len(X),'of',need); continue
            key=lambda x:(x['id'],x['k']); new=[X.get(key(y),y) if y['arm']=='instruction' else y for y in Y]; wr(E/'plain_redrawn'/f'w{w}'/f'{n}.jsonl',new)
            f=(R if w=='1' else R/'alt')/'fmtfix'/f'{n}.judged.jsonl'; J=rd(f if f.exists() else src/f'{n}.judged.jsonl'); out=E/'plain_redrawn'/f'w{w}'/f'{n}.judged.jsonl'
            if not out.exists(): wr(out,[j for j in J if not(j['arm']=='instruction' and (j['id'],j['k']) in X)])
            print(f'{n} plain w{w}: replaced {len(X)} rows, most draws {max(t,default=1)}, still empty {em}',flush=True)
