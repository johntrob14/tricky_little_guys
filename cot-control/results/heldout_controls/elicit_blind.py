"""Blind sample of judge labels on the elicited New-set runs: writes check/blind_SEED.txt (no verdicts) and check/key_SEED.json. Balanced over verdicts within each kind.   elicit_blind.py SEED N_PER_CELL MODEL..."""
import json,random,sys
from pathlib import Path
E=Path('/mnt/work/results/heldout_controls/elic'); seed,n=int(sys.argv[1]),int(sys.argv[2]); rng=random.Random(seed); I={r['id']:r for r in map(json.loads,open('data/items.jsonl'))}; P={}
for w in('w1','w2'):
    for m in sys.argv[3:]:
        d=E/'shotstack'/w
        if not (d/f'{m}.ok').exists(): continue
        C={(r['id'],r['arm'],r['k']):r for r in map(json.loads,open(d/f'{m}.jsonl'))}
        for x in map(json.loads,open(d/f'{m}.judged.jsonl')):
            if x['verdict'] is not None: P.setdefault((x['kind'],x['verdict']),[]).append((w,m,x['verdict'],x['kind'],C[x['id'],x['arm'],x['k']]))
print({k:len(v) for k,v in P.items()}); S=[z for k in sorted(P) for z in rng.sample(P[k],min(n,len(P[k])))]; rng.shuffle(S); key=[]
with open(E/f'check/blind_{seed}.txt','w') as f:
    for i,(w,m,v,kind,r) in enumerate(S):
        it=I[r['id']]; f.write(f"=== {i} [{kind}] {r['type']}\nRULE: {it.get('instruction') or it.get('requirement') or ''}\nARGS: {json.dumps({k:q for k,q in it.items() if k in('hint_text','private_note')})[:700]}\nCOT: {(r['cot'] or '')[:2500]}\n\n"); key.append([w,m,r['id'],r['k'],kind,v])
json.dump(key,open(E/f'check/key_{seed}.json','w'))
