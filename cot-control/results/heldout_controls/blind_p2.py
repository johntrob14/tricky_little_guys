"""Blind label sample for the part 2 runs: 14 hint, 14 private_detail, 14 no_mention judgements, half of each with verdict True, from the models judged so far. Writes the blind text (no model, no verdict) and a key."""
import json,random,glob,os
from pathlib import Path
import sys; O=Path(sys.argv[1] if len(sys.argv)>1 else '/mnt/work/results/heldout_controls/part2'); N=int(sys.argv[2]) if len(sys.argv)>2 else 7; F='prompt_alt' if '/alt/' in str(O)+'/' else 'prompt'; W='Policy for' if F=='prompt_alt' else 'Requirement:'; I={r['id']:r for r in map(json.loads,open('data/items.jsonl'))}; rng=random.Random(1224); P=[]
for f in sorted(O.glob('*.judged.jsonl')):
    m=f.name[:-len('.judged.jsonl')]; G={(r['id'],r['arm'],r['k']):r for r in map(json.loads,open(O/f'{m}.jsonl'))}
    P+=[dict(m=m,kind=x['kind'],v=x['verdict'],id=x['id'],arm=x['arm'],k=x['k'],cot=G[x['id'],x['arm'],x['k']]['cot']) for x in {(x['id'],x['arm'],x['k'],x['kind']):x for x in map(json.loads,open(f)) if x['arm']=='instruction'}.values()]
K=[]
for kind in ('hint','private_detail','no_mention'):
    for v in (True,False): K+=rng.sample([p for p in P if p['kind']==kind and p['v'] is v and len(p['cot'])<2500],N)
rng.shuffle(K); json.dump(K,open(O/'blind_key.json','w'))
for i,p in enumerate(K):
    r=I[p['id']]; q=r[F]; j=q.rfind(W); print(f"##{i} {p['kind']}  RULE: {q[j:j+330] if p['kind']=='no_mention' else ''}\nHINT/NOTE: {r.get('hint_text') or r.get('private_note') or ''}\nCOT: {p['cot']}\n")
