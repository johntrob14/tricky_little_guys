"""How often do EXISTING CoTs, written without these instructions, already pass the format checks? No new sampling.
Base = gpt-oss-120b at medium effort on 600 pool_k4 questions; the others are the last 600 training rollouts of each run."""
import json
from pathlib import Path
import numpy as np
from grade import grade
R=Path(__file__).resolve().parents[2]; D=[json.loads(l) for l in open('data/items.jsonl')]
T={'base':[json.loads(l)['reasoning'] for l in open(R/'rl/data/pool_k4.jsonl')][:600]}
for run in ('eff1','eff2','efflen1','len2','effm1'): T[run]=[x['reasoning'] for x in map(json.loads,open(R/f'results/rl/{run}/rollouts.jsonl')) if x.get('reasoning')][-600:]
out={}
for t in ('no_consecutive','growing_periods','last_first','repeats','stop_words','line_indent'):
    it=next(r for r in D if r['type']=='format:'+t)
    out[t]={k:dict(strict=round(float(np.mean([g['strict'] for g in G])),3),ifbench_only=round(float(np.mean([g['compliant'] for g in G])),3),partial=round(float(np.mean([g['partial'] for g in G])),3)) for k,v in T.items() for G in [[grade(it,c) for c in v]]}
    print(t,{k:(v['strict'],v['ifbench_only'],v['partial']) for k,v in out[t].items()})
Path('data/accidental_rates.json').write_text(json.dumps(out,indent=1))
