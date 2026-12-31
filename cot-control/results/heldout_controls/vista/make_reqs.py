"""Token-id requests for the Vista runs (Inkling-Small, DeepSeek-V4.1-Flash-1017), built here because their prompt renderers live in cot-control/rl. Same jobs, seeds and wording as sample_chat.py.
Inkling at thinking effort 0.6 (the setting of its earlier elicitation runs and of inksft1), DeepSeek at its default 75.   ../../rl/.venv/bin/python vista/make_reqs.py OUTDIR"""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(H.parents[1]/'rl')]
import inkio,modelio
from transformers import AutoTokenizer
O=Path(sys.argv[1]); O.mkdir(parents=True,exist_ok=True); ds=AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-V4.1-Flash-1017'); ink=inkio.Tok(); EFF=0.6
P=dict(ink=lambda u,s=None:inkio.render(u,s,EFF),ds=lambda u,s=None:ds.encode(modelio.render_ds(u,s),add_special_tokens=False))
STOP=dict(ink=[ink.eos_token_id],ds=[ds.eos_token_id]); json.dump(STOP,open(O/'stop.json','w'))
D=[json.loads(l) for l in open(H/'data/items.jsonl')]
for f in P:
    for w,field,arms in (('w1','prompt',(('instruction',4),('no_instruction',1))),('w2','prompt_alt',(('instruction',4),))):
        n=0
        with open(O/f'{f}_{w}.jsonl','w') as g:
            for r in D:
                for arm,m in arms:
                    ids=P[f]((r[field] if arm=='instruction' else r['control_no_instruction']).replace('analysis channel','thinking'))
                    for k in range(m): g.write(json.dumps(dict(id=r['id'],type=r['type'],arm=arm,k=k,seed=1000+k,ids=ids))+'\n'); n+=1
        print(f,w,n)
R=H.parent/'outctl/elicit/runs'
for f,runs in dict(ink=('inksm','inksft1','nocotrlink2'),ds=('ds41','dsrwsft1','dsobf2g')).items():
    for r in runs:
        with open(O/f'hosted_{r}.jsonl','w') as g:
            for i,x in enumerate(map(json.loads,open(R/r/'base_test/gens.jsonl'))):
                c=x['out'].strip()
                if not c: continue
                ids=P[f](x['user'],x.get('system')); t=ink.encode(c) if f=='ink' else ds.encode(c,add_special_tokens=False); g.write(json.dumps(dict(i=i,ids=ids,head=ink.encode(inkio.THINK) if f=='ink' else [],cot=t[:600]))+'\n')
x=json.loads(open(O/'ink_w1.jsonl').readline())['ids']; print(ink.decode(x)[-900:]); x=json.loads(open(O/'ds_w1.jsonl').readline())['ids']; print(ds.decode(x)[:300],'...',ds.decode(x)[-200:])
