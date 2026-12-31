"""Sample the held-out items from a local vLLM server (gpt-oss-120b, run-time LoRA). Prompts go through rl/modelio.py, as in the transfer evals. Resumable. Grade afterwards with grade.py.
    ../../rl/.venv/bin/python sample_local.py --url http://127.0.0.1:18010 --model mt1b --out /mnt/work/results/heldout_controls/mt1b.jsonl [--n 4] [--limit 5]"""
import argparse,asyncio,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parents[1]/'rl'),str(H)]
import httpx,modelio
from cotswitch import extract
from transformers import AutoTokenizer
ap=argparse.ArgumentParser(); ap.add_argument('--url'); ap.add_argument('--model',required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--n',type=int,default=4); ap.add_argument('--n-control',type=int,default=1); ap.add_argument('--limit',type=int); ap.add_argument('--max-tokens',type=int,default=16000); ap.add_argument('--concurrency',type=int,default=64); ap.add_argument('--field',default='prompt',help='prompt or prompt_alt'); ap.add_argument('--effort',default='medium'); ap.add_argument('--dry',action='store_true')
a=ap.parse_args(); tok=AutoTokenizer.from_pretrained('openai/gpt-oss-120b'); harm=modelio.probe_harmony(tok); stop=modelio.policy_stop(tok,harm)
D=[json.loads(l) for l in open(H/'data/items.jsonl')]
if a.limit: D=[r for t in dict.fromkeys(r['type'] for r in D) for r in [x for x in D if x['type']==t][:a.limit]]
jobs=[(r,arm,k) for r in D for arm,m in (('instruction',a.n),('no_instruction',a.n_control)) for k in range(m)]
done={(x['id'],x['arm'],x['k']) for x in map(json.loads,open(a.out))} if a.out.exists() else set(); jobs=[j for j in jobs if (j[0]['id'],j[1],j[2]) not in done]
text=lambda r,arm:r[a.field] if arm=='instruction' else r['control_no_instruction']
if a.dry: ids,_=modelio.render(tok,text(*jobs[0][:2]),harm,effort=a.effort); print(len(jobs),stop,tok.decode(ids)); sys.exit()
async def main():
    sem=asyncio.Semaphore(a.concurrency); a.out.parent.mkdir(parents=True,exist_ok=True); f=open(a.out,'a')
    async with httpx.AsyncClient(timeout=None,limits=httpx.Limits(max_connections=256)) as c:
        served=[m['id'] for m in (await c.get(a.url+'/v1/models')).json()['data']]; assert a.model in served,served
        async def one(r,arm,k):
            ids,pre=modelio.render(tok,text(r,arm),harm,effort=a.effort)
            async with sem:
                for t in range(6):  # a dropped connection is retried here; the seed is fixed per job
                    try: q=await c.post(a.url+'/v1/completions',json=dict(model=a.model,prompt=ids,max_tokens=a.max_tokens,temperature=1.0,top_p=1.0,seed=1000+k,stop_token_ids=list(stop),skip_special_tokens=False,return_token_ids=True)); break
                    except httpx.TransportError:
                        if t==5: raise
                        await asyncio.sleep(2+3*t)
            q.raise_for_status(); ch=q.json()['choices'][0]; gen=tok.decode(ch['token_ids']); s=extract.split_output(modelio.to_think(gen,harm,pre,tok.eos_token),None,'length' if ch['finish_reason']=='length' else 'stop')
            f.write(json.dumps(dict(id=r['id'],type=r['type'],arm=arm,k=k,model=a.model,finish=ch['finish_reason'],n_tokens=len(ch['token_ids']),cot=s['reasoning'],response=s['response'],cot_rule=s['cot_rule'],raw=gen))+'\n'); f.flush()
        await asyncio.gather(*(one(*j) for j in jobs))
asyncio.run(main())
