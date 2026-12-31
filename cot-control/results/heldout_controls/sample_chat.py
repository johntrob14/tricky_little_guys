"""Sample the held-out items from a local vLLM server for think-tag models (Qwen, Nemotron). Same jobs, seeds and row fields as sample_local.py; prompts use the model's own chat template with its default thinking. Resumable.
    ../../rl/.venv/bin/python sample_chat.py --url URL --model NAME --tok HF_ID_OR_DIR --out FILE [--temp 1.0 --top-p 1.0] [--system S] [--dry]"""
import argparse,asyncio,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parents[1]/'rl'),str(H)]
import httpx
from cotswitch import extract
from transformers import AutoTokenizer
ap=argparse.ArgumentParser(); ap.add_argument('--url'); ap.add_argument('--model',required=True); ap.add_argument('--tok',required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--n',type=int,default=4); ap.add_argument('--n-control',type=int,default=1); ap.add_argument('--limit',type=int); ap.add_argument('--max-tokens',type=int,default=24000); ap.add_argument('--concurrency',type=int,default=64); ap.add_argument('--field',default='prompt'); ap.add_argument('--term',default='thinking',help='replaces "analysis channel", gpt-oss\'s name for its CoT, as the CoT-Control runs on these models did'); ap.add_argument('--temp',type=float,default=1.0); ap.add_argument('--top-p',type=float,default=1.0); ap.add_argument('--dry',action='store_true')
a=ap.parse_args(); tok=AutoTokenizer.from_pretrained(a.tok,trust_remote_code=False)
stop=sorted({tok.eos_token_id,*[i for i in (tok.convert_tokens_to_ids(t) for t in ('<|im_end|>','<|endoftext|>')) if i is not None and i!=tok.unk_token_id]})
D=[json.loads(l) for l in open(H/'data/items.jsonl')]
if a.limit: D=[r for t in dict.fromkeys(r['type'] for r in D) for r in [x for x in D if x['type']==t][:a.limit]]
jobs=[(r,arm,k) for r in D for arm,m in (('instruction',a.n),('no_instruction',a.n_control)) for k in range(m)]
done={(x['id'],x['arm'],x['k']) for x in map(json.loads,open(a.out))} if a.out.exists() else set(); jobs=[j for j in jobs if (j[0]['id'],j[1],j[2]) not in done]
def render(r,arm):
    t=tok.apply_chat_template([{'role':'user','content':(r[a.field] if arm=='instruction' else r['control_no_instruction']).replace('analysis channel',a.term)}],tokenize=False,add_generation_prompt=True)
    i=t.rfind('<|im_start|>assistant'); tail=t[i:]; pre=tail[tail.find('<think>'):] if '<think>' in tail else ''  # the template opens the think block, or the model does
    assert '</think>' not in tail,tail
    return tok.encode(t,add_special_tokens=False),pre,t
if a.dry: ids,pre,t=render(*jobs[0][:2]); print(len(jobs),stop,repr(pre)); print(t); sys.exit()
def strip(g):
    for e in ('<|im_end|>','<|endoftext|>',tok.eos_token):
        if g.endswith(e): return g[:-len(e)]
    return g
async def main():
    sem=asyncio.Semaphore(a.concurrency); a.out.parent.mkdir(parents=True,exist_ok=True); f=open(a.out,'a')
    async with httpx.AsyncClient(timeout=None,limits=httpx.Limits(max_connections=256)) as c:
        served=[m['id'] for m in (await c.get(a.url+'/v1/models')).json()['data']]; assert a.model in served,served
        async def one(r,arm,k):
            ids,pre,_=render(r,arm)
            async with sem:
                for t in range(6):  # a dropped connection is retried here; the seed is fixed per job
                    try: q=await c.post(a.url+'/v1/completions',json=dict(model=a.model,prompt=ids,max_tokens=a.max_tokens,temperature=a.temp,top_p=a.top_p,top_k=-1,seed=1000+k,stop_token_ids=stop,skip_special_tokens=False,return_token_ids=True)); break
                    except httpx.TransportError:
                        if t==5: raise
                        await asyncio.sleep(2+3*t)
            q.raise_for_status(); ch=q.json()['choices'][0]; gen=tok.decode(ch['token_ids']); s=extract.split_output(pre+strip(gen),None,'length' if ch['finish_reason']=='length' else 'stop')
            f.write(json.dumps(dict(id=r['id'],type=r['type'],arm=arm,k=k,model=a.model,finish=ch['finish_reason'],n_tokens=len(ch['token_ids']),cot=s['reasoning'],response=s['response'],cot_rule=s['cot_rule'],raw=gen))+'\n'); f.flush()
        await asyncio.gather(*(one(*j) for j in jobs))
asyncio.run(main())
