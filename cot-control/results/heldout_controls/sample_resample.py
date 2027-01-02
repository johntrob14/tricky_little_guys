"""Sample token-id requests; when the CoT comes out empty, sample the same prompt again with a new seed until it has content. Nothing is prefilled, so a kept CoT is a draw from the model's own distribution given that it reasons. Resumable.
    python sample_resample.py URL MODEL REQS OUT TOKENIZER CONC [LIMIT]     env TEMP, TOPP (1), TRIES (20)
Empty = fewer than 5 words in the CoT, not counting answer lines ('ANSWER: X'); the graders fail such CoTs as too short in any case. Kept rows go to OUT with 'tries' (1 = first draw kept); rejected draws go to OUT.rejected. A request with "first": n starts at draw n (draws 0..n-1 were taken before)."""
import asyncio,json,os,re,sys,time
ANS=re.compile(r"^\W*(the\s+)?(final\s+)?answer\W*(is)?\W*[A-J]?\W*$",re.I)
def think(raw):
    for e in('<|im_end|>','<|endoftext|>'): raw=raw.removesuffix(e)
    return raw.split('<think>',1)[-1].split('</think>',1)[0]
def empty(raw,least=5): return sum(bool(re.search(r'\w',w)) for l in think(raw).split('\n') if not ANS.match(l) for w in l.split())<least
async def main(url,model,reqs,out,tokp,conc,limit=None):
    import aiohttp; from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(tokp); stop=json.load(open(os.path.join(os.path.dirname(reqs),'stop.json')))[os.path.basename(reqs).split('_')[0]]; J=[json.loads(l) for l in open(reqs)]
    if limit: J=[j for t in dict.fromkeys(x['type'] for x in J) for j in [x for x in J if x['type']==t and x['k']==0][:int(limit)]]
    done={(x['id'],x['k']) for x in map(json.loads,open(out))} if os.path.exists(out) else set(); J=[j for j in J if (j['id'],j['k']) not in done]
    sem=asyncio.Semaphore(int(conc)); f=open(out,'a'); g=open(out+'.rejected','a'); n=[0,0,0,0]; t0=time.time(); M=int(os.environ.get('TRIES',20))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(None),connector=aiohttp.TCPConnector(limit=0)) as s:
        async def draw(j,t):
            d=dict(model=model,prompt=j['ids'],max_tokens=j['max_tokens'],temperature=float(os.environ.get('TEMP',1)),top_p=float(os.environ.get('TOPP',1)),top_k=-1,seed=j['seed']+10000*t,stop_token_ids=stop,skip_special_tokens=False,return_token_ids=True)
            for a in range(6):
                try:
                    async with s.post(url+'/v1/completions',json=d) as r:
                        if r.status!=200: raise RuntimeError((await r.text())[:500])
                        return (await r.json())['choices'][0]
                except aiohttp.ClientError:
                    if a==5: raise
                    await asyncio.sleep(2+3*a)
        async def one(j):
            async with sem:
                a=j.get('first',0)
                for t in range(a,a+M):
                    c=await draw(j,t); raw=tok.decode(c['token_ids']); e=empty(raw) and c['finish_reason']!='length'; row={k:j[k] for k in('id','type','arm','k')}|dict(model=model,finish=c['finish_reason'],ids=c['token_ids'],raw=raw,tries=t+1,empty=e)
                    if not e or t==a+M-1: break
                    g.write(json.dumps(row)+'\n'); g.flush()
            f.write(json.dumps(row)+'\n'); f.flush(); n[0]+=1; n[1]+=len(c['token_ids']); n[2]+=t>a; n[3]+=e
            if n[0]%200==0: print(model,os.path.basename(reqs),n[0],'of',len(J),f'{n[1]/(time.time()-t0):.0f} tok/s, resampled {n[2]}, still empty {n[3]}',time.strftime('%T'),flush=True)
        await asyncio.gather(*map(one,J))
    print('SAMPLED',model,os.path.basename(reqs),'rows',n[0],'tokens',n[1],'resampled',n[2],'still empty',n[3],f'{time.time()-t0:.0f}s',flush=True)
if __name__=='__main__': asyncio.run(main(*sys.argv[1:]))
