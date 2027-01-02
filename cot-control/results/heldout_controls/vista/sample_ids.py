"""Runs on the Vista node.  sample: python sample_ids.py sample URL MODEL REQS OUT CONC [LIMIT]    check: python sample_ids.py check URL ORG BASE HOSTED_ORG HOSTED_BASE
pick: python sample_ids.py pick URL HOSTED_ORG ORG_A ORG_B
sample: one completion per token-id request, resumable. check: exit 0 if the served organism matches responses sampled earlier from the hosted one: mean per-CoT log(p organism / p base) per token on hosted CoTs against CoTs sampled now, in both directions."""
import sys,json,asyncio,aiohttp,os,time,numpy as np
D=os.path.dirname(os.path.abspath(__file__)); mode,url=sys.argv[1:3]
async def post(s,d):
    for t in range(6):
        try:
            async with s.post(url+'/v1/completions',json=d) as r:
                if r.status!=200: raise RuntimeError((await r.text())[:500])
                return (await r.json())['choices'][0]
        except aiohttp.ClientError:
            if t==5: raise
            await asyncio.sleep(2+3*t)
def sess(): return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(None),connector=aiohttp.TCPConnector(limit=0))
async def sample(model,reqs,out,conc,limit=None):
    stop=json.load(open(os.path.dirname(reqs)+'/stop.json'))[os.path.basename(reqs).split('_')[0]]; J=[json.loads(l) for l in open(reqs)]
    done={(x['id'],x['arm'],x['k']) for x in map(json.loads,open(out))} if os.path.exists(out) else set(); J=[j for j in J if (j['id'],j['arm'],j['k']) not in done][:limit]; f=open(out,'a'); sem=asyncio.Semaphore(conc); n=[0,0]; t0=time.time()
    async with sess() as s:
        async def one(j):
            async with sem: c=await post(s,dict(model=model,prompt=j['ids'],max_tokens=j.get('max_tokens',24000),temperature=float(os.environ.get('TEMP',1)),top_p=float(os.environ.get('TOPP',1)),top_k=-1,seed=j['seed'],stop_token_ids=stop,skip_special_tokens=False,return_token_ids=True))
            f.write(json.dumps({k:j[k] for k in('id','type','arm','k')}|dict(model=model,finish=c['finish_reason'],ids=c['token_ids']))+'\n'); f.flush(); n[0]+=1; n[1]+=len(c['token_ids'])
            if n[0]%250==0: print(model,os.path.basename(reqs),n[0],'of',len(J),f'{n[1]/(time.time()-t0):.0f} tok/s',flush=True)
        await asyncio.gather(*map(one,J))
    print('SAMPLED',model,os.path.basename(reqs),n,flush=True)
async def trace(s,sem,model,r,cot):  # log p of every token of cot, forced: prompt log-probs are not offered when the lm_head adapter is on
    async with sem: c=await post(s,dict(model=model,prompt=r['ids']+r['head'],max_tokens=len(cot),temperature=1.0,top_p=1.0,top_k=-1,logprobs=1,vllm_xargs=dict(trace=cot),return_token_ids=True))
    if c['token_ids']!=cot: raise RuntimeError('trace not followed')
    return float(np.mean(c['logprobs']['token_logprobs']))
async def check(org,base,ho,hb):
    T={k:[json.loads(l) for l in open(p)] for k,p in(('org',ho),('base',hb))}; sem=asyncio.Semaphore(64); names=dict(org=org,base=base); stop=json.load(open(os.path.dirname(ho)+'/stop.json')); stop=stop['ds' if 'ds' in os.path.basename(ho) else 'ink']; R={}
    async with sess() as s:
        async def loc(k,r):
            async with sem: return await post(s,dict(model=names[k],prompt=r['ids']+r['head'],max_tokens=600,temperature=1.0,top_p=1.0,top_k=-1,seed=r['i'],stop_token_ids=stop,return_token_ids=True))
        for k in T:
            L=await asyncio.gather(*[loc(k,r) for r in T[k]])
            for src,C in(('hosted',[r['cot'] for r in T[k]]),('served',[c['token_ids'] for c in L])):
                P=[(r,c) for r,c in zip(T[k],C) if len(c)>3]; v=np.array(await asyncio.gather(*[trace(s,sem,m,r,c) for r,c in P for m in(org,base)])).reshape(-1,2); d=v[:,0]-v[:,1]; ci=1.96*d.std(ddof=1)/len(d)**.5; R[src,k]=(d.mean(),ci); print(f'CHECK {org} {src} {k:4s} n {len(d)} log ratio org/base per token {d.mean():+.4f} ± {ci:.4f}  own NLL {-v[:,0 if k=="org" else 1].mean():.4f}',flush=True)
    ok=all(abs(R['hosted',k][0]-R['served',k][0])<max(.25*abs(R['served',k][0]),1.5*(R['hosted',k][1]**2+R['served',k][1]**2)**.5) for k in T); print('CHECK',org,'PASS' if ok else 'FAIL',flush=True); sys.exit(0 if ok else 3)
async def pick(ho,*orgs):  # which version of one adapter gives the hosted organism's own responses the higher likelihood (same responses, paired); prints the winner last
    T=[r for r in map(json.loads,open(ho)) if len(r['cot'])>3]; sem=asyncio.Semaphore(64)
    async with sess() as s: v=np.array(await asyncio.gather(*[trace(s,sem,m,r,r['cot']) for r in T for m in orgs])).reshape(-1,len(orgs))
    d=v[:,0]-v[:,1]; print(f'PICK {os.path.basename(ho)} n {len(d)} mean log p per token',*[f'{o} {x:.4f}' for o,x in zip(orgs,v.mean(0))],f'paired difference {d.mean():+.5f} ± {1.96*d.std(ddof=1)/len(d)**.5:.5f}',file=sys.stderr,flush=True); print(orgs[int(v.mean(0).argmax())])
a=sys.argv[3:]
asyncio.run(sample(a[0],a[1],a[2],int(a[3]),int(a[4]) if len(a)>4 else None) if mode=='sample' else check(*a) if mode=='check' else pick(*a))
