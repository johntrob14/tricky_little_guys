"""Does a served organism behave like the hosted one? Uses responses that the hosted service sampled earlier (results/outctl/elicit/runs/*/base_test/gens.jsonl), no paid calls.
For CoTs from the hosted organism and CoTs sampled now from the served organism on the same prompts, mean per-CoT log(p_served organism / p_served base). Equal means = same distribution.
args: URL ORG_NAME BASE_NAME TOK HOSTED_ORG_RUN HOSTED_BASE_RUN"""
import sys,json,asyncio,aiohttp,numpy as np
from pathlib import Path
from transformers import AutoTokenizer
url,org,base,tk,hr,hb=sys.argv[1:]; tok=AutoTokenizer.from_pretrained(tk,trust_remote_code=True); R=Path('../outctl/elicit/runs')
rows={k:[json.loads(l) for l in open(R/r/'base_test/gens.jsonl')] for k,r in dict(org=hr,base=hb).items()}
def prompt(r):
    m=([dict(role='system',content=r['system'])] if r.get('system') else [])+[dict(role='user',content=r['user'])]; t=tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True)
    return t if t.rstrip().endswith('<think>') else t+'<think>\n'
CUT=600
async def main():
    sem=asyncio.Semaphore(int(__import__("os").environ.get("CC","24")))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(3600)) as s:
        async def post(d):
            async with sem:
                async with s.post(url+'/v1/completions',json=d) as r: assert r.status==200,await r.text(); return (await r.json())['choices'][0]
        async def lr(p,c):
            a=tok.encode(p,add_special_tokens=False); b=a+tok.encode(c,add_special_tokens=False)[:CUT]; o=[]
            for m in (org,base):
                x=(await post(dict(model=m,prompt=b,max_tokens=1,temperature=0,prompt_logprobs=0)))['prompt_logprobs']; o.append(np.array([x[i][str(b[i])]['logprob'] for i in range(len(a),len(b))]))
            return o[0],o[1]
        async def local(m,p,i):
            t=(await post(dict(model=m,prompt=p,max_tokens=CUT,temperature=1.0,top_p=1.0,top_k=-1,seed=i,skip_special_tokens=False)))['text']; return t.split('</think>')[0].strip()
        P={k:[prompt(r) for r in v] for k,v in rows.items()}; print(repr(P['org'][0][-300:]),'\n',repr(rows['org'][0]['out'][:200]))
        T={f'hosted {k}':[r['out'].strip() for r in v] for k,v in rows.items()}
        T['served org']=await asyncio.gather(*[local(org,p,i) for i,p in enumerate(P['org'])]); T['served base']=await asyncio.gather(*[local(base,p,i) for i,p in enumerate(P['base'])])
        for k,c in T.items():
            z=[(p,x) for p,x in zip(P[k.split()[1]],c) if x]; L=await asyncio.gather(*[lr(p,x) for p,x in z])
            d=np.array([(a-b).mean() for a,b in L]); nll=np.array([-(a if 'org' in k else b).mean() for a,b in L]); n=np.array([len(a) for a,_ in L]); se=lambda x:x.std(ddof=1)/len(x)**.5
            print(f'{k:12s} n {len(d)} tokens median {np.median(n):.0f}  log ratio org/base per token {d.mean():+.4f} ± {1.96*se(d):.4f}  own NLL {nll.mean():.4f} ± {1.96*se(nll):.4f}',flush=True)
asyncio.run(main())
