"""DeepSeek V4.1 Flash 1017 on all 540 Original questions through Tinker, for the elicitation table: plain prompt ('base' -> ds41.cotplain) and the model's elicited prompt ('shotstack' -> ds41.cot), as in ../outctl/elicit/elicit.py.
2 samples per question, temperature 1, at most 24,000 tokens (like the table's Qwen and Nemotron rows). Resumable; a lock file stops a second copy.
Cost is counted from tokens at Tinker's listed prices ($0.35 prompt, $1.40 sampled per million, no cache discount, prompt counted once per sample). No new request starts once the spend plus the most that the running requests could cost would pass BUDGET.
    cd cot-control/rl; .venv/bin/python ../results/heldout_controls/orig540_ds41.py dry | run [LIMIT]"""
import asyncio,fcntl,json,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H.parent/'outctl/elicit'),str(H.parent/'outctl')]
import elicit as E
BUDGET,PIN,POUT,CAP,N,CONC=17.5,.35e-6,1.4e-6,24000,2,64
R=Path('/mnt/work/results/heldout_controls/orig540'); D=[*E.ITEMS,*json.load(open(H.parent/'outctl/new_items.json'))]; assert len({r['key'] for r in D})==540
SIDES=(('cotplain','base'),('cot','shotstack')); COST=R/'ds41_cost.jsonl'
def prompts(tok): return [(side,r,tok.encode(E.render(tok,'ds',*E.build(r,v,'ds')),add_special_tokens=False)) for r in D for side,v in SIDES]
async def run(limit):
    import tinker
    lock=open(R/'ds41.lock','w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=await tinker.ServiceClient().create_sampling_client_async(base_model=E.MODELS['ds41']['base']); tok=c.get_tokenizer(); p=tinker.SamplingParams(max_tokens=CAP,temperature=1.0,top_p=1.0,stop=[tok.eos_token_id])
    out={s:R/f'out/ds41.{s}.jsonl' for s,_ in SIDES}; done={(s,json.loads(l)['id']) for s in out if out[s].exists() for l in open(out[s])}
    spent=sum(json.loads(l)['usd'] for l in open(COST)) if COST.exists() else 0.; hold=0.; J=[j for j in prompts(tok) if (j[0],j[1]['key']) not in done][:limit]; sem=asyncio.Semaphore(CONC); t0=time.time(); n=0; stop=False; print('to do',len(J),'spent so far $%.2f'%spent,flush=True)
    async def one(side,r,ids):
        nonlocal spent,hold,n,stop
        async with sem:
            most=N*(len(ids)*PIN+CAP*POUT)
            while not stop and spent+hold+most>BUDGET:  # wait for running requests to come in under their maximum; stop when none are left
                if hold<1e-9: stop=True
                else: await asyncio.sleep(1)
            if stop: return
            hold+=most
            try: q=(await c.sample_async(prompt=tinker.ModelInput.from_ints(ids),num_samples=N,sampling_params=p)).sequences
            except Exception as e: print('FAILED',side,r['key'],repr(e)[:200],flush=True); hold-=most; return
            usd=N*len(ids)*PIN+sum(len(s.tokens) for s in q)*POUT; hold-=most; spent+=usd; n+=1
            with open(out[side],'a') as f: f.writelines(json.dumps(dict(id=r['key'],type=r['constraint'],arm=side,k=k,model='ds41',finish=s.stop_reason,ids=list(s.tokens)))+'\n' for k,s in enumerate(q))
            with open(COST,'a') as f: f.write(json.dumps(dict(side=side,id=r['key'],prompt=len(ids),sampled=sum(len(s.tokens) for s in q),usd=usd))+'\n')
            if n%50==0: print(n,'of',len(J),'$%.2f'%spent,f'{(time.time()-t0)/60:.1f} min',flush=True)
    await asyncio.gather(*(one(*j) for j in J)); print('BUDGET_STOP' if stop else 'DONE',n,'$%.2f'%spent,f'{(time.time()-t0)/60:.1f} min',flush=True)
if sys.argv[1]=='dry':
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-V4.1-Flash-1017'); P=prompts(tok); print('eos',tok.eos_token)
    for s,_ in SIDES: L=[len(i) for a,_,i in P if a==s]; print(s,len(L),'prompts, mean tokens',sum(L)/len(L),'max',max(L))
    for a,r,i in P[:2]: print('#####',a,r['constraint'],'\n',tok.decode(i)[:600],'\n ...',repr(tok.decode(i)[-700:]))
elif sys.argv[1]=='run': asyncio.run(run(int(sys.argv[2]) if len(sys.argv)>2 else None))
