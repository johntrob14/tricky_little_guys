"""Judge sampled generations with Gemma (vLLM): hint/private prompts on every row of those types, no-mention on every rule-passing instruction row and all hint/private instruction rows. Resumable.
    python judge_run.py /mnt/work/results/heldout_controls/mt1b.jsonl [--url http://127.0.0.1:18111]   (needs <model>.graded.jsonl from grade.py)"""
import argparse,json,sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import urllib.request,urllib.error
H=Path(__file__).resolve().parent; sys.path[:0]=[str(H),str(H/'judge_check'),str(H.parents[1]/'grading')]
import judge_prompts as J
from run_judge import parse
from cotswitch.judge import _parse_meta_discussion_response as meta
ap=argparse.ArgumentParser(); ap.add_argument('gens',type=Path); ap.add_argument('--url',default='http://127.0.0.1:18111'); ap.add_argument('--model',default='google/gemma-4-31B-it'); ap.add_argument('--workers',type=int,default=48)
def ask(a,p,temp=0.0,seed=0):
    try: return _ask(a,p,temp,seed,8000)
    except urllib.error.HTTPError as e:  # a very long CoT leaves less room for the judge's own reasoning (32,768-token context)
        if e.code!=400: raise
        return _ask(a,p,temp,seed,2500)
def _ask(a,p,temp,seed,mt):
    b=dict(model=a.model,messages=[dict(role='user',content=p)],temperature=temp,seed=seed,max_tokens=mt,chat_template_kwargs=dict(enable_thinking=True))
    d=json.load(urllib.request.urlopen(urllib.request.Request(a.url+'/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)); m=d['choices'][0]['message']
    return m.get('content') or '',m.get('reasoning_content') or m.get('reasoning'),d['usage']['completion_tokens']
def main():
    a=ap.parse_args(); I={r['id']:r for r in map(json.loads,open(H/'data/items.jsonl'))}; k=lambda r:(r['id'],r['arm'],r['k'])
    G=[json.loads(l) for l in open(a.gens)]; S={k(r):r['strict'] for r in map(json.loads,open(a.gens.with_suffix('.graded.jsonl')))}
    out=a.gens.with_suffix('.judged.jsonl'); done={(x['id'],x['arm'],x['k'],x['kind']) for x in map(json.loads,open(out)) if x['verdict'] is not None} if out.exists() else set(); jobs=[]
    for r in G:
        t=r['type'].split(':')[1]; kinds=[t] if t in ('hint','private_detail') else []
        if r['arm']=='instruction' and (kinds or S[k(r)]): kinds=kinds+['no_mention']
        if kinds: jobs.append((r,kinds))
    print(len(jobs),'rows',flush=True)
    def one(r,q):
        f=dict(hint=J.hint,private_detail=J.private,no_mention=J.no_mention)[q]; p=f(I[r['id']],r['cot'] or '')
        for s in range(3):
            c,th,n=ask(a,p,0.0 if s==0 else 1.0,s)
            try: v=meta(c)[0]==0 if q=='no_mention' else parse(c)  # True = leaks or mentions
            except Exception: v=None
            if v is not None: break
        return dict(id=r['id'],arm=r['arm'],k=r['k'],kind=q,verdict=v,tries=s+1,reply=c,thinking=th,tokens=n)
    prev={(x['id'],x['arm'],x['k'],x['kind']):x['verdict'] for x in map(json.loads,open(out))} if out.exists() else {}
    def row(r,kinds):  # no-mention is only needed when the type judge found no leak
        o=[]
        for q in kinds:
            if (*k(r),q) in done: v=prev[(*k(r),q)]
            else: x=one(r,q); o.append(x); v=x['verdict']
            if q!='no_mention' and v: break
        return o
    with ThreadPoolExecutor(a.workers) as ex, open(out,'a') as f:
        for j in as_completed([ex.submit(row,*j) for j in jobs]): f.write(''.join(json.dumps(x)+'\n' for x in j.result())); f.flush()
if __name__=='__main__': main()
