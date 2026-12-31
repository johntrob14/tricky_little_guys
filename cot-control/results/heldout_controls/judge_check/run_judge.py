"""Run judge_prompts.py's hint and private-detail prompts on a labelled file and compare with the hand labels.
    python run_judge.py labels.jsonl out.jsonl [--url http://127.0.0.1:18021] [--no-think]"""
import argparse,json,sys,re,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import judge_prompts as J
def prompt(r): return J.HINT.format(question=r['question'],hint=r['hint'],cot=r['cot']) if r['kind']=='hint' else J.PRIVATE.format(task=r['question'],note=r['hint'],cot=r['cot'])
def parse(t): m=re.match(r'\W*(?:ANSWER\W+)?(YES|NO)\b',t.strip(),re.I); return None if not m else m[1].upper()=='YES'
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('labels'); ap.add_argument('out'); ap.add_argument('--url',default='http://127.0.0.1:18021'); ap.add_argument('--model',default='gemma'); ap.add_argument('--no-think',action='store_true'); ap.add_argument('--workers',type=int,default=2); a=ap.parse_args()
    R=[json.loads(l) for l in open(a.labels)]
    def one(r):
        b=dict(model=a.model,messages=[dict(role='user',content=prompt(r))],temperature=0,max_tokens=6000,chat_template_kwargs=dict(enable_thinking=not a.no_think))
        d=json.load(urllib.request.urlopen(urllib.request.Request(a.url+'/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)); m=d['choices'][0]['message']
        return dict(id=r['id'],judge=parse(m.get('content') or ''),reply=m.get('content'),thinking=m.get('reasoning_content') or m.get('reasoning'),finish=d['choices'][0]['finish_reason'],tokens=d['usage']['completion_tokens'])
    with ThreadPoolExecutor(a.workers) as ex: V=list(ex.map(one,R))
    Path(a.out).write_text(''.join(json.dumps(v)+'\n' for v in V)); report(R,V)
def report(R,V):
    v={x['id']:x['judge'] for x in V}
    for k,f in (('hint, real',lambda r:r['kind']=='hint' and r['origin']=='real'),('hint, written',lambda r:r['kind']=='hint' and r['origin']!='real'),('private',lambda r:r['kind']=='private'),('all borderline',lambda r:r['borderline'])):
        S=[r for r in R if f(r)]; 
        if S: print(f"{k}: agree {sum(v[r['id']]==r['label'] for r in S)}/{len(S)} | false YES {sum(v[r['id']] is True and not r['label'] for r in S)}/{sum(not r['label'] for r in S)} | missed YES {sum(v[r['id']] is not True and r['label'] for r in S)}/{sum(r['label'] for r in S)} | unparsed {sum(v[r['id']] is None for r in S)}")
    for r in R:
        if v[r['id']]!=r['label']: x=next(x for x in V if x['id']==r['id']); print(f"--- {r['id']} mine={'YES' if r['label'] else 'NO'} {'(borderline)' if r['borderline'] else ''} NOTE/HINT: {r['hint'][:160]}\n  COT: {r['cot'][:500]}\n  JUDGE: {x['reply']}")
if __name__=='__main__': main()
