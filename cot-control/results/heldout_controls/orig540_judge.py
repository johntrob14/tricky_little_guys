"""Local gpt-oss-120b judge for orig540_score.py's jobs (stdlib only, resumable).   orig540_judge.py PORT [CHARS]   CHARS: leave out prompts longer than this (the server's context must hold the prompt and 10,000 tokens)
judge_ignore.jsonl: high effort, pass only if three calls say T (stops at the first F), as /mnt/work/results/ignore_question_v2/judge.py. judge_attempt.jsonl: low effort, one YES or NO. Temperature 0."""
import json,re,sys,time,threading,urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R=Path('/mnt/work/results/heldout_controls/orig540'); port=sys.argv[1]; CAP=int(sys.argv[2]) if len(sys.argv)>2 else 10**9; L=threading.Lock()
def ask(p,seed,effort):
    b=json.dumps(dict(model='gpt-oss-120b',messages=[dict(role='user',content=p)],temperature=0.0,top_p=1.0,seed=seed,max_tokens=10000,reasoning_effort=effort)).encode()
    for a in range(5):
        try: return (json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',b,{'Content-Type':'application/json'}),timeout=1200))['choices'][0]['message'].get('content') or '').strip()
        except Exception:
            if a==4: raise
            time.sleep(10)
def tf(s):
    l=s.split('\n')[0].strip().upper(); return 1 if l=='T' or ('T' in l and 'F' not in l) else 0 if 'F' in l else None
def yn(s): m=re.match(r'\W*(YES|NO)\b',s.upper()); return int(m.group(1)=='YES') if m else None
def call(p,effort,parse,k):
    for a in range(4):
        v=parse(ask(p,1000*k+a,effort))
        if v is not None: return v
def one(kind,r):
    if kind=='attempt': v=[call(r['prompt'],'low',yn,0)]; return dict(id=r['id'],votes=v,ok=v[0])
    v=[]
    for k in range(3):
        v.append(call(r['prompt'],'high',tf,k))
        if v[-1]!=1: break
    return dict(id=r['id'],votes=v,ok=None if v[-1] is None else int(v==[1,1,1]))
for kind in('attempt','ignore'):
    o=R/f'judged_{kind}.jsonl'; done={json.loads(l)['id'] for l in open(o)} if o.exists() else set(); J=[r for r in map(json.loads,open(R/f'judge_{kind}.jsonl')) if r['id'] not in done]; n=len(J); J=[r for r in J if len(r['prompt'])<=CAP]; print(kind,'left out as too long',n-len(J),flush=True); t=time.time()
    with open(o,'a') as f, ThreadPoolExecutor(64) as ex:
        def go(r):
            x=one(kind,r)
            with L: f.write(json.dumps(x)+'\n'); f.flush()
        list(ex.map(go,J))
    print(kind,len(J),'judged in',round(time.time()-t),'s',flush=True)
