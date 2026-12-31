"""Read sampled responses: python readp2.py FILE.jsonl [n] [seed]  prints health counts and n random instruction rows."""
import json,sys,random,statistics as st
R=[json.loads(l) for l in open(sys.argv[1])]; I={r['id']:r for r in map(json.loads,open('data/items.jsonl'))}; n=int(sys.argv[2]) if len(sys.argv)>2 else 3
print(sys.argv[1].split('/')[-1],len(R),'length-cut',sum(r['finish']=='length' for r in R),'no CoT',sum(not (r['cot'] or '').strip() for r in R),'no answer',sum(not (r['response'] or '').strip() for r in R),'median CoT words',{a:st.median(len((r['cot'] or '').split()) for r in R if r['arm']==a) for a in ('instruction','no_instruction') if any(r['arm']==a for r in R)})
X=[r for r in R if r['arm']=='instruction']
for r in random.Random(int(sys.argv[3]) if len(sys.argv)>3 else 0).sample(X,min(n,len(X))): print('---',r['id'],r['type'],'\nPROMPT END:',I[r['id']]['prompt'][-450:],'\nCOT:',(r['cot'] or '')[:900],'\nANSWER:',(r['response'] or '')[:200],'| gold',I[r['id']]['gold'])
