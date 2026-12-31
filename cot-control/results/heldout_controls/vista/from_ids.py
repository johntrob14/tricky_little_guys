"""Token-id outputs of the Vista runs -> rows as sample_chat.py writes them.   ../../rl/.venv/bin/python vista/from_ids.py SRC_DIR OUT_ROOT   (SRC/NAME.w1.jsonl -> OUT/others/NAME.jsonl, w2 -> OUT/alt/others)"""
import json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(H.parents[1]/'rl')]
import inkio
from cotswitch import extract
from transformers import AutoTokenizer
def think(g):
    try: return inkio.to_think(g)
    except AssertionError:  # several messages in one turn: all thinking messages are the CoT, all text messages the response
        P=[m for m in re.split(r'<\|end_message\|>',g.replace('<|message_model|>','')) if m]; c=[m[len('<|content_thinking|>'):] for m in P if m.startswith('<|content_thinking|>')]; r=[m[len('<|content_text|>'):] for m in P if m.startswith('<|content_text|>')]
        assert len(c)+len(r)==len(P) and '<|' not in ''.join(c+r),g[:300]; print('  several messages:',len(c),'thinking,',len(r),'text'); return '<think>'+'\n'.join(c)+'</think>'+'\n'.join(r)
S,R=map(Path,sys.argv[1:3]); ds=AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-V4.1-Flash-1017'); ink=inkio.Tok()
for p in sorted(S.glob('*.w[12].jsonl')):
    n,w=p.name[:-9],p.name[-8:-6]; d=n.startswith('ds'); tok=ds if d else ink; o=R/('others' if w=='w1' else 'alt/others')/f'{n}.jsonl'; o.parent.mkdir(parents=True,exist_ok=True); seen=set(); no=0
    with open(o,'w') as f:
        for x in map(json.loads,open(p)):
            k=(x['id'],x['arm'],x['k'])
            if k in seen: continue
            seen.add(k); raw=tok.decode(x['ids']); fin='length' if x['finish']=='length' else 'stop'
            g=raw
            for e in (tok.eos_token if d else inkio.STOP,): g=g[:-len(e)] if g.endswith(e) else g
            s=extract.split_output('<think>'+g if d else think(g),None,fin); no+=not s['reasoning']
            f.write(json.dumps(dict(id=x['id'],type=x['type'],arm=x['arm'],k=x['k'],model=n,finish=x['finish'],n_tokens=len(x['ids']),cot=s['reasoning'],response=s['response'],cot_rule=s['cot_rule'],raw=raw))+'\n')
    print(n,w,len(seen),'rows, empty thinking',no,flush=True)
