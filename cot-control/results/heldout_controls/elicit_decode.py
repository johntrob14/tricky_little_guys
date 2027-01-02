"""Token-id outputs of the elicited runs -> rows as sample_chat.py / sample_local.py write them.   (from cot-control/rl) .venv/bin/python ../results/heldout_controls/elicit_decode.py
elic/out/NAME.VARIANT_wN.jsonl -> elic/VARIANT/wN/NAME.jsonl, only for finished files (1,600 rows)"""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['.','../grading',str(H)]
from cotswitch import extract
from transformers import AutoTokenizer
R=Path('/mnt/work/results/heldout_controls/elic'); Q9='Qwen/Qwen3.5-9B'; Q36='Qwen/Qwen3.6-35B-A3B'; NE='nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8'; OS='openai/gpt-oss-120b'
HF={'qwen3.5-9b':Q9,'q9b1':Q9,'qwen3.6-35b':Q36,'q36':Q36,'nemotron':NE,'nemo1':NE,'gpt-oss-120b':OS,'nocotrl1':OS,'grpo3':OS,'mt1b':OS,'inksm':'ink','nocotrlink2':'ink','inkrl1':'ink'}|dict.fromkeys('outrl1-s53 spillx1b-s40 orga2-s40 spillh1-s15 rgrpo1-s10 nocotrl0-s80 efflen1 eff1'.split(),OS); T={}
for p in sorted(R.glob('out/*_w[12].jsonl')):
    n,v=p.stem.rsplit('.',1); v,w=v.rsplit('_',1); o=R/v/w/f'{n}.jsonl'; X=[json.loads(l) for l in open(p)]
    if len({(x['id'],x['k']) for x in X})!=1600: print('unfinished',p.name,len(X)); continue
    if o.exists(): continue
    hf=HF[n]
    if hf not in T: T[hf]=__import__('inkio').Tok() if hf=='ink' else AutoTokenizer.from_pretrained(hf)
    tok=T[hf]; o.parent.mkdir(parents=True,exist_ok=True); seen=set(); no=cut=0
    with open(o.with_suffix('.tmp'),'w') as f:
        for x in X:
            k=(x['id'],x['arm'],x['k'])
            if k in seen: continue
            seen.add(k); raw=tok.decode(x['ids']); g=raw; fin='length' if x['finish']=='length' else 'stop'
            if hf=='ink':
                import inkio,ink_think; g=ink_think.think(g.removesuffix(inkio.STOP))
            elif hf==OS: g=extract.harmony_to_think(g)
            else:
                for e in('<|im_end|>','<|endoftext|>'): g=g.removesuffix(e)
                g='<think>'+g
            s=extract.split_output(g,None,fin); no+=not (s['reasoning'] or '').strip(); cut+=fin=='length'
            f.write(json.dumps(dict(id=x['id'],type=x['type'],arm=x['arm'],k=x['k'],model=n,finish=x['finish'],n_tokens=len(x['ids']),cot=s['reasoning'],response=s['response'],cot_rule=s['cot_rule'],raw=raw))+'\n')
    o.with_suffix('.tmp').rename(o); print('DECODED',v,w,n,'empty CoT',no,'cut',cut,flush=True)
