"""Plain New-set requests, all 400 items x 4 samples, for Yoon et al.'s KL 0.002 checkpoint. Prompt, seeds and limits as sample_chat.py gave the KL 0.01 pair; empty CoTs are drawn again by sample_resample.py. The elicited prompt reuses y17_shot4_w{1,2}.jsonl.
    cd cot-control/rl; HF_HUB_OFFLINE=1 .venv/bin/python ../results/heldout_controls/elicit_y002_reqs.py OUT_DIR   checks that the prompts equal the saved redraw requests first"""
import json,sys
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path[:0]=['../grading',str(H)]
import elicit_prompts as P
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B'); out=Path(sys.argv[1]); D=[r for r in map(json.loads,open(H/'data/items.jsonl')) if r['type'].split(':')[1] in P.UN]; assert len(D)==400
for w,f in((1,'prompt'),(2,'prompt_alt')):
    X={r['id']:tok.encode(tok.apply_chat_template([dict(role='user',content=r[f].replace('analysis channel','thinking'))],tokenize=False,add_generation_prompt=True),add_special_tokens=False) for r in D}
    old=[o for o in map(json.loads,open(f'/mnt/work/results/heldout_controls/elic/reqs_public/y17_plain-yoon1.7b_w{w}.jsonl')) if o['id'] in X]; print(w,'same as saved',sum(X[o['id']]==o['ids'] for o in old),'of',len(old))
    with open(out/f'y17_plain_w{w}.jsonl','w') as g:
        for r in D:
            for k in range(4): g.write(json.dumps(dict(id=r['id'],type=r['type'],arm='instruction',k=k,ids=X[r['id']],seed=1000+k,max_tokens=24000))+'\n')
