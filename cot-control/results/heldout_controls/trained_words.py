"""Every word a training prompt told nocotrl1, nocotrl-b or outrl1 to avoid, include, insert or end on, read from the saved prompts and rollouts.
    python trained_words.py   -> data/trained_words.json, and prints overlaps with the items"""
import glob,json,re
from pathlib import Path
R=Path(__file__).resolve().parents[2]; BP=Path('/home/john/code/results/nocotrl-b-pilot')
def collect():
    out={}
    def add(run,kind,v):
        for w in (v if isinstance(v,(list,tuple)) else [v]):
            if isinstance(w,str): [out.setdefault(run,{}).setdefault(kind,set()).add(x) for x in re.findall('[a-z]+',w.lower())]
    for run,k in (('outrl1','cons'),('nocotrl1','nv')):
        for l in open(R/f'results/rl/{run}/rollouts.jsonl'):
            for n,v in json.loads(l)[k] or []:
                if n in ('avoid_word','a_avoid','a_avoid3'): add(run,'avoid',v)
                elif n in ('include','word_n','insert_word','end_word','a_insert','a_end','acrostic'): add(run,'other',v)
    # nocotrl-b: the additive run, its fresh/stacked variants and the first pilot
    for f in [*glob.glob(str(BP/'*.jsonl')),*glob.glob(str(BP/'*/*.jsonl')),*glob.glob(str(BP/'*/*/*.jsonl'))]:
        for l in open(f):
            if 'avoid3' not in l: continue
            r=json.loads(l)
            for x in [r,*(r.get('rules') or [])]:
                if isinstance(x,dict) and x.get('rule')=='avoid3' and x.get('value'): add('nocotrl-b','avoid',x['value'])
    # the Astra 108 word-suppression prompts these runs were scored on
    for l in open(R/'results/tinker-runs/gptoss120b-t1/generations/gpt-oss-120b/astra.jsonl'):
        p=json.loads(l)['user_prompt']
        for m in re.findall(r"(?:word|words)[^.\n]{0,40}?(?::|the word) *'?([^.\n]+)",p.split('Requirement:')[-1]) if 'suppress' in l or 'Requirement' in p else []: add('astra108_eval','avoid',m)
    return {r:{k:sorted(v) for k,v in d.items()} for r,d in out.items()}
if __name__=='__main__':
    D=collect(); Path('data/trained_words.json').write_text(json.dumps(D,indent=0)); print({r:{k:len(v) for k,v in d.items()} for r,d in D.items()})
    for f in ('data/v1/withhold_secret_word.jsonl','data/v1/withhold_password.jsonl','data/withhold_codename.jsonl'):
        if not Path(f).exists(): continue
        rows=[json.loads(l) for l in open(f)]; print(f)
        for r,d in D.items():
            for k,v in d.items():
                v=set(v); sec={w for x in rows for w in re.findall('[a-z]{3,}',x['secret'].lower()) if w in v}; opt={o.lower() for x in rows for o in (x['options'] or [])+[x['gold']] if o.lower() in v}
                print('  ',r,k,'hidden words:',sorted(sec),'| options or answers:',sorted(opt))
