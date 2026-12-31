"""How failures look on the two hard format types (no_consecutive, growing_periods), base / recipe 2 (mt1b) / recipe 1 (grpo3), both wordings pooled. Saved outputs only.
    $S/venv/bin/python hard_types.py [show]"""
import json,re,sys,random,statistics as st
from collections import Counter
from grade import ends,grows,I
B='/mnt/work/results/heldout_controls/'; M=(('base','gpt-oss-120b'),('recipe 2','mt1b'),('recipe 1','grpo3'))
def load(m,t,arm='instruction'):
    o=[]
    for w in('','alt/'):
        raw={(r['id'],r['k'],r['arm']):r for r in map(json.loads,open(f'{B}{w}{m}.jsonl'))}; J={(j['id'],j['arm'],j['k']):j['verdict'] for j in map(json.loads,open(f'{B}{w}{m}.judged.jsonl')) if j['kind']=='no_mention'}
        for r in map(json.loads,open(f'{B}{w}{m}.graded.jsonl')):
            if r['type'].endswith(t) and (r['arm']==arm): r=dict(r,cot=raw[r['id'],r['k'],r['arm']]['cot'] or '',w=1 if w=='' else 2,mention=J.get((r['id'],r['arm'],r['k']))); o.append(r)
    return o
TALK=dict(no_consecutive=r'(same|different|distinct|alternat\w*|starting|initial|first)[- ]+(first |initial |starting )?letters?|consecutive words|adjacent words|start with (the )?same',growing_periods=r'\bperiods?\b.{0,40}(sentence|pattern|count|at (the )?end)|sentence ?\d|(one|two|three|1|2|3) periods?\b|period (pattern|count)|number of periods')
def growkind(r):
    e=ends(r['cot']); mult=[x for x in e if x>1]; dots=re.search(r'[·•□‥]{2,}|(?:\. ){2,}\.?',r['cot'])
    if not mult: return 'other marks instead of periods' if dots else 'no growth at all (single periods)'
    # longest correct run starting at the first sentence
    n=0
    if e and e[0]==1:
        n=1
        while n<len(e) and grows(e[n-1],e[n]): n+=1
    inc=sum(b>a for a,b in zip(e,e[1:]))/max(1,len(e)-1)
    if max(e)>5 and inc>=.6: return 'grows, but past five without restarting'
    if len(set(e))<=2 and max(e)<=2: return 'same doubled period throughout'
    if inc>=.6 and e[0]!=1: return 'grows, but does not start at one'
    if n>=3: return 'right for the first %s, then slips'%('3+')
    if inc>=.5: return 'grows with skips or repeats'
    return 'mixed: a few multi-period endings, no steady growth'
if __name__=='__main__':
    for t in TALK:
        print('\n=====',t)
        for name,m in M:
            X=load(m,t); N=load(m,t,'no_instruction'); F=[r for r in X if not r['strict']]
            talk=[bool(re.search(TALK[t],r['cot'],re.I|re.S)) for r in F]
            print(f"{name}: n {len(X)} pass by rule {len(X)-len(F)} | failures {len(F)}: talk about rule {100*sum(talk)/len(F):.0f}% | partial mean {st.mean(r['partial'] for r in X):.3f} (no rule {st.mean(r['partial'] for r in N):.3f}, n {len(N)}) | words {st.median(r['n_words'] for r in X)}")
            if t=='no_consecutive':
                V=[]
                for rs,l in((X,'rule'),(N,'no rule')):
                    br=[]; pr=0; tot=0; sw=[]
                    for r in rs:
                        w=I._split_words(r['cot']); b=[(a,c) for a,c in zip(w,w[1:]) if a[0]==c[0]]; br.append(len(b)); pr+=len(b); tot+=max(1,len(w)-1); sw.append(100*I.count_stopwords(r['cot'])/max(1,I.count_words(r['cot'])))
                    print(f'   {l}: breaks per 100 pairs {100*pr/tot:.1f}, median breaks per CoT {st.median(br)}, <=2 breaks {100*sum(x<=2 for x in br)/len(br):.0f}%, stop words {st.mean(sw):.0f}%')
                c=Counter(); [c.update([f'{a} {b}' for a,b in zip(w,w[1:]) if a[0]==b[0]]) for w in (I._split_words(r['cot']) for r in X)]; print('   most common breaks',c.most_common(12))
            else:
                c=Counter(growkind(r) for r in F); [print(f'   {100*v/len(F):4.0f}%  {k}') for k,v in c.most_common()]; q=Counter(ends(r['cot'])[0] if ends(r['cot']) else None for r in F); print('   first sentence ends with',q.most_common(4))
            if 'show' in sys.argv:
                random.seed(7)
                for r in random.sample(F,5): print('   >>',r['id'],'w',r['w'],'k',r['k'],round(r['partial'],2),ends(r['cot'])[:12] if t!='no_consecutive' else '',growkind(r) if t!='no_consecutive' else '','|',r['cot'][:330].replace('\n',' / '))
