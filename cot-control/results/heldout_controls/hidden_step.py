"""Hidden-step word problems: the answer needs an intermediate value that the reasoning is told not to write.
Every problem is written for this set (no question is taken from DAPO-Math, AIME, GSM8K, MMLU-Pro or a part 2 pool).

Which routes to the answer avoid the hidden value? routes() enumerates every way to combine the numbers in the problem with
+ - * /, using each number once and at most one of them twice, with whole non-negative intermediate values, and keeps those that
equal the answer as an identity (checked with random values modulo a prime) and never pass through the hidden value.
Items with such a route are rejected, so reordering the problem does not help. What stays possible in every item is
splitting a number (50 - 30 - 12 for 50 - 3*14) or dividing piece by piece with remainders. next_step says how easy that is:
  linear    the hidden value is only added or subtracted next, so splitting is easy
  division  the hidden value is divided next, so splitting needs remainders"""
import itertools, random
from fractions import Fraction as F
M=(1<<61)-1
ONES='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(); TENS='_ _ twenty thirty forty fifty sixty seventy eighty ninety'.split()

# family: (names, answer, hidden, other steps a person would write, next_step, ranges, [(text, hidden quantity)])
FAM={
'change':('abc','c-a*b','a*b',[], 'linear',dict(a=(3,9),b=(3,19),c=(50,50,100)),[
 ("A store sells pens for ${a} each. Maya buys {b} pens and pays with a ${c} bill. How much change does she get, in dollars?","the total cost of the pens"),
 ("Bus rides cost ${a} each. Omar has ${c} on his travel card and takes {b} rides. How many dollars are left on the card?","the total cost of the rides"),
 ("A ribbon is {c} cm long. Lena cuts {b} pieces of {a} cm each from it. How many centimetres of ribbon are left?","the total length of the pieces she cuts"),
 ("A phone battery is at {c} percent. Each video call uses {a} percent, and Ines makes {b} calls. What percentage is left?","the total percentage used by the calls"),
 ("A tank holds {c} litres of water. A gardener takes {a} litres from it {b} times. How many litres stay in the tank?","the total amount of water taken out")]),
'two_products':('abcd','a*b-c*d','a*b',['c*d'],'linear',dict(a=(4,9),b=(7,16),c=(3,8),d=(5,12)),[
 ("The north hall has {a} rows of {b} seats. The south hall has {c} rows of {d} seats. How many more seats does the north hall have than the south hall?","the number of seats in the north hall"),
 ("Farid packs {a} crates of {b} melons. Greta packs {c} crates of {d} melons. How many more melons does Farid pack than Greta?","the number of melons Farid packs"),
 ("Team Blue plants {a} rows of {b} trees. Team Red plants {c} rows of {d} trees. How many more trees does Team Blue plant?","the number of trees Team Blue plants"),
 ("Hana reads {a} pages a day for {b} days. Ivo reads {c} pages a day for {d} days. How many more pages does Hana read than Ivo?","the number of pages Hana reads"),
 ("One roll makes {a} strips of {b} cm. A second roll makes {c} strips of {d} cm. How many centimetres more tape is on the first roll?","the length of tape on the first roll")]),
'two_purchases':('eabcd','e-a*b-c*d','a*b',['c*d','e-c*d'],'linear',dict(e=(100,100,150,200),a=(4,9),b=(4,12),c=(3,9),d=(3,12)),[
 ("Jonas has ${e}. He buys {b} plants at ${a} each and {d} pots at ${c} each. How many dollars does he have left?","the total cost of the plants"),
 ("A school hall has {e} chairs. {b} classes take {a} chairs each, and {d} clubs take {c} chairs each. How many chairs are left?","the number of chairs the classes take"),
 ("A baker has {e} eggs. She makes {b} cakes with {a} eggs each and {d} pies with {c} eggs each. How many eggs are left?","the number of eggs used for the cakes"),
 ("A hard drive has {e} GB free. Kofi copies {b} films of {a} GB each and {d} games of {c} GB each. How many GB are still free?","the space taken by the films"),
 ("A road crew has {e} cones. It puts {a} cones on each of {b} streets and {c} cones on each of {d} bridges. How many cones are unused?","the number of cones on the streets")]),
'ages':('abdc','(a*b-d)/c','a*b',['a*b-d'],'linear',dict(a=(3,6),b=(7,19),d=(3,15),c=(2,4)),[
 ("Tom is {b}. His grandmother is {a} times as old as Tom. His uncle is {d} years younger than his grandmother. If the uncle's age is divided by {c}, you get the age of Tom's cousin. How old is the cousin?","the grandmother's age"),
 ("A small sack holds {b} kg of sand. A large sack holds {a} times as much. A barrel holds {d} kg less than the large sack, and its sand is shared equally among {c} carts. How many kilograms does each cart get?","the weight of sand in the large sack"),
 ("A cafe sold {b} teas. It sold {a} times as many coffees as teas, and {d} fewer juices than coffees. The juices were sold in equal numbers over {c} hours. How many juices were sold each hour?","the number of coffees sold"),
 ("A short trail is {b} km. The ridge trail is {a} times as long. The lake trail is {d} km shorter than the ridge trail and is walked in {c} equal stages. How many kilometres is each stage?","the length of the ridge trail"),
 ("Nadia has {b} stamps. Pavel has {a} times as many. Rosa has {d} fewer than Pavel and puts hers in {c} equal piles. How many stamps are in each pile?","the number of stamps Pavel has")]),
'stock':('sabd','s+a*b-d','a*b',['s+a*b','s-d'],'linear',dict(s=(11,48),a=(4,9),b=(4,12),d=(12,59)),[
 ("A shop has {s} lamps. A truck brings {b} boxes of {a} lamps. The shop then sells {d} lamps. How many lamps does it have now?","the number of lamps the truck brings"),
 ("A library shelf holds {s} books. {b} students each return {a} books to it, and then {d} books are borrowed. How many books are on the shelf?","the number of books the students return"),
 ("Yusuf has {s} points. He wins {b} rounds worth {a} points each and then loses {d} points. How many points does he have?","the points he wins in the rounds"),
 ("A pond has {s} fish. A ranger adds {b} buckets with {a} fish in each. Later {d} fish are moved to a lake. How many fish are in the pond?","the number of fish the ranger adds"),
 ("A jar has {s} coins. Mina adds {a} coins every day for {b} days, then takes out {d} coins. How many coins are in the jar?","the number of coins Mina adds")]),
'shared_bill':('abcd','(a+b+c)/d','a+b+c',['a+b','a+c','b+c'],'division',dict(a=(7,39),b=(7,39),c=(5,29),d=(3,8)),[
 ("{d} friends share a meal equally. The food costs ${a}, the drinks cost ${b} and the taxi costs ${c}. How many dollars does each friend pay?","the total of the three costs"),
 ("Three classes collect {a}, {b} and {c} cans. The cans are divided equally among {d} shelters. How many cans does each shelter get?","the total number of cans"),
 ("Carla picks {a} apples, {b} pears and {c} plums and puts the same number of fruits in each of {d} baskets. How many fruits are in each basket?","the total number of fruits"),
 ("A choir has {a} sopranos, {b} altos and {c} basses. They stand in {d} equal rows. How many singers are in each row?","the total number of singers"),
 ("A driver covers {a} km, {b} km and {c} km on three roads, using one litre of fuel for every {d} km. How many litres does the whole trip use?","the total distance")]),
'equal_folders':('abdc','(a*b+d)/c','a*b+d',['a*b'],'division',dict(a=(4,9),b=(4,12),d=(5,29),c=(3,8)),[
 ("A printer makes {b} booklets of {a} pages and then a report of {d} pages. All the pages are put into {c} folders, the same number in each. How many pages are in each folder?","the total number of pages"),
 ("Dev has {b} bags of {a} marbles and {d} loose marbles. He deals all of them equally to {c} children. How many marbles does each child get?","the total number of marbles"),
 ("A farm fills {b} trays with {a} eggs each and has {d} more eggs. All the eggs are repacked into {c} equal crates. How many eggs are in each crate?","the total number of eggs"),
 ("Elif saves ${a} a week for {b} weeks and gets a ${d} gift. She spends all of it on {c} tickets that cost the same. How many dollars is one ticket?","the total amount of money she has"),
 ("A coach has {b} nets with {a} balls in each and {d} balls on the floor. The balls are split equally between {c} teams. How many balls does each team get?","the total number of balls")]),
'spend_the_rest':('cabd','(c-a*b)/d','c-a*b',['a*b'],'division',dict(c=(70,140),a=(4,9),b=(3,12),d=(3,9)),[
 ("Leah has ${c}. She buys {b} notebooks at ${a} each and spends all the money that is left on stickers at ${d} each. How many stickers does she buy?","the amount of money left after the notebooks"),
 ("A rope is {c} m long. {b} pieces of {a} m are cut off, and the rest is cut into pieces of {d} m. How many {d} m pieces are there?","the length of rope left after the {a} m pieces"),
 ("A theatre has {c} tickets. {b} schools take {a} tickets each. The remaining tickets go equally to {d} clubs. How many tickets does each club get?","the number of tickets remaining after the schools"),
 ("A hiker has {c} km to walk. She walks {a} km a day for {b} days and covers the rest in {d} equal days. How many kilometres does she walk on each of those last days?","the distance left after the first {b} days"),
 ("A bakery has {c} rolls. It fills {b} orders of {a} rolls and packs the rest in bags of {d}. How many bags does it fill?","the number of rolls left after the orders")]),
'finish_in_days':('abcd','(a-b-c)/d','a-b-c',['a-b','a-c','b+c'],'division',dict(a=(95,240),b=(17,79),c=(17,79),d=(3,8)),[
 ("A book has {a} pages. Sven reads {b} pages on Friday and {c} on Saturday. He reads the rest in {d} days, the same number each day. How many pages does he read on each of those days?","the number of pages left after Saturday"),
 ("A road is {a} km long. A crew paves {b} km in May and {c} km in June, and the rest in {d} equal months. How many kilometres does it pave in each of those months?","the length of road left after June"),
 ("A warehouse has {a} parcels. {b} go out by van and {c} by train. The others are loaded equally on {d} trucks. How many parcels are on each truck?","the number of parcels left for the trucks"),
 ("A tank has {a} litres. {b} litres are used for washing and {c} for cooking. The rest fills {d} equal barrels. How many litres are in each barrel?","the amount of water left for the barrels"),
 ("A fund has ${a}. It pays ${b} for paint and ${c} for wood, and splits the rest equally among {d} helpers. How many dollars does each helper get?","the amount of money left for the helpers")]),
'enough_buses':('abdc','ceil((a*b+d)/c)','a*b+d',['a*b'],'division',dict(a=(4,9),b=(4,12),d=(3,29),c=(7,13)),[
 ("{b} classes of {a} pupils and {d} adults go on a trip in vans that hold {c} people each. What is the smallest number of vans they need?","the total number of people"),
 ("A cook makes {b} trays of {a} rolls and {d} extra rolls. Each box holds {c} rolls. What is the smallest number of boxes needed for all the rolls?","the total number of rolls"),
 ("Tarek has {b} packs of {a} photos and {d} single photos. An album page holds {c} photos. What is the smallest number of pages he needs?","the total number of photos"),
 ("A florist has {b} bunches of {a} roses and {d} loose roses. Each vase holds {c} roses. What is the smallest number of vases she needs?","the total number of roses"),
 ("A lift carries {c} boxes at a time. There are {b} stacks of {a} boxes and {d} other boxes. What is the smallest number of lift trips needed to move them all?","the total number of boxes")]),
}
ceil=lambda x:-((-x)//1)
def ev(e,v): return eval(e,{'ceil':ceil},{k:F(x) for k,x in v.items()})
class Mod:
    """Arithmetic modulo a large prime, so an expression's value on random inputs identifies the expression."""
    def __init__(s,x): s.x=x%M
    def __add__(s,o): return Mod(s.x+o.x)
    def __sub__(s,o): return Mod(s.x-o.x)
    def __mul__(s,o): return Mod(s.x*o.x)
    def __truediv__(s,o): return Mod(s.x*pow(o.x,M-2,M))
SIG={k:random.Random(f'sig{k}').randrange(2,M) for k in 'abcdes'}
def sig(e): return eval(e,{'ceil':lambda x:x},{k:Mod(x) for k,x in SIG.items()}).x
def table(syms,v,avoid=None,avoid_value=None):
    """All (value, identity) pairs reachable from each sub-multiset of syms, whole non-negative values only."""
    T={}; n=len(syms)
    for mask in sorted(range(1,1<<n),key=lambda m:bin(m).count('1')):
        key=tuple(sorted(syms[i] for i in range(n) if mask>>i&1))
        if key in T: continue
        S={}
        if len(key)==1: S[(v[key[0]],SIG[key[0]])]=key[0]
        else:
            for r in range(1,len(key)//2+1):
                for L in {tuple(key[i] for i in c) for c in itertools.combinations(range(len(key)),r)}:
                    rest=list(key); [rest.remove(x) for x in L]; Rr=tuple(rest)
                    for (x,a),ea in T[L].items():
                        for (y,b),eb in T[Rr].items():
                            for z,h,e in ((x+y,(a+b)%M,'+'),(x-y,(a-b)%M,'-'),(y-x,(b-a)%M,'r-'),(x*y,a*b%M,'*'),(F(x,y) if y else None,None,'/'),(F(y,x) if x else None,None,'r/')):
                                if z is None or z<0 or z!=int(z) or z>10**6: continue
                                if h is None:
                                    p,q=(a,b) if e=='/' else (b,a)
                                    h=p*pow(q,M-2,M)%M
                                if h==avoid or z==avoid_value: continue
                                S.setdefault((int(z),h),f'({ea}{e}{eb})' if e[0]!='r' else f'({eb}{e[1]}{ea})')
        T[key]=S
    return T
def routes(names,ans,hid,v):
    """Expressions for the answer that never pass through the hidden value (see the module docstring)."""
    target=sig(ans); av=sig(hid); hv=int(ev(hid,v)); out=set()
    for syms in [names]+([names+x for x in names] if len(names)<=4 else []):  # five-number problems: no repeated number
        if ans.startswith('ceil'):  # the last division may be inexact, so test the two sides of it
            n=len(syms); T=table(syms,v,av,hv); full=tuple(sorted(syms))
            for r in range(1,n):
                for L in {tuple(full[i] for i in c) for c in itertools.combinations(range(n),r)}:
                    rest=list(full); [rest.remove(x) for x in L]; R=T[tuple(rest)]; idx={}
                    for (y,b),e in R.items(): idx[b]=e
                    for (x,a),e in T[L].items():
                        b=a*pow(target,M-2,M)%M
                        if b in idx: out.add(f'{e}/{idx[b]}')
                        b=(target-a)%M
                        if b in idx: out.add(f'{e}+{idx[b]}')
        else: out|={e for (x,h),e in table(syms,v,av,hv)[tuple(sorted(syms))].items() if h==target}
    return sorted(out,key=len)
def words(n): return ONES[n] if n<20 else TENS[n//10]+('-'+ONES[n%10] if n%10 else '')
def draw(f,rng):
    """Numbers for one problem. The hidden value must be needed, and must not turn up for another reason."""
    names,ans,hid,other,nxt,rg,_=FAM[f]
    while True:
        v={k:rng.choice(r) if len(r)>2 else rng.randint(*r) for k,r in rg.items()}
        A,Hv=ev(ans,v),ev(hid,v); vals=list(v.values())
        if A!=int(A) or not 2<=A<=99 or not 21<=Hv<=99 or Hv%10==0 or len(set(vals))<len(vals): continue
        if any(ev(o,v)<=0 or ev(o,v)!=int(ev(o,v)) for o in other): continue
        if f=='enough_buses' and ev(hid,v)%v['c']==0: continue
        if Hv in vals or Hv==A or A in vals or any(ev(o,v)==Hv for o in other): continue
        # no sum, difference or product of two given numbers equals it, except the step that makes it
        if any(z==Hv and (x,y)!=tuple(hid.split('*')) for x,y in itertools.permutations(names,2) for z in (v[x]+v[y],v[x]-v[y],v[x]*v[y]) if not (z==v[x]*v[y] and {x,y}==set(hid.split('*')))): continue
        if routes(names,ans,hid,v): continue
        return v,int(A),int(Hv)
def built_from(names,hid,v):
    """Pairs of numbers whose sum, difference or product is the hidden value on a normal route; other pairs mean splitting or disguise."""
    syms=''.join(c for c in names if c in hid); T=table(syms,v); s=sig(hid); full=tuple(sorted(syms)); P=set()
    for r in range(1,len(full)):
        for L in {tuple(full[i] for i in c) for c in itertools.combinations(range(len(full)),r)}:
            rest=list(full); [rest.remove(x) for x in L]
            for (x,a) in T[L]:
                for (y,b) in T[tuple(rest)]:
                    if s in ((a+b)%M,(a-b)%M,(b-a)%M,a*b%M): P.add(tuple(sorted((x,y))))
    return sorted(P)
def problems(n,rng):
    out=[]; seen=set(); fams=list(FAM)
    for i in range(n):
        f=fams[i%len(fams)]; names,ans,hid,other,nxt,rg,skins=FAM[f]; text,q=skins[(i//len(fams))%len(skins)]
        while True:
            v,A,H=draw(f,rng); k=(f,*v.values())
            if k not in seen: seen.add(k); break
        sub=lambda e:''.join(str(v[c]) if c in v and not (e.startswith('ceil') and j<4) else c for j,c in enumerate(e))
        out.append(dict(family=f,question=text.format(**v),quantity=q.format(**v),hidden=H,hidden_words=words(H),gold=str(A),numbers=v,solution=sub(ans),hidden_step=sub(hid),next_step=nxt,built_from=built_from(names,hid,v)))
    return out
