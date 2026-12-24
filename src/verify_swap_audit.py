from itertools import product,permutations
from math import log1p,log,sqrt
from random import Random
import numpy as np
from pair_search import search,replay_pair
from swap_audit import boundaries,scan

def step(c,w):
    return tuple(v+int(x in w) for x,v in enumerate(c))

def dist(a,b):
    return sum(abs(x-y) for x,y in zip(a,b))

def pick(q,c,k,f):
    return set(sorted(q,key=lambda x:q[x]+f(c[x]),reverse=True)[:k])

def exhaustive():
    n=3
    states=list(product(range(3),repeat=n))
    l1=swaps=0
    queries=[dict.fromkeys(p,0) for p in permutations(range(n))]
    queries.extend(dict(enumerate(scores)) for scores in product((-1,0,1),repeat=n))
    for f in (lambda x:x,lambda x:x//2,lambda x:0.1*log1p(x)):
        for k in (1,2):
            for q in queries:
                after=[step(c,pick(q,c,k,f)) for c in states]
                for i,j in product(range(len(states)),repeat=2):
                    assert dist(after[i],after[j])>=dist(states[i],states[j])
                    l1+=1
            for c in states:
                choices=[pick(q,c,k,f) for q in queries]
                for i,j in product(range(len(queries)),repeat=2):
                    x,y=choices[i],choices[j]
                    ab=pick(queries[j],step(c,x),k,f)
                    ba=pick(queries[i],step(c,y),k,f)
                    assert (step(step(c,x),ab)==step(step(c,y),ba))==(ab==y and ba==x)
                    swaps+=1
    print("L1 transition checks",l1,"two-event equivalences",swaps)

def random_replay():
    rng=Random(7661)
    total=clean_hit=witness=0
    for case in range(300):
        n=rng.randint(3,9)
        k=rng.randint(1,4)
        f=(lambda a:a,lambda a:a//2,lambda a:log1p(a),lambda a:0)[case%4]
        events=[{x:rng.randint(-3,3)/4 for x in rng.sample(range(n),rng.randint(0,n))} for _ in range(12)]
        c=tuple(rng.randint(0,2) for _ in range(n))
        def select(q,v):
            return pick(q,v,k,f)
        def end(omit,swap):
            s=c
            for t in range(len(events)):
                if t==omit:
                    continue
                i=swap+1 if t==swap else swap if t==swap+1 else t
                s=step(s,select(events[i],s))
            return s
        clean=boundaries(events,c,select)
        baseline=end(-1,-2)
        for d,num,hits in scan(events,c,select,range(10)):
            gap=dict(hits)
            deleted=end(d,-2)
            for t in range(d+1,11):
                before=dist(baseline,end(-1,t))
                after=dist(deleted,end(d,t))
                assert (before==0)==(clean[t]==0) and before>=clean[t]
                assert (t in gap)==(before==0 and after>0)
                if t in gap:
                    assert after>=gap[t]>=2
                total+=1
                clean_hit+=int(before==0)
                witness+=int(t in gap)
    print("Full replay swap/omission cases",total,"matched",clean_hit,"witnesses",witness)

def pair_checks():
    rng=np.random.default_rng(2601)
    num=hits=0
    for k in (1,2,4,8):
        for n in (k+1,2*k+3):
            for w in (0.1,0.3):
                s=rng.normal(0,0.08,(30,n))
                s/=np.maximum(1,np.linalg.norm(s,axis=1))[:,None]
                report=search(s,k,w)
                direct=0
                for a,b in permutations(range(len(s)),2):
                    x=np.argsort(-s[b])[:k]
                    y=np.argsort(-s[a])[:k]
                    test=s[a].copy()
                    test[x]+=w*log(2)
                    if set(x)!=set(y) and set(np.argsort(-test)[:k])==set(x):
                        direct+=1
                        replay_pair(s,k,w,dict(a=a,b=b,X=x,Y=y),8)
                    num+=1
                assert report['strict_hits']==direct
                hits+=direct
    print("Ordered pair checks",num,"guaranteed pairs replayed",hits)

def demo():
    h=0.1*log(2)
    v=h/2
    s=np.asarray([[0,v,0.4],[v,0,0.4]])
    assert np.all(np.sum(s*s,axis=1)<1)
    report=search(s,2,0.1)
    print("Two-query example",report)
    for t in (3,10,1000,100000):
        print(replay_pair(s,2,0.1,report['best'],t))

if __name__=="__main__":
    assert __debug__
    exhaustive()
    random_replay()
    pair_checks()
    demo()
