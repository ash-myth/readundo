"""Check the first changed set against brute force across sparse, tied traces."""
from random import Random
import replay as r

count=0
r.gap=1
for r.k in (1,2,4,8,16):
    for r.base in (1.,.99,.8):
        for seed in range(100):
            rng=Random(seed)
            n=5*r.k
            last=[-rng.randint(1,72) for _ in range(n)]
            before=[]
            events=[]
            r.scores=[]
            for t in range(25):
                pool=rng.sample(range(n),rng.randint(r.k+1,n))
                r.scores.append({i:rng.choice([0.,.25,.5,1.]) for i in pool})
                before.append(last.copy())
                events.append(r.rank(t,last))
                r.update(last,t,events[t])
            index=r.index_events(before,events)
            for d in range(23):
                last=before[d].copy()
                first=None
                for t in range(d+1,24):
                    hits=r.rank(t,last)
                    if set(hits)!=set(events[t]):
                        first=t
                        break
                    r.update(last,t,hits)
                assert first==index.get(d),(r.k,r.base,seed,d,first,index.get(d))
                count+=1
print(count,"first-change comparisons passed")
