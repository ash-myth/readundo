from itertools import product
from random import Random
from cap_index import CapIndex
def check(rows,n,k,f):
    idx=CapIndex(n,k,f)
    clean=[idx.append(row) for row in rows]
    h=len(f)-1
    assert idx.visits<=n*h*(h+1)//2
    assert sum(map(len,idx.posts))==sum(min(h,c) for c in idx.counts)
    assert len(idx.first)<=sum(map(len,idx.posts))
    for d in range(len(rows)):
        c=[0]*n
        first=None
        for t,s in enumerate(rows):
            if t==d:
                continue
            w=set(sorted(s,key=lambda i:(-s[i]-f[min(c[i],h)],i))[:k])
            if first is None and w!=clean[t]:
                first=t
            for i in w:
                c[i]+=1
        assert first==idx.first.get(d),(rows,d,first,idx.first)
        if first is None:
            assert c==[a-(i in clean[d]) for i,a in enumerate(idx.counts)]
    return len(rows)
r=Random(764)
cases=0
pool=[{0:0,1:0},{0:0,1:1},{0:2,1:0},{1:1,2:1},{0:0,1:1,2:1},{}]
for rows in product(pool,repeat=4):
    for k in (1,2):
        for f in ([0],[0,1],[0,1,2],[0,0,2]):
            cases+=check(rows,3,k,f)
print("exhaustive omissions",cases)
cases=0
for _ in range(800):
    n=r.randrange(2,12)
    k=r.randrange(1,n+1)
    f=sorted(r.randrange(7) for j in range(r.randrange(1,7)))
    rows=[{i:r.randrange(7) for i in range(n) if r.random()<.85} for t in range(r.randrange(2,35))]
    cases+=check(rows,n,k,f)
print("random omissions",cases)
for k in (1,2,4):
    for h in (1,2,5,12):
        n=24
        idx=CapIndex(n,k,list(range(h+1)))
        for i in range(n-k):
            a={j:h+3 for j in range(n-k,n-1)}
            for _ in range(h):
                idx.append({**a,i:1,n-1:0})
            idx.append({**a,i:0,n-1:h-.5})
        assert len(idx.first)==h*(n-k)
        assert all(t-d in range(1,h+1) for d,t in idx.first.items())
print("tightness constructions",12)
