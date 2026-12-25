"""Decode an injective assignment of event positions using full-replay queries."""
from itertools import permutations,product
from math import log1p,perm
def check(m,h,L):
    f=[.04*log1p(i)/log1p(h) for i in range(h+1)]
    z,u=2*m,2*m+1
    def event(i,j):
        a=[0.]*(u+1)
        a[z]=.4
        if i==m:
            a[u]=.2
        else:
            a[2*i]=.1
            a[2*i+1]=.1+(f[j]+f[j-1])/2 if j else .08
        return a
    def replay(rows,d=-1):
        c=[0]*(u+1)
        for t,a in enumerate(rows):
            if t==d:
                continue
            win=sorted(range(u+1),key=lambda i:-a[i]-f[min(h,c[i])])[:2]
            if d>=0 and set(win)!=clean[t]:
                return t
            if d<0:
                clean.append(set(win))
            for i in win:
                c[i]+=1
        return tuple(c)
    counts=set()
    answers=set()
    for slots in product(permutations(range(L),m),repeat=h):
        rows=[event(i,0) for i in range(m)]
        for j,p in enumerate(slots,1):
            block=[event(m,0)]*L
            for i,b in enumerate(p):
                block[b]=event(i,j)
            rows.extend(block)
        clean=[]
        counts.add(replay(rows))
        d=list(range(m))
        decoded=[]
        for j,p in enumerate(slots):
            d=[replay(rows,t) for t in d]
            assert d==[m+j*L+b for b in p]
            decoded.extend(d)
        answers.add(tuple(decoded))
    assert len(counts)==1 and len(answers)==perm(L,m)**h
    print("m h L",m,h,L,"distinct decoded schedules",len(answers),"same clean endpoint")
for v in [(2,1,5),(2,3,3),(3,2,4),(4,1,6)]:
    check(*v)
