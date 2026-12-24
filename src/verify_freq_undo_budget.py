"""Run with python3 verify.py and assertions enabled. The same cases are run on both variants. Standard library only."""
from itertools import permutations,product
from math import log1p
from random import Random
from freq_undo_budget import BudgetFreqUndo,QuadraticTimeFreqUndo

def check(trace,k,n,f,all_prefixes=True):
    counts=[0]*n
    original=[]
    rows=[]
    for pool in trace:
        row=[(i,(s+f(counts[i]),-p),(s+f(max(0,counts[i]-1)),-p)) for p,(i,s) in enumerate(pool)]
        row.sort(key=lambda x:x[1],reverse=True)
        rows.append(row[:2*k])
        original.append({i for i,_,_ in row[:k]})
        for i in original[-1]:
            counts[i]+=1
    expected=[]
    for d in range(len(trace)):
        counts=[0]*n
        for t,pool in enumerate(trace):
            if t==d:
                continue
            ranked=sorted(pool,key=lambda z:z[1]+f(counts[z[0]]),reverse=True)
            selected={i for i,_ in ranked[:k]}
            if selected!=original[t]:
                expected.append(t)
                break
            for i in selected:
                counts[i]+=1
        else:
            expected.append(None)
    indices=[cls(n,k,len(trace)) for cls in (BudgetFreqUndo,QuadraticTimeFreqUndo)]
    checks=0
    for t,row in enumerate(rows):
        for index in indices:
            index.append(row)
        if all_prefixes or t==len(rows)-1:
            for d in range(t+1):
                target=expected[d] if expected[d] is not None and expected[d]<=t else None
                for index in indices:
                    got=index.first(d)
                    assert got==target,(k,t,d,target,got)
                checks+=1
    return checks

def tight(k,r,linear):
    trace=[[(i,0) for i in range(k)]]*r
    if linear:
        for j in range(k):
            trace.append([(k,2)]+[(i,-r-j+int(i<j)-0.5*(i==j)) for i in range(k)])
        return trace+[[(i,-r-k+1) for i in range(k)]+[(k+1,-0.5)]]
    f=0.1*log1p(r)
    g=0.1*log1p(r+1)
    fillers=[(i,g+1) for i in range(k,2*k-1)]
    for w in range(k):
        trace.append(fillers+[(i,f-g if i<w else (f-0.1*log1p(r-1))/2 if i==w else 0) for i in range(k)])
    return trace+[fillers+[(0,0),(2*k-1,(f+g)/2)]]

def spike(cls,r):
    idx=cls(4,2,r+1)
    for i in range(r):
        idx.append([(0,i+1,max(0,i-1)+1),(1,i,max(0,i-1))])
    assert all(idx.first(d) is None for d in range(r))
    ids={id(link) for event in idx.history[:r] for _,link in event}
    assert len(ids)==2
    idx.append([(2,r+1,r+1),(0,r,r-1),(3,r-0.5,r-0.5)])
    assert all(idx.first(d)==r for d in range(r))
    assert idx.first(r) is None
    filled={id(link) for event in idx.history[:r] for _,link in event if link[0] is not None}
    assert len(filled)==1
    print(f"Spike r={r}, distinct pending cells={len(ids)}, filled={len(filled)}, changed answers={r}")

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    pools=list(permutations([(i,0) for i in range(3)]))
    print("Tied prefix queries",sum(check(s,2,3,lambda c:c) for s in product(pools,repeat=5)))
    rng=Random(87)
    functions=[lambda c:c,lambda c:0.1*log1p(c),lambda c:c//3,lambda c:int(c>=2),lambda c:c**3,lambda c:0]
    random_checks=0
    for k,f in product((1,2,4,8,16),functions):
        n=3*k+3
        for _ in range(30):
            trace=[[(i,rng.randrange(-3,4)/10) for i in rng.sample(range(n),rng.randrange(n+1))] for _ in range(24)]
            random_checks+=check(trace,k,n,f)
    print("Random prefix queries",random_checks)
    long_checks=0
    for k in (2,4,8,16):
        n=2*k+1
        for _ in range(10):
            counts=[0]*n
            trace=[]
            for t in range(8*k+1):
                order=rng.sample(range(n),n)
                # Force many conditional batches, punctuated by empty batches.
                trace.append([(x,(1 if j<k else rng.choice((0.5,0,-1)))-counts[x]) for j,x in enumerate(order)])
                for x in order[:k]:
                    counts[x]+=1
            long_checks+=check(trace,k,n,lambda c:c)
        trace=[[(i,0) for i in range(k)]]*(3*k)+[[(i,0) for i in range(k-1)]+[(k,1)]]*(3*k)+[[(0,0),(k+1,6*k-0.5)]+[(j,100*k) for j in range(1,k)]]
        long_checks+=check(trace,k,n,lambda c:c)
    print("Long prefix queries",long_checks)
    for linear in (True,False):
        f=functions[int(not linear)]
        print("Tightness final queries","linear" if linear else "log1p",sum(check(tight(k,r,linear),k,max(k+2,2*k),f,False) for k,r in product((1,2,4,8,16),(1,4,32,128,512))))
    for r in (100,2000,100000):
        for cls in (BudgetFreqUndo,QuadraticTimeFreqUndo):
            spike(cls,r)
    print("All checks passed")
