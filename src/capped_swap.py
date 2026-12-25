"""Full-pool cosine construction. Frozen probes never update the history."""
from math import log1p
import numpy as np
from cap_quality import top,evaluate,totals
T=100000
C=.04
N=103
def replay(rows,stream,w,cap,pair):
    counts=np.zeros(N,dtype=np.int64)
    for i in stream:
        s=rows[i]+np.minimum(w*np.log1p(counts),cap)
        win=top(s,2)
        assert set(win)==pair
        counts[win]+=1
    return counts
def run(w,cap):
    v=min(C,w*log1p(1))/2
    rows=np.zeros((2,N))
    rows[0,:3]=[0,v,.4]
    rows[1,:3]=[v,0,.4]
    probes=np.zeros((100,N))
    probes[:96,:2]=[.105,.10]
    probes[96:98,:3]=[.10,0,.4]
    probes[98:,:3]=[0,.10,.4]
    probes[np.arange(100),np.arange(3,N)]=[.4]*96+[.12]*4
    assert np.max(np.sum(np.vstack([rows,probes])**2,axis=1))<1
    tail=[i%2 for i in range(T-3)]
    a=[1,0,1]+tail
    b=[1,1,0]+tail
    x,y={0,2},{1,2}
    clean=replay(rows,a,w,cap,x)
    assert np.array_equal(clean,replay(rows,b,w,cap,x))
    l=replay(rows,a[1:],w,cap,y)
    r=replay(rows,b[1:],w,cap,x)
    gap=int(abs(l-r).sum())
    assert gap==2*(T-1)
    oracle=clean.copy()
    oracle[[0,2]]=l[[0,2]]
    gold=[[i] for i in range(3,N)]
    def measure(u,z):
        bonuses=[np.minimum(w*np.log1p(c),cap) for c in (u,z)]
        return totals(evaluate(probes,gold,2,min(cap,w*log1p(T)),*bonuses))
    result=measure(l,r)
    print("w",w,"cap",cap,"T",T,"gap",gap,"changed retained reads left/right",T-1,0)
    print("exact left vs exact right",result)
    print("oracle left vs exact left",measure(oracle,l))
    assert result["changed"]==100 and result["dense"]==100
    if cap==C:
        assert result["left"]==result["right"]==98 and result["floor"]==96
        assert result["gain"]==result["loss"]==2
        assert measure(oracle,l)["changed"]==98 and measure(oracle,l)["loss"]==2
    else:
        assert result["left"]==result["right"]==0
if __name__=="__main__":
    for w,cap in [(.1,C),(.02,C),(.1,np.inf)]:
        run(w,cap)
