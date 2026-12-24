"""Audit adjacent swaps on an existing zero-initialized static-score schedule."""
import argparse
import json
import numpy as np
from swap_audit import scan

def audit(scores,events,k,weight,deletions):
    n=scores.shape[1]
    bonus=weight*np.log1p(np.arange(len(events)+1,dtype=float))
    def pick(q,c):
        values=scores[q]+bonus[c]
        cut=np.partition(values,-k)[-k]
        above=np.flatnonzero(values>cut)
        ties=np.flatnonzero(values==cut)[:k-len(above)]
        return np.concatenate((above,ties)).tolist()
    def replay(d,t):
        c=np.zeros(n,dtype=np.int64)
        for i in range(len(events)):
            if i!=d:
                j=t+1 if i==t else t if i==t+1 else i
                c[pick(events[j],c)]+=1
        return c
    pairs=[t for t in range(len(events)-1) if events[t]!=events[t+1]]
    out=dict(reads=len(events),k=k,weight=weight,omissions=len(deletions),
             triples=0,clean_matched=0,witnesses=0,omissions_with_witness=0,examples=[])
    best=None
    for d,num,hits in scan(events,np.zeros(n,dtype=np.int64),pick,deletions):
        out["triples"]+=sum(t>d for t in pairs)
        out["clean_matched"]+=num-sum(events[t]==events[t+1] for t in range(d+1,len(events)-1))
        out["witnesses"]+=len(hits)
        out["omissions_with_witness"]+=int(bool(hits))
        if hits:
            t,gap=max(hits,key=lambda item:item[1])
            best=max(best or (0,0,0),(gap,d,t))
            out["examples"].append(dict(d=d,t=t,immediate_gap=gap))
    if best:
        gap,d,t=best
        assert np.array_equal(replay(-1,-2),replay(-1,t))
        final=int(np.abs(replay(d,-2)-replay(d,t)).sum())
        assert final>=gap
        out["replayed_example"]=dict(d=d,t=t,immediate_gap=gap,final_gap=final)
    return out

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("events")
    ap.add_argument("--k",type=int,default=4)
    ap.add_argument("--weight",type=float,default=0.1)
    ap.add_argument("--sample",type=int,default=32)
    ap.add_argument("--seed",type=int,default=711)
    args=ap.parse_args()
    s=np.asarray(np.load(args.matrix,allow_pickle=False),dtype=np.float64)
    e=np.load(args.events,allow_pickle=False)
    assert s.ndim==2 and not np.isnan(s).any() and not np.isposinf(s).any()
    assert 0<args.k<=s.shape[1] and args.weight>=0 and (np.isfinite(s).sum(axis=1)>=args.k).all()
    assert e.ndim==1 and len(e)>=3 and e.dtype.kind in "iu" and e.min()>=0 and e.max()<len(s)
    ds=np.random.default_rng(args.seed).choice(len(e)-2,min(args.sample,len(e)-2),replace=False).tolist()
    print(json.dumps(audit(s,e.tolist(),args.k,args.weight,ds),indent=2))
