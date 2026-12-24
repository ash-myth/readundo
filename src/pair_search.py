"""Directed pair search on an unmodified Q x N matrix. NumPy only."""
import argparse
import json
from math import log
import numpy as np

def search(scores,k,weight):
    # All rows use the same document namespace. -inf denotes absence.
    if not 0<k<scores.shape[1] or not weight>0:
        raise ValueError("Require 0<k<N and a positive weight")
    top=[]
    margins=[]
    for row in scores:
        order=np.argsort(-row,kind="stable")[:k+1]
        if not np.isfinite(row[order[k-1]]):
            raise ValueError("Each row must have at least k finite candidates")
        margins.append(float(row[order[k-1]]-row[order[k]]))
        top.append(order[:k])
    top=np.asarray(top)
    h=weight*log(2)
    best=None
    best_mutual=None
    total=eligible=locked=mutual=0
    targets=set()
    anchors=set()
    for a,row in enumerate(scores):
        y=top[a]
        offered=row[top]
        weakest=np.min(offered,axis=1)
        # Strongest excluded document is in Y when X and Y differ.
        outside=np.full(len(top),-np.inf)
        for x in y:
            mask=(outside==-np.inf)&np.all(top!=x,axis=1)
            outside[mask]=row[x]
        unequal=np.isfinite(outside)
        total+=int(unequal.sum())
        valid=unequal&np.isfinite(weakest)
        eligible+=int(valid.sum())
        slack=(weakest+h)-outside
        hits=np.flatnonzero(valid&(slack>0))
        locked+=len(hits)
        if len(hits):
            targets.add(a)
        for b in hits:
            anchors.add(int(b))
            margin=min(margins[a],margins[b],float(slack[b]))
            reverse_slack=float(np.min(scores[b,y])+h-np.max(scores[b,np.setdiff1d(top[b],y)]))
            if reverse_slack>0:
                mutual+=1
            if best is None or margin>best['robust_margin']:
                best=dict(a=a,b=int(b),X=top[b].tolist(),Y=y.tolist(),
                          outside_count=len(set(y)-set(top[b])),robust_margin=margin,
                          lock_slack=float(slack[b]),critical_weight=float((outside[b]-weakest[b])/log(2)))
            if reverse_slack>0 and (best_mutual is None or min(margin,reverse_slack)>best_mutual['robust_margin']):
                best_mutual=dict(a=a,b=int(b),X=top[b].tolist(),Y=y.tolist(),
                                 robust_margin=min(margin,reverse_slack),reverse_slack=reverse_slack)
    return dict(mutual_unordered=mutual//2,best_mutual=best_mutual,queries=len(top),k=k,weight=weight,ordered_pairs=len(top)*(len(top)-1),
                different_topk=total,eligible=eligible,strict_hits=locked,
                target_queries=len(targets),anchor_queries=len(anchors),best=best)

def replay_pair(scores,k,weight,pair,length=32):
    if length<3:
        raise ValueError("Need at least three reads")
    a,b=pair['a'],pair['b']
    x,y=set(pair['X']),set(pair['Y'])
    def winners(q,c):
        return set(np.argsort(-(scores[q]+weight*np.log1p(c)),kind="stable")[:k])
    def replay(start,omit):
        c=np.zeros(scores.shape[1],dtype=np.int64)
        for t,q in enumerate(start+[a]*(length-3)):
            if t==0 and omit:
                continue
            w=winners(q,c)
            if not omit or start[1]==b:
                assert w==x
            elif t!=2:
                assert w==y
            c[list(w)]+=1
        return c
    left,right=[b,a,b],[b,b,a]
    full=replay(left,False)
    assert np.array_equal(full,replay(right,False))
    p,r=replay(left,True),replay(right,True)
    oracle=full.copy()
    oracle[list(x)]=p[list(x)]
    gap=int(np.abs(p-r).sum())
    residue=int(np.abs(p-oracle).sum())
    assert gap==2*residue and residue>=(length-2)*len(y-x)
    return dict(length=length,post_omission_l1=gap,oracle_error=residue,
                probe_b_differs=bool(winners(b,p)!=winners(b,oracle)))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("matrix")
    ap.add_argument("--k",type=int,default=4)
    ap.add_argument("--weight",type=float,default=0.1)
    ap.add_argument("--length",type=int,default=32)
    args=ap.parse_args()
    s=np.asarray(np.load(args.matrix,allow_pickle=False),dtype=np.float64)
    if s.ndim!=2 or np.isnan(s).any() or np.isposinf(s).any():
        raise ValueError("Expected Q by N static scores without NaNs or positive infinity")
    result=search(s,args.k,args.weight)
    if result["best"]:
        result["replay"]=replay_pair(s,args.k,args.weight,result["best"],args.length)
    if result["best_mutual"]:
        result["mutual_replay"]=replay_pair(s,args.k,args.weight,result["best_mutual"],args.length)
    print(json.dumps(result,indent=2))
