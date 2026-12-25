"""Full replay of one matched swap. Static score rows, zero counts, lower ID wins ties."""
import argparse
import json
from collections import Counter
import numpy as np

def audit(scores,events,k,weight,d,t):
    scores=np.asarray(scores,dtype=np.float64)
    events=np.asarray(events)
    T=len(events)
    assert scores.ndim==2 and events.ndim==1 and 0<=d<t<T-1
    assert events.dtype.kind in "iu" and events.min()>=0 and events.max()<len(scores)
    assert 0<k<=scores.shape[1] and weight>=0 and not np.isposinf(scores).any()
    assert not np.isnan(scores).any() and (np.isfinite(scores).sum(axis=1)>=k).all()
    bonus=weight*np.log1p(np.arange(T+1,dtype=float))
    def replay(swap,omit):
        state=np.zeros(scores.shape[1],dtype=np.int64)
        sets=[]
        for i in range(T):
            if omit and i==d:
                sets.append(set())
                continue
            j=t*2+1-i if swap and i in (t,t+1) else i
            key=scores[events[j]]+bonus[state]
            cut=np.partition(key,-k)[-k]
            top=np.flatnonzero(key>cut)
            ties=np.flatnonzero(key==cut)[:k-len(top)]
            ids=np.concatenate((top,ties))
            sets.append(set(ids.tolist()))
            state[ids]+=1
        return state,sets
    clean,u=replay(False,False)
    other,v=replay(True,False)
    assert np.array_equal(clean,other),"Clean endpoints differ"
    assert u[t]==v[t+1] and u[t+1]==v[t]
    left,a=replay(False,True)
    right,b=replay(True,True)
    def l1(x,y):
        return int(np.abs(x-y).sum())
    delta=np.zeros(len(clean),dtype=np.int64)
    changed=0
    steps=Counter()
    for i in range(t,T):
        p=a[i]-b[i]
        q=b[i]-a[i]
        cancels=sum(delta[x]<0 for x in p)+sum(delta[x]>0 for x in q)
        if i>t+1:
            old_gap=int(np.abs(delta).sum())
            changed+=bool(p)
            steps[len(p),int(cancels)]+=1
        for x in p:
            delta[x]+=1
        for x in q:
            delta[x]-=1
        if i==t+1:
            initial=int(np.abs(delta).sum())
        if i>t+1:
            gain=int(np.abs(delta).sum())-old_gap
            assert gain==2*(len(p)-cancels)>=0
    assert np.array_equal(left-right,delta)
    final=l1(left,right)
    assert final>=initial>0,"Not a witness"
    def local_gap(exact):
        restored=clean.copy()
        idx=list(u[d])
        restored[idx]=exact[idx]
        return l1(exact,restored)
    return dict(T=T,k=k,d=d,t=t,weight=weight,immediate_gap=initial,final_gap=final,
                min_max_error_for_identical_input=final//2,suffix_length=T-t-2,
                suffix_changed_sets=changed,proven_min_changed=(final-initial+2*k-1)//(2*k),
                left_oracle_l1=local_gap(left),right_oracle_l1=local_gap(right),
                left_changed_vs_clean=sum(x!=y for i,(x,y) in enumerate(zip(u,a)) if i!=d),
                right_changed_vs_clean=sum(x!=y for i,(x,y) in enumerate(zip(v,b)) if i!=d),
                steps=[dict(replacements=m,cancellations=c,events=n) for (m,c),n in sorted(steps.items())])

if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("matrix")
    p.add_argument("events")
    for name,dtype in (("k",int),("weight",float),("d",int),("t",int)):
        p.add_argument("--"+name,type=dtype,required=True)
    args=p.parse_args()
    print(json.dumps(audit(np.load(args.matrix,allow_pickle=False),np.load(args.events,allow_pickle=False),
                           args.k,args.weight,args.d,args.t),indent=2))
