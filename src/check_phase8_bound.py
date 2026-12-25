"""Verify the missing equality case, the sharp k=2 example and the growth bound."""
from itertools import product,permutations
from math import log1p,sqrt
from collections import Counter

def distance(a,b):
    return sum(abs(x-y) for x,y in zip(a,b))

def verify():
    states=list(product(range(3),repeat=3))
    queries=list(product((-1,0,1),repeat=3))+[tuple(0 for _ in range(3))]
    count=0
    missing=0
    for bonus in (lambda c:c,lambda c:c//2,lambda c:0.1*log1p(c)):
        for k,base,order in product((1,2),queries,permutations(range(3))):
            picks=[set(sorted(order,key=lambda i:base[i]+bonus(c[i]),reverse=True)[:k]) for c in states]
            for i,j in product(range(len(states)),repeat=2):
                c,d=states[i],states[j]
                a,b=picks[i]-picks[j],picks[j]-picks[i]
                delta=[x-y for x,y in zip(c,d)]
                growth=sum(abs(delta[x]+int(x in a)-int(x in b))-abs(delta[x]) for x in a|b)
                cancellations=sum(delta[x]<0 for x in a)+sum(delta[x]>0 for x in b)
                assert growth==2*(len(a)-cancellations)>=0
                assert len(a)<=max(sum(x>0 for x in delta),sum(x<0 for x in delta))
                if len(a)==1:
                    x,y=next(iter(a)),next(iter(b))
                    missing+=int(growth==2 and (delta[x]==0 or delta[y]==0))
                count+=1
    print("Finite transition checks",count,"one-pair equality cases growing by two",missing)

def instance():
    # Coordinates a,b,z,p,q,f,g. Each row is completed to a unit vector.
    vectors=dict(P=(0,0,0,0,0,.5,.5),
                 B=(.42,.12,.45,0,0,-.45,-.45),
                 A=(.30,.40,.50,0,0,-.45,-.45),
                 M=(0,.22,-.08,.38,.44,-.45,-.45),
                 N=(.14,.14,0,.26,.20,-.45,-.45))
    unit={key:v+(sqrt(1-sum(x*x for x in v)),) for key,v in vectors.items()}
    return unit,"P"*14+"BABM"+"N"*494

def sharp():
    unit,left=instance()
    def replay(trace,omit):
        counts=[0]*7
        states=[]
        sets=[]
        for t,q in enumerate(trace):
            scores=[unit[q][x]+.30*log1p(counts[x]) for x in range(7)]
            order=sorted(range(7),key=lambda x:scores[x],reverse=True)
            assert scores[order[1]]>scores[order[2]],(t,q,scores)
            selected=set(order[:2]) if t!=omit else set()
            for x in selected:
                counts[x]+=1
            states.append(tuple(counts))
            sets.append(selected)
        return states,sets
    right="P"*14+"BBAM"+"N"*494
    assert len(left)==len(right)==512
    assert replay(left,None)==replay(right,None)
    c,u=replay(left,14)
    d,v=replay(right,14)
    gaps=[distance(x,y) for x,y in zip(c,d)]
    assert gaps[16:]==[2]+[4*i for i in range(1,496)]
    print("Sharp example: T=512 k=2 weight=0.30 d=14 t=15")
    print("Gaps at 16,17,18,511:",*(gaps[t] for t in (16,17,18,511)))
    print("Distribution of unmatched winner counts",dict(Counter(len(x-y) for x,y in zip(u[17:],v[17:]))))
    print("Final count vectors",c[-1],d[-1])

if __name__=="__main__":
    assert __debug__
    sharp()
    verify()
