"""Stress conditional histories, delayed labels and intermediate budgets."""
from random import Random
from freq_undo_budget import BudgetFreqUndo

def stress(k,budget,seed):
    rng=Random(seed)
    n=3*k+1
    length=7*k+5
    idx=BudgetFreqUndo(n,k,length,budget)
    counts=[0]*n
    baseline=[]
    expected=[]
    checked=0
    for t in range(length):
        # A persistent focal winner meets mostly familiar rivals.
        if t%5==0:
            selected=list(range(k))
            rivals=[]
        else:
            rival_pool=list(range(1,k))
            if t%13==0:
                rival_pool.append(k)
            rivals=rng.sample(rival_pool,rng.randint(1,len(rival_pool)))
            available=[x for x in range(1,n) if x not in rivals]
            selected=[0]+rng.sample(available,k-1)
        top=[(x,(1 if x==0 else 3,-x),((1 if x==0 else 3)-int(counts[x]>0),-x)) for x in sorted(selected,reverse=True)]
        tail=[(x,(0.5,-x),(0.5-int(counts[x]>0),-x)) for x in sorted(rivals)]
        row=top+tail
        for d,a in enumerate(baseline):
            if expected[d] is None:
                clean=sorted(row,key=lambda v:v[2] if v[0] in a else v[1],reverse=True)
                if {x for x,_,_ in clean[:k]}!=set(selected):
                    expected[d]=t
        baseline.append(set(selected))
        expected.append(None)
        idx.append(row)
        for x in selected:
            counts[x]+=1
        for d,truth in enumerate(expected):
            assert idx.first(d)==truth,(seed,k,budget,t,d,truth,idx.first(d))
            checked+=1
    return checked

def adversary(k,budget):
    # Each original winner faces two disjoint halves of the other original winners.
    width=(k-1)//2
    repetitions=(budget+width-1)//width
    index=BudgetFreqUndo(2*k,k,2+k*repetitions,budget)
    index.append([(x,(0,-x),(0,-x)) for x in range(k)])
    for w in range(k):
        rivals=[x for x in range(k) if x!=w]
        for j in range(repetitions):
            top=[(x,(3,-x),(3 if w==j==0 else 2,-x)) for x in range(k,2*k-1)]
            top.append((w,(1,-w),(0,-w)))
            group=rivals[(j%2)*width:(1+j%2)*width]
            index.append(top+[(x,(0.5,-x),(-0.5,-x)) for x in group])
    assert index.first(0) is None
    work=0
    for _,link in index.history[0]:
        while True:
            _,_,size,a,b,nxt,checkpoint=link[0]
            assert b-a==size==width
            work+=size
            if checkpoint is not None:
                break
            link=nxt
    assert work==k*repetitions*width
    # A fresh zero-count rival triggers the old checkpoint.
    t=index.append([(x,(3,-x),(2,-x)) for x in range(k,2*k-1)]+[(0,(1,0),(0,0)),(2*k-1,(0.5,0),(0.5,0))])
    assert index.first(0)==t
    return work

if __name__=="__main__":
    assert __debug__
    print("Prefix comparisons against direct one-step reranking",sum(stress(k,b,s) for k in (3,5,7,10,13,17) for b in (None,2*k,k) for s in range(4)))
    print("k raw_checks_at_B=k raw_checks_at_B=k_squared")
    for k in (5,9,17,33,65):
        print(k,adversary(k,k),adversary(k,k*k))
