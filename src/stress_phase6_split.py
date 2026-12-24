"""Stress conditional histories, delayed labels and intermediate budgets."""
from random import Random
from freq_undo_budget import BudgetFreqUndo
from raw_baselines import NoCheckpoint,RawRows

def stress(k,budget,seed):
    rng=Random(seed)
    n=3*k+1
    length=7*k+5
    idx=budget(n,k,length) if callable(budget) else BudgetFreqUndo(n,k,length,budget)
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


if __name__=="__main__":
    assert __debug__
    for mode in ("k","2k","k²",RawRows,NoCheckpoint):
        total=0
        for k in (3,5,7,10,13,17):
            b={"k":k,"2k":2*k,"k²":k*k}.get(mode,mode)
            total+=sum(stress(k,b,s) for s in range(4))
        print(getattr(mode,"__name__",mode),total)
