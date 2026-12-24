"""Constant-margin cosine example, two queries and one adjacent swap."""
from itertools import product
from math import sqrt,log,log1p
from freq_undo_budget import BudgetFreqUndo
from raw_baselines import RawRows,NoCheckpoint

def cosine_rows(noise):
    v=0.05*log(2)
    rows={}
    for i,(name,row) in enumerate([("A",(0,v,0.4)),("B",(v,0,0.4))]):
        q=tuple(x+noise[i*3+j] for j,x in enumerate(row))
        unit=q+(sqrt(1-sum(z*z for z in q)),)
        rows[name]=unit[:3]
    return rows

def rank(q,c):
    return sorted([(i,(s+0.1*log1p(c[i]),-i),(s+0.1*log1p(max(c[i]-1,0)),-i)) for i,s in enumerate(q)],key=lambda z:z[1],reverse=True)

def run(scores,T,test_index=False):
    suffix=("AB"*T)[:T-3]
    traces=["BAB"+suffix,"BBA"+suffix]
    assert sorted(traces[0])==sorted(traces[1])
    finals=[]
    for side,trace in enumerate(traces):
        rows=[]
        for omit in (False,True):
            c=[0]*3
            for t,name in enumerate(trace):
                if omit and not t:
                    continue
                row=rank(scores[name],c)
                if not omit:
                    rows.append(row)
                assert {row[0][0],row[1][0]}=={int(omit and not side),2}
                for x,_,_ in row[:2]:
                    c[x]+=1
            if not omit:
                assert c==[T,0,T]
            else:
                finals.append(c)
        if test_index:
            for cls in (BudgetFreqUndo,RawRows,NoCheckpoint):
                idx=cls(3,2,T)
                for row in rows:
                    idx.append(row)
                assert idx.first(0)==(None if side else 1)
                assert all(idx.first(d) is None for d in range(1,T))
                if cls==BudgetFreqUndo:
                    assert all(link[0] is None or link[0][-1] is None for ev in idx.history for _,link in ev)
                del idx
        del rows
    p,r=finals
    oracle=[p[0],0,p[2]]
    assert {x[0] for x in rank(scores["B"],p)[:2]}=={1,2}
    assert {x[0] for x in rank(scores["B"],oracle)[:2]}=={0,2}
    return p,r,oracle

if __name__=="__main__":
    assert __debug__
    for noise in product((-0.017,0.017),repeat=6):
        run(cosine_rows(noise),100)
    print("Passed 64 perturbation corners at T=100")
    for t in (3,10,1000,100000):
        p,r,local=run(cosine_rows([0]*6),t,True)
        print(t,"clean",[t,0,t],"deleted",p,r,"left oracle",local,"checkpoints",0)
