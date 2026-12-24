"""Three fixed cosine queries on the same three documents, k=2."""
from math import log,log1p,sqrt,floor,exp
from random import Random
from freq_undo_budget import BudgetFreqUndo
from raw_baselines import RawRows,NoCheckpoint

classes=(BudgetFreqUndo,NoCheckpoint,RawRows)
expected={"A":{0,2},"B":{1,2},"C":{0,1}}

def scores(delta=0.0):
    vals={"A":(0.1*log(1.5)+delta,0,0.5),"B":(0,0.5,0.45),"C":(0.4,0.5,0)}
    docs=((1,0,0,0),(0,1,0,0),(0,0,1,0))
    vectors={q:v+(sqrt(1-sum(x*x for x in v)),) for q,v in vals.items()}
    return {q:tuple(sum(x*y for x,y in zip(doc,v)) for doc in docs) for q,v in vectors.items()}

def trace(r,mode,seed=0):
    prefix="CCB"*r+"C"
    if mode=="cycle":
        suffix="ACBB"*r
    elif mode=="group":
        suffix="A"*r+"C"*r+"B"*(2*r)
    else:
        assert mode=="shuffle"
        tail=list("ACBB"*r)
        Random(seed).shuffle(tail)
        suffix="".join(tail)
    return prefix+suffix

def adjusted(r,delta):
    rho=1.5*exp(delta/0.1)
    assert 1.4<rho<1.6
    def jump(j):
        return floor(rho*(2*j+3))-floor(rho*(2*j+1))
    return "C"+"".join("CC"+"B"*(jump(j)-2) for j in range(r))+"".join("AC"+"B"*(jump(j)-1) for j in range(r,2*r))

def simulate(stream,delta=0,strict=True):
    q=scores(delta)
    bonus=[0.1*log1p(i) for i in range(len(stream)+1)]
    c=[0,0,0]
    rows=[]
    conditional=forced=changed=0
    for name in stream:
        row=[(x,(s+bonus[c[x]],-x),(s+bonus[max(0,c[x]-1)],-x)) for x,s in enumerate(q[name])]
        row.sort(key=lambda v:v[1],reverse=True)
        changed+=int({row[0][0],row[1][0]}!=expected[name])
        if strict:
            assert not changed
        _,key,reduced=row[2]
        for w,_,down in row[:2]:
            if down<key:
                if down<reduced:
                    forced+=1
                else:
                    conditional+=1
            c[w]+=1
        rows.append(row)
    return rows,tuple(c),conditional,forced,changed

def build(cls,rows):
    index=cls(3,2,len(rows))
    for row in rows:
        index.append(row)
    return index

def checkpoints(idx):
    return len({id(p) for ev in idx.history for _,p in ev if p[0] is not None and p[0][-1] is not None})

def oracle(stream,delta=0):
    # Independent reranking from zero for every omission, with stable document order.
    q=scores(delta)
    baseline=[]
    answers=[]
    for d in range(-1,len(stream)):
        c=[0,0,0]
        for t,name in enumerate(stream):
            if t==d:
                continue
            worst=min(range(3),key=lambda x:(q[name][x]+0.1*log(1+c[x]),-x))
            if d<0:
                baseline.append(worst)
            elif worst!=baseline[t]:
                answers.append(t)
                break
            for x in range(3):
                c[x]+=int(x!=worst)
        else:
            if d>=0:
                answers.append(None)
    return answers

def verify(stream,delta):
    rows,*_=simulate(stream,delta,False)
    targets=oracle(stream,delta)
    for cls in classes:
        idx=build(cls,rows)
        got=[idx.first(d) for d in range(len(stream))]
        assert got==targets,(cls,delta,stream[:20])
    return len(stream)

if __name__=="__main__":
    assert __debug__
    total=0
    for r in (1,2,3,4,7,8,16,32,64):
        for mode in ("cycle","group","shuffle"):
            total+=verify(trace(r,mode,11),0)
        for delta in (-0.002,0.002):
            total+=verify(adjusted(r,delta),delta)
            total+=verify(trace(r,"cycle"),delta)
    print("Full-replay omission cases per method",total,"methods",len(classes))
    print("r T cycle_checkpoints group_checkpoints cycle_conditional group_conditional final_counts")
    for r in (1,2,4,16,128,1024,4096,14285):
        stats=[]
        for mode in ("cycle","group"):
            stream=trace(r,mode)
            rows,c,h,f,_=simulate(stream)
            idx=build(BudgetFreqUndo,rows)
            b=checkpoints(idx)
            assert b==(r//4 if mode=="cycle" else 0)
            assert h==(r if mode=="cycle" else 1) and f==0
            assert c==(4*r+1,6*r+1,4*r)
            for d,name in enumerate(stream):
                answer=d+4 if mode=="cycle" and name=="A" and d+4<len(stream) else None
                assert idx.first(d)==answer
            stats.append((b,h))
            del rows,idx
        print(r,len(stream),stats[0][0],stats[1][0],stats[0][1],stats[1][1],c)
