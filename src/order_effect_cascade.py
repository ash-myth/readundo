"""Full counterfactual replay. Verify displaced counts and a fixed held-out probe."""
from math import log,log1p
from order_effect import scores
from order_effect_dose import burst

def replay(stream,d=None):
    q=scores()
    counts=[0]*3
    wins=[]
    for i,name in enumerate(stream):
        if i==d:
            wins.append(None)
            continue
        values=[s+0.1*log1p(c) for s,c in zip(q[name],counts)]
        lost=values.index(min(values))
        wins.append(lost)
        for x in range(3):
            counts[x]+=int(x!=lost)
    return wins,counts

def probe(counts):
    s=(0.1*log(13/6),0,0.5)
    return "".join("wxy"[x] for x in sorted(range(3),key=lambda i:s[i]+0.1*log1p(counts[i]),reverse=True)[:2])

def check(r,g,all_reads):
    stream=burst(r,g)
    wins,original=replay(stream)
    assert original==[4*r+1,6*r+1,4*r]
    a0=3*r+1
    ids=range(len(stream)) if all_reads else [a0]
    for d in ids:
        clean,exact=replay(stream,d)
        start=len(stream)
        if stream[d]=="A":
            start=a0+4*g*(1+(d-a0)//(4*g))
        actual=[i for i in range(len(stream)) if i!=d and clean[i]!=wins[i]]
        expected=[i for i in range(start,len(stream)) if stream[i]=="A"]
        assert actual==expected,(r,g,d)
        u=len(expected)
        direct=[c-int(x!=wins[d]) for x,c in enumerate(original)]
        assert exact==[direct[0]-u,direct[1]+u,direct[2]]
        local=[exact[x] if x!=wins[d] else original[x] for x in range(3)]
        assert sum(abs(a-b) for a,b in zip(local,exact))==u
        if d==a0 and not all_reads:
            print(r,g,d,u,original,exact,local,probe(exact),probe(local))
            if g==1:
                assert (probe(exact),probe(local))==("yx","yw")
            if g==r:
                assert (probe(exact),probe(local))==("yw","yw")
    return len(ids)

if __name__=="__main__":
    assert __debug__
    print("Full deletion replays",sum(check(r,g,True) for r in (1,2,3,4,5,6,8,12,16,24,32,48,64) for g in range(1,r+1) if r%g==0))
    print("r g omitted_index displaced_sets original exact oracle_local exact_probe local_probe")
    for r in (8,128,4096,14285):
        for g in (1,r):
            check(r,g,False)
