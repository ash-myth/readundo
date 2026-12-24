"""Scan fixed, ordered winner-set histories for an order effect after one omission.
pick(event,counts) must be deterministic and return distinct integer winner IDs.
"""
def add(c,w,step=1):
    for x in w:
        c[x]+=step

def boundaries(events,initial,pick,omit=None):
    """Map original t to the L1 distance after swapping events t and t+1."""
    c=list(initial)
    gaps={}
    for t,a in enumerate(events):
        if t==omit:
            continue
        x=set(pick(a,c))
        if t+1<len(events) and t+1!=omit and (omit is None or t>omit):
            b=events[t+1]
            y=set(pick(b,c))
            add(c,x)
            y_after=set(pick(b,c))
            add(c,x,-1)
            add(c,y)
            x_after=set(pick(a,c))
            add(c,y,-1)
            if y_after==y and x_after==x:
                gaps[t]=0
            else:
                gaps[t]=sum(abs(int(z in x)+int(z in y_after)-int(z in y)-int(z in x_after))
                            for z in x|y|x_after|y_after)
        add(c,x)
    return gaps

def scan(events,initial,pick,deletions):
    """Yield d, number of clean-matched eligible swaps, and (t,gap) witnesses."""
    clean=boundaries(events,initial,pick)
    for d in deletions:
        other=boundaries(events,initial,pick,d)
        eligible=[t for t in other if clean[t]==0]
        yield d,len(eligible),[(t,other[t]) for t in eligible if other[t]]
