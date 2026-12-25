"""Zero-based dense document IDs, smaller ID wins ties. Rows may mask absent IDs with -inf."""
import numpy as np
def top(row,k):
    ids=np.flatnonzero(np.isfinite(row))
    return ids[np.argsort(-row[ids],kind="stable")[:k]]
def evaluate(rows,golds,k,cap,left,right):
    """Frozen additive bonus vectors. golds[i] is an iterable of relevant document IDs."""
    assert len(rows)==len(golds)
    left,right=np.asarray(left),np.asarray(right)
    assert all(np.all((0<=v)&(v<=cap)) for v in (left,right))
    out=[]
    for i,(row,ids) in enumerate(zip(rows,golds)):
        s=np.asarray(row,dtype=float)
        gold=np.zeros(len(s),dtype=bool)
        gold[list(ids)]=True
        dense,lo,hi,a,b=[top(v,k) for v in (s,s+cap*(~gold),s+cap*gold,s+left,s+right)]
        base,floor,ceil,x,y=[int(gold[w].any()) for w in (dense,lo,hi,a,b)]
        assert floor<=min(x,y,base)<=max(x,y,base)<=ceil
        changes=len(set(a)-set(b))
        out.append(dict(i=i,dense=base,floor=floor,ceiling=ceil,left=x,right=y,
                        gain=int(x<y),loss=int(x>y),changed=int(changes>0),replaced=changes,
                        ordered=int(not np.array_equal(a,b)),left_ids=a.tolist(),right_ids=b.tolist()))
    return out
def totals(records):
    return {field:sum(r[field] for r in records) for field in
            "dense floor ceiling left right gain loss changed replaced ordered".split()}
