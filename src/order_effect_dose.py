"""Change suffix burst size only. Use the same query IDs and matched omission ranks."""
import gc
from statistics import median
from random import Random
from time import perf_counter_ns
from order_effect import classes,simulate,checkpoints,build,BudgetFreqUndo

def burst(r,g):
    assert r%g==0
    return "CCB"*r+"C"+("A"*g+"C"*g+"B"*(2*g))*(r//g)

def measured(r,g,reps):
    stream=burst(r,g)
    rows,c,h,f,_=simulate(stream)
    assert c==(4*r+1,6*r+1,4*r) and (h,f)==(r//g,0)
    rng=Random(2612)
    # Uniform over query identity and within-query occurrence rank via position permutation.
    order=sorted(range(len(stream)),key=stream.__getitem__)
    ids=rng.sample(order,128)
    targets=[3*r+1+4*g*((d-3*r-1)//(4*g)+1) if stream[d]=="A" and d<3*r+1+4*(r-g) else None for d in ids]
    stats={cls:[] for cls in classes}
    for i in range(reps+1):
        for cls in rng.sample(classes,len(classes)):
            gc.collect()
            gc.disable()
            start=perf_counter_ns()
            index=build(cls,rows)
            mid=perf_counter_ns()
            got=[index.first(d) for d in ids]
            end=perf_counter_ns()
            gc.enable()
            assert got==targets,(r,g,cls)
            if cls==BudgetFreqUndo and not i:
                assert checkpoints(index)==h//4
            if i:
                stats[cls].append(((mid-start)/1e6,(end-mid)/1e3/len(ids)))
            del index
    print(r,len(stream),g,h,h//4,*[round(median(a),3) for cls in classes for a in zip(*stats[cls])])

if __name__=="__main__":
    assert __debug__
    print("r T g conditional checkpoints Budget_ms Budget_us NoC_ms NoC_us Raw_ms Raw_us")
    for g in (1,4,16,64,256,1024,4096):
        measured(4096,g,5)
    for g in (1,14285):
        measured(14285,g,3)
