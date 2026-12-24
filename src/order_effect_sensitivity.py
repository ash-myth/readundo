from math import log1p
from statistics import median
from order_effect import simulate,trace,adjusted,checkpoints,build,BudgetFreqUndo
from order_effect_dose import burst
import numpy as np

def stats(stream,delta):
    rows,_,h,f,ch=simulate(stream,delta,False)
    return h,f,ch,checkpoints(build(BudgetFreqUndo,rows))

def gaps(r,dtype):
    # Vectorized inequalities under intended counts, not an independent replay.
    q=np.arange(r,2*r,dtype=dtype)
    def bonus(x):
        return dtype(0.1)*np.log1p(x)
    a=dtype(0.1)*np.log(dtype(1.5))
    gaps=np.stack([a+bonus(2*q+1)-bonus(3*q+1),bonus(3*q+1)-a-bonus(2*q),a+bonus(2*q)-bonus(3*q)])
    return float(np.min(gaps)),int(np.count_nonzero(np.any(gaps<=0,axis=0)))

if __name__=="__main__":
    assert __debug__
    r=1024
    values=[stats(trace(r,"shuffle",s),0) for s in range(32)]
    print("Shuffled suffix r=1024, 32 seeds. min / median / max")
    for tag,arr in zip(("conditional","forced","changed winners vs intended","checkpoints"),zip(*values)):
        print(tag,min(arr),median(arr),max(arr))
    print("delta conditional forced changed checkpoints, fixed then adjusted")
    for delta in (-0.002,-0.0001,-1e-5,-1e-6,0,1e-6,1e-5,0.0001,0.002):
        base=stats(trace(r,"cycle"),delta)
        alt=stats(adjusted(r,delta),delta)
        assert alt==(r,0,0,r//4)
        print(delta,*base,"|",*alt)
    for r in (1024,4096,14285):
        mid=6*r-1.5
        print("r",r,"strict delta interval",0.1*log1p(-0.5/mid),0.1*log1p(0.5/mid))
        for dtype in (np.float32,np.float64):
            print(dtype.__name__,"min gap, non-strict probes",*gaps(r,dtype))
