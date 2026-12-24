"""Check the distinguishable histories construction for every bit string up to 8 bits."""
from itertools import product
from order_effect_cascade import replay
from order_effect import build,simulate,BudgetFreqUndo

def check(m):
    r=2*m
    prefix="CCB"*r+"C"
    signatures=set()
    for bits in product((0,1),repeat=m):
        stream=prefix+"".join("AACCBBBB" if b else "ACBBACBB" for b in bits)
        rows,final,*_=simulate(stream)
        assert final==(4*r+1,6*r+1,4*r)
        idx=build(BudgetFreqUndo,rows)
        signature=[]
        for j,bit in enumerate(bits):
            d=len(prefix)+8*j
            t=idx.first(d)
            assert t==(d+4 if not bit else (d+8 if j+1<m else None))
            _,counts=replay(stream,d)
            assert counts[1]==final[1]+r-2*j-1-bit
            signature.append(counts[1])
        signatures.add(tuple(signature))
    assert len(signatures)==2**m
    return len(signatures)

if __name__=="__main__":
    assert __debug__
    for m in range(1,9):
        print(m,14*m+1,check(m))
