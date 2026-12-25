from itertools import product
from cap_quality import evaluate
checks=0
for s in product(range(3),repeat=3):
    for g in product(range(2),repeat=3):
        for k in range(1,4):
            gold=[i for i in range(3) if g[i]]
            z=[0]*3
            b=evaluate([s],[gold],k,2,z,z)[0]
            hits=[]
            for v in product(range(3),repeat=3):
                w=sorted(range(3),key=lambda i:(-s[i]-v[i],i))[:k]
                hits.append(int(any(g[i] for i in w)))
                checks+=1
            assert (b["floor"],b["ceiling"])==(min(hits),max(hits))
print("bounded perturbations checked",checks)
