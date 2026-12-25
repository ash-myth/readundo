import json
import numpy as np
from check_phase8_bound import instance
from replay_witness import audit

unit,left=instance()
scores=np.asarray([v[:7] for v in unit.values()])
events=[list(unit).index(x) for x in left]
x=audit(scores,events,2,0.30,14,15)
assert x['final_gap']==1980 and x['suffix_changed_sets']==495
print(json.dumps(x,indent=2))
v=0.05*np.log(2)
x=audit([[0,v,.4],[v,0,.4]],[1,0,1,0,1,0,1,0,1,0],2,0.1,0,1)
assert x['final_gap']==18 and x['left_oracle_l1']==9 and x['right_oracle_l1']==0
print(json.dumps(x,indent=2))
