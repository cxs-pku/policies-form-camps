"""Post hoc density expansion and matched temperature contrasts, using the original graph streams."""
from simulation_v2 import (SIZES, WORK, OUT, MATCHED_BETA, engine,batch,SWEEPS,read,write,out,paths,unpack,measure,seed,network)
from collections import defaultdict
import hashlib
import numpy as np

def expand():
    engine()
    # Every scan cell now uses ten sign placements and the very same ten
    # streams as the main study. The first 2 x 2 observations are nested.
    for phase in ('scan',*MATCHED_BETA):
        graphs,reps=(50,10) if phase=='scan' else (10,5)
        for first in range(0,graphs,10):
            jobs=[(phase,n,r,'full',range(reps),10,SWEEPS) for n in SIZES for r in range(first,first+10)]
            recs,t=batch(jobs)
            print(phase,first,'paths',sum(int(z['count']) for z in recs),'seconds',round(t,1),flush=True)

if __name__=='__main__':expand()
