"""Independent bound check for all six-regular primary and expanded-scan assignments.
A vector relaxation proposes a diagonal and any rounded Cholesky factor gives
a rigorous dual certificate by integer diagonal dominance. Feasible rounded
spins, followed by single-spin descent, give an alternative upper bound.
"""
from pathlib import Path
import hashlib
import numpy as np
from simulation_v2 import SIZES, OUT, read, write, out, seed
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from simulation_v2 import WORKERS
SCALE=1000000

def propose(J,rng,steps=150):
    n=len(J)
    V=rng.normal(size=(n,12))
    V/=np.linalg.norm(V,axis=1,keepdims=True)
    old=V.copy()
    A=J.astype(float)
    for k in range(steps):
        z=V+.80*(V-old)
        z/=np.linalg.norm(z,axis=1,keepdims=True)
        old=V
        V=z+.18*(A@z)
        V/=np.linalg.norm(V,axis=1,keepdims=True)
    y=(V*(A@V)).sum(axis=1)
    delta=np.linalg.eigvalsh(np.diag(y)-J)[0]
    target=np.ceil((y-delta+1.e-5)*SCALE).astype(np.int64)
    spins=np.where(V@rng.normal(size=(V.shape[1],64))>=0,1,-1)
    # Local descent proposes a witness. Exact counting validates the bounds.
    H=A@spins
    for _ in range(6):
        changed=False
        for i in rng.permutation(n):
            col=np.flatnonzero(spins[i]*H[i]<0)
            if col.size:
                changed=True
                spins[i,col]*=-1
                H[:,col]+=2*A[:,i,None]*spins[i,col]
        if not changed:break
    idx=np.argmax((H*spins).sum(axis=0))
    return target,spins[:,idx]

def certify(J,diagonal,spin):
    n=len(J);m=3*n
    assert J.shape==(n,n) and np.array_equal(J,J.T) and not np.diag(J).any()
    assert np.all(np.abs(J).sum(1)==6) and np.all(np.abs(spin)==1)
    # The factor can come from any numerical routine. Only its integer
    # entries are used to bound the energy and no eigenvalue is trusted.
    A=np.diag(diagonal.astype(float)/SCALE)-J
    L=np.rint(np.linalg.cholesky(A)*SCALE).astype(np.int64)
    assert abs(L).max()<=4*SCALE and n<=160
    Z=L@L.T+SCALE*SCALE*J
    D=np.abs(Z).sum(axis=1)
    assert np.all(np.diag(Z)>=0)
    # Residual diag(D)-Z is symmetric diagonally dominant with nonnegative
    # diagonal, so any s has s'Js <= sum(D)/SCALE**2.
    den=4*SCALE*SCALE
    num=2*m*SCALE*SCALE-int(D.sum())
    lower=-((-num)//den)
    upper=(2*m-int(spin@J@spin))//4
    lower+=int((upper-lower)%2)
    assert 0<=lower<=upper
    return lower,upper

def cells():
    for phase in ('main','scan'):
        for n in SIZES:
            for g in range(50):
                part='first' if phase=='main' and g<10 else 'full'
                name=f'n{n}_r{g:02d}_{part}'
                path=OUT/phase/(name+'_network_v2.csv')
                bounds={r['config']:r for r in read(OUT/phase/(name+'_bounds_v2.csv'))}
                z=read(path)
                E=np.array([list(map(int,e.split('-'))) for e in z[0]['edges'].split()])
                for r in z:
                    p,c=map(int,r['config'].split('_'))
                    a=bounds[r['config']]
                    lo,hi=int(a['lower']),int(a['upper'])
                    lo+=(hi-lo)%2
                    yield phase,n,g,p,c,E,r['negative_indices'],lo,hi

def calc(args):
    key,ref=args
    phase,n,g,p,c,E,idx,lo,hi=key
    head=dict(phase=phase,n=n,network=g,pct=p,config=c,parity_lower=lo,original_upper=hi)
    i,j=E.T
    J=np.zeros((n,n),np.int64);sg=np.ones(len(i),np.int64)
    sg[list(map(int,idx.split()))]=-1;J[i,j]=sg;J[j,i]=sg
    if lo==hi:
        # Exact assignments need no further search.
        return dict(**head,dual_lower='',trial_upper='',intersect_low=lo,intersect_high=hi,
                    cholesky_target='',trial_witness='')
    if ref is None:
        D,w=propose(J,np.random.default_rng(seed(727,n,g,p,c)))
    else:
        D=np.fromstring(ref['cholesky_target'],sep=' ',dtype=np.int64)
        w=np.array([1 if s=='1' else -1 for s in ref['trial_witness']],np.int64)
    low,up=certify(J,D,w)
    assert int(((w[i]*w[j])*sg<0).sum())==up
    assert max(lo,low)<=min(hi,up)
    row=dict(**head,dual_lower=low,trial_upper=up,intersect_low=max(lo,low),
             intersect_high=min(hi,up),cholesky_target=' '.join(map(str,D)),
             trial_witness=''.join('1' if z>0 else '0' for z in w))
    return row

def dual_bounds(fresh=False):
    file=out('dual_bounds')
    saved=read(file) if not fresh and file.is_file() else None
    entries=list(cells())
    assert len(entries)==13650
    if saved is not None:assert len(saved)==len(entries)
    result=[]
    for i,x in enumerate(entries):
        ref=None if saved is None else saved[i]
        row=calc((x,ref))
        if ref is not None:assert all(str(z)==ref[k] for k,z in row.items())
        result.append(row)
        if i%2000==1999:print("Checked",i+1,"assignments",flush=True)
    if saved is None:write(file,result)
    print('Dual lower bounds improved',sum(r['intersect_low']>r['parity_lower'] for r in result),
          'upper bounds improved',sum(r['intersect_high']<r['original_upper'] for r in result),flush=True)

if __name__=='__main__':dual_bounds(fresh=True)
