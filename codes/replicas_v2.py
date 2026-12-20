"""Pair order across independent histories of each fixed bond assignment.
Also apply the transition-count benchmark at three coarser sampling schedules.
"""
import itertools, math
from collections import defaultdict
import numpy as np
from simulation_v2 import OUT,out,read,write,unpack,SIZES,PROPORTIONS
from benchmark_v2 import expected,integer_enumeration
from comparison_v2 import slope_stats

def schedules():
    years={'tax':[2017,2019,2021],'smoke':[2007,2008,*range(2010,2025,2)],
           'parenthood':list(range(1971,2025))}
    result={}
    for panel,dates in years.items():
        # Uniformly rescale the observed dates to [201,400], ties to nearest even.
        # Index 100 is the centre observation of the three-wave sample.
        idx=np.rint((np.array(dates)-dates[0])/(dates[-1]-dates[0])*199).astype(int)
        assert len(set(idx))==len(idx) and idx[0]==0 and idx[-1]==199
        result[panel]=idx
    return result

def run():
    draws=schedules()
    rows=[];aggregate=[];thin=[];direct=[]
    files=sorted((OUT/'main').glob('*_states_v2.csv'))
    groups=defaultdict(list)
    for f in files:
        n,g=(int(z[1:]) for z in f.name.split('_')[:2])
        groups[n,g].append(f)
    assert len(groups)==150
    for (n,g),batch in sorted(groups.items()):
        cfg=defaultdict(list)
        for f in batch:
            for r in read(f):
                p,c=map(int,r['config'].split('_'))
                cfg[p,c].append((int(r['seed']),unpack(r)[201:401]))
        assert len(cfg)==31
        i,j=np.triu_indices(n,1)
        pairs=len(i); R=10
        sn=[]
        for (p,c),data in sorted(cfg.items()):
            assert len(set(seed for seed,_ in data))==len(data)==R
            x=np.stack([states for seed,states in sorted(data)])
            sn.append(x)
            s=x.astype('f')*2-1
            codes=(s.transpose(0,2,1)@s)[:,i,j].astype(np.int64)
            A=(codes**2).sum(dtype=np.int64)
            B=(codes.sum(0)**2).sum(dtype=np.int64)-A
            Q=A/(R*pairs*200**2)
            cross=B/(R*(R-1)*pairs*200**2)
            var=np.var(codes/200.,axis=0,ddof=1).mean()
            assert abs(Q-cross-var)<1.e-14 and cross<=Q+1e-14
            if g==0 and c==0:
                # Recompute via all 45 distinct pairs of replicated histories,
                # using explicit mismatches and no matrix products.
                cor=np.stack([1.-2.*(z[:,i]!=z[:,j]).mean(0) for z in x])
                test=np.mean([np.mean(u*v) for u,v in itertools.combinations(cor,2)])
                assert abs(test-cross)<1.e-13
                direct.append(dict(n=n,pct=p,network=g,config=c,run_pairs=45,explicit=test,
                         formula=cross,absolute_difference=abs(test-cross)))
            rows.append(dict(n=n,network=g,pct=p,config=c,R=R,pairs=pairs,Q200=Q,Qcross=cross,Qvariance=var))
        all_x=np.concatenate(sn)
        prefix=np.repeat([p for p,c in sorted(cfg)],R)
        for label,idx in draws.items():
            x=all_x[:,idx,:];t=len(idx)
            y=x.astype('f')*2-1
            # Integer cutoffs avoid a floating-point definition of a tie.
            sums=(y.transpose(0,2,1)@y)[:,i,j].astype(np.int64)
            hits=(5*sums<=-4*t).sum(1)
            q_observed=np.sum(sums**2,axis=1)/(pairs*t**2)
            obs=hits/pairs
            null,q_expected=expected(x,True)
            if t==3:
                # For full opposition the pair must remain mixed at both transitions.
                k=x.sum(2,dtype=np.int32)
                check=k[:,0]*(n-k[:,0])/pairs
                for w in range(2):
                    E=(x[:,w+1]>x[:,w]).sum(1);L=(x[:,w+1]<x[:,w]).sum(1)
                    a=k[:,w];b=n-a
                    check*=((a-L)*(b-E)+E*L)/np.maximum(1,a*b)
                np.testing.assert_allclose(check,null,rtol=1e-12,atol=1e-15)
            for p in PROPORTIONS:
                use=prefix==p
                if g==0:
                    z=np.where(use)[0][null[use].argmax()]
                    a,b=integer_enumeration(x[z])
                    assert abs(a/b-null[z])<1.e-12
                    a,b=integer_enumeration(x[z],order=True)
                    assert abs(a/b-q_expected[z])<1.e-12
                thin.append(dict(n=n,pct=p,graph=g,schedule=label,observations=t,rule=math.ceil(.9*t),
                       sweeps=' '.join(map(str,idx+201)),paths=use.sum(),observed=obs[use].mean(),
                       expected=null[use].mean(),gap=(obs[use]-null[use]).mean(),
                       Q=q_observed[use].mean(),expected_Q=q_expected[use].mean(),
                       Q_gap=(q_observed[use]-q_expected[use]).mean()))
    write(out('replica_direct'),direct)
    write(out('replica_configurations'),rows)
    write(out('coarse_graphs'),thin)
    main=read(out('pair_configurations'))
    for r,ref in zip(rows,main,strict=True):
        assert all(r[k]==int(ref[k]) for k in ('n','network','pct','config'))
        assert abs(r['Q200']-float(ref['Q200']))<1e-13
        r.update(lower=int(ref['lower']),upper=int(ref['upper']))
    cells=defaultdict(list)
    for z in rows:cells[z['n'],z['pct']].append(z)
    tg=defaultdict(list)
    for z in thin:tg[z['n'],z['pct'],z['schedule']].append(z)
    levels=[]
    for (n,p),values in sorted(cells.items()):
        idx=np.random.default_rng(381017+n).integers(50,size=(2000,50))
        for label,schedule in draws.items():
            sample=tg[n,p,label]
            assert len(sample)==50
            stats=np.array([[q[k] for k in ('observed','expected','gap')] for q in sample])
            interval=np.quantile(stats[idx,2].mean(1),[.025,.975])
            aggregate.append(dict(n=n,pct=p,schedule=label,observations=len(schedule),graphs=50,
                        paths=sum(q['paths'] for q in sample),observed=stats[:,0].mean(),
                        expected=stats[:,1].mean(),gap=stats[:,2].mean(),lo=interval[0],hi=interval[1],
                        **{k:np.mean([q[k] for q in sample]) for k in ('Q','expected_Q','Q_gap')}))
        def col(k):return np.array([z[k] for z in values]).reshape(50,-1)
        lo,hi=col('lower'),col('upper')
        estimates=[]
        for field in ('Q200','Qcross','Qvariance'):
            y=col(field)
            m=y.mean(1); lower,upper=np.quantile(m[idx].mean(1),[.025,.975])
            est=slope_stats(lo,hi,3*n,y,idx)
            levels.append(dict(n=n,pct=p,metric=field,mean=m.mean(),level_lo=lower,level_hi=upper,**est))
            estimates.append(est['slope'])
        if p:assert abs(estimates[0]-estimates[1]-estimates[2])<1.e-10
    write(out('replica_levels'),levels)
    write(out('coarse_comparison'),aggregate)
    print('Verified cross-realization variance and three sampling schedules.',flush=True)
if __name__=='__main__':run()
