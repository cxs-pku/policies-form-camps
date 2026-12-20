"""Recompute Fig. 4 in integer units and report support side by side.

For K placements on one graph, use X = lower + upper in edge counts and
Y = the sum of qualifying pair counts over R repeats. The cross-product
sum X (K Y - sum Y) is K times the centered cross product. The multiplier
2 M / (R choose(N,2)) restores the plotted units. Only the final division
and percentile interpolation need floating point. This also checks for
false contrasts caused by subtracting nearly equal floating point means.
"""
import math
from collections import defaultdict
from fractions import Fraction
import numpy as np
from simulation_v2 import OUT, read, write, out

def observations(phase):
    counts=defaultdict(dict)
    if phase=='fresh':
        for z in read(out('replication_paths')):
            key=tuple(int(z[k]) for k in ('n','pct','graph','placement'))
            repeat=int(z['repeat'])
            assert repeat not in counts[key]
            counts[key][repeat]=int(z['qualifying'])
        return counts
    for f in sorted((OUT/phase).glob('*_metrics_v2.csv')):
        # Unlike packed states, the stored metric rows already include the repeat offset.
        for z in read(f):
            if z['pct']=='0':continue
            key=tuple(int(z[k]) for k in ('n','pct','network','config'))
            repeat=int(z['replicate'])
            count=float(z['opposite'])*math.comb(key[0],2)
            assert abs(count-round(count))<1e-8 and repeat not in counts[key]
            counts[key][repeat]=round(count)
    return counts

def blocks(phase):
    counts=observations(phase)
    nrep=2 if phase=='density' else 10
    groups=defaultdict(dict)
    fresh=phase=='fresh'
    for z in read(out('replication_bounds' if fresh else phase+'_configurations')):
        if z['pct']=='0':continue
        n,p,g,k=key=tuple(int(z[f]) for f in ('n','pct','graph' if fresh else 'network','placement' if fresh else 'config'))
        v=counts.pop(key)
        assert sorted(v)==list(range(nrep))
        l,h=int(z['lower']),int(z['upper'])
        l+=(3*n*p//100-l)%2
        assert 0<=l<=h and (h-3*n*p//100)%2==0
        if not fresh:
            assert abs(sum(v.values())/(math.comb(n,2)*nrep)-float(z['opposite']))<1e-14
            assert abs((l+h)/(6*n)-float(z['f_mid']))<1e-14
        groups[n,p][g,k]=(l,h,sum(v.values()))
    assert not counts
    return groups

def check_block(n,block,k,r,reference):
    cells=np.array([[block[g,c] for c in range(k)] for g in range(50)],dtype=np.int64)
    lo,hi,y=cells.transpose(2,0,1)
    x=lo+hi
    xc=k*x-x.sum(axis=1,keepdims=True)
    yc=k*y-y.sum(axis=1,keepdims=True)
    a=(x*yc).sum(1)
    b=(x*xc).sum(1)
    assert (b>=0).all() and (a[b==0]==0).all()
    assert np.array_equal(b>0,np.any(x!=x[:,0:1],axis=1))
    g=int((b>0).sum())
    m=3*n
    scale=r*math.comb(n,2)
    num=2*m*int(a.sum())
    den=scale*int(b.sum())
    coef=Fraction(num,den) if den else None
    L=int(np.minimum(lo*yc,hi*yc).sum())
    U=int(np.maximum(lo*yc,hi*yc).sum())
    signed='not_estimable' if not g else 'negative' if U<0 else 'positive' if L>0 else 'zero' if L==U==0 else 'unresolved'
    draws=np.random.default_rng(381017+n).integers(50,size=(2000,50))
    bn=a[draws].sum(1)*2*m
    bd=b[draws].sum(1)*scale
    defined=bd>0
    ci=np.quantile(bn[defined]/bd[defined],[.025,.975]) if g>1 else [np.nan,np.nan]
    assert g==int(reference['informative'])
    lost=int(np.count_nonzero(~defined))
    assert lost==int(reference.get('undefined_draws',reference.get('undefined')))
    f=reference.get('midpoint_slope',reference.get('slope'))
    assert math.isclose(float(f),float(coef),abs_tol=1e-11) if den else math.isnan(float(f))
    assert np.allclose(ci,[float(reference['lo']),float(reference['hi'])],rtol=0,atol=1e-11,equal_nan=True)
    rev={'?':'unresolved','-':'negative','+':'positive','0':'zero','NA':'not_estimable'}
    assert rev.get(reference['sign'],reference['sign'])==signed
    for bound,name,other in [(L,'numerator_low','min_num'),(U,'numerator_high','max_num')]:
        alt=reference.get(name,reference.get(other))
        assert math.isclose(bound/(k*m*scale),float(alt),abs_tol=1e-11)
    return dict(graphs=g,lost_draws=lost,slope=float(coef) if den else '',
                lower_95=float(ci[0]) if g>1 else '',upper_95=float(ci[1]) if g>1 else '',
                sign=signed,integer_ratio=str(coef) if den else '',
                single_graph=int(np.flatnonzero(b)[0]) if g==1 else '',
                max_graph_weight=float(b.max()/b.sum()) if den else '')

def diagnose():
    original=blocks('density')
    same={**blocks('main'),**blocks('scan')}
    new=blocks('fresh')
    key=lambda z:(int(z['n']),int(z['pct']))
    multiple=read(out('scan_convergence'))
    small={key(z):z for z in read(out('density_slopes'))}
    extra={key(z):z for z in multiple if z['placements']=='2' and z['paths_per_placement']=='10'}
    grid={key(z):z for z in read(out('fig04_frustration_slopes_data'))}
    independent={key(z):z for z in read(out('replication_slopes'))}
    assert set(small)==set(original)==set(extra) and len(original)==18
    assert set(same)==set(new)==set(grid)==set(independent) and len(same)==27
    summaries=[]
    for (n,p) in sorted(same):
        ref=grid[n,p]
        row=dict(n=n,negative_pct=p,series=ref['phase'])
        trials=[('initial',original,2,2,small),('more_runs',same,2,10,extra),
                ('plotted',same,10,10,grid),('independent',new,10,10,independent)]
        for name,src,k,r,refs in trials:
            if (n,p) not in refs:continue
            stats=check_block(n,src[n,p],k,r,refs[n,p])
            if k==2:
                stats={key:v for key,v in stats.items() if key in ('graphs','lost_draws','slope','single_graph')}
            row.update({name+'_'+key:v for key,v in stats.items()})
        if n==40 and p==10:
            g=row['initial_single_graph']
            assert sorted(original[n,p][g,z] for z in (0,1))==[(10,10,0),(12,12,0)]
            assert row['initial_slope']==row['more_runs_slope']==0
        if (n,p) in original:
            assert row['initial_graphs']==row['more_runs_graphs']
            assert row['initial_graphs']<=row['plotted_graphs']
        assert len(same[n,p])==len(new[n,p])==500
        row['exact_minima']=sum(l==h for l,h,_ in same[n,p].values())
        row['integer_crosscheck']='pass'
        summaries.append(row)
    columns=list(dict.fromkeys(k for z in summaries for k in z))
    write(out('fig04_diagnosis'),[{k:z.get(k,'') for k in columns} for z in summaries])
    print('Integer checks agree in all 90 comparisons across the 27 Figure 4 conditions.')
if __name__=='__main__':diagnose()
