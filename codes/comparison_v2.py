"""Contrast original, nested expansion, and ground-state envelopes.
Only network clusters are resampled. The signs do not come from the bootstrap.
"""
from collections import defaultdict,Counter
import itertools, math
import numpy as np
from simulation_v2 import OUT,SIZES,PROPORTIONS,DENSITY_PROPORTIONS,out,read,write,unpack,MATCHED_BETA,seed

def slope_stats(l,h,m,y,idx):
    # Integer half-count units avoid spurious variation for tied assignments.
    def center(z):
        return np.where(np.ptp(z,axis=1)[:,None]>0,z-z.mean(axis=1,keepdims=True),0.)
    def ratio(a,b):
        return np.divide(a,b,out=np.full(np.shape(a),np.nan),where=b>0)
    x=center(l+h)/(2*m)
    d=center(y)
    xx=(x*x).sum(1);xy=(x*d).sum(1)
    # Subtract a constant per graph before bounding. This also avoids small
    # floating point artifacts from a large common origin.
    a=(l-l[:,:1])/m; b=(h-l[:,:1])/m
    bot=np.minimum(a*d,b*d).sum(1);top=np.maximum(a*d,b*d).sum(1)
    L=bot.sum();U=top.sum()
    mid=ratio(xy.sum(),xx.sum()).item()
    var=xx[idx].sum(1)
    boot=ratio(xy[idx].sum(1),var)
    support=int(np.count_nonzero(xx))
    cil,ciu=np.nanquantile(boot,[.025,.975]) if support>1 else (np.nan,np.nan)
    under=top[idx].sum(1)<-1.e-14
    over=bot[idx].sum(1)>1.e-14
    def sl(z):
        z=center(z)/m
        return ratio((z*d).sum(),(z*z).sum()).item()
    # Distinct assignment pairs with disjoint closed intervals.
    i,j=np.triu_indices(y.shape[1],1)
    ordered=(l[:,i]>h[:,j]).astype(int)-(l[:,j]>h[:,i]).astype(int)
    delta=(y[:,i]-y[:,j])*ordered
    mask=ordered!=0
    drop=ratio(xy.sum()-xy,xx.sum()-xx)
    return dict(slope=mid,lo=cil,hi=ciu,informative=support,undefined=int(np.sum(var==0)),
                min_num=L,max_num=U,sign='NA' if not support else '-' if U< -1e-14 else '+' if L>1e-14 else '0' if np.all(l==h) and abs(mid)<1.e-14 else '?',
                signed_negative_boot=int(under.sum()),signed_positive_boot=int(over.sum()),
                all_boot=len(idx),lower_slope=sl(l),upper_slope=sl(h),exact=(l==h).sum(),
                gap_pp=100*(h-l).mean()/m,within_sd_pp=100*np.sqrt(np.mean(x*x)),
                distinct_orderings=int(mask.sum()),orderable_graphs=int(mask.any(1).sum()),
                lower_outcome_high_f=int((delta< -1.e-14).sum()),higher_outcome_high_f=int((delta>1.e-14).sum()),
                mean_high_minus_low_pp=delta[mask].mean()*100 if mask.any() else '',
                drop_low=np.nanmin(drop) if support>1 else '',drop_high=np.nanmax(drop) if support>1 else '',
                max_weight=xx.max()/xx.sum() if support else '',max_weight_network=xx.argmax() if support else '',
                graph_numerators_negative=int((xy< -1e-14).sum()),graph_numerators_positive=int((xy>1e-14).sum()))

def summarize():
    base=read(out('dual_bounds'))
    dual={(int(v['n']),int(v['network']),int(v['pct']),int(v['config'])):v for v in base}
    data=defaultdict(list)
    for phase in ['main','scan','density']:
        for v in read(out(phase+'_configurations')):
            if int(v['pct']):data[phase,int(v['n']),int(v['pct'])].append(v)
    slope_ref={(v['phase'],int(v['n']),int(v['pct'])):v for v in read(out('slopes')) if v['outcome']=='opposite'}
    rows=[];small=[];comparison=[];cells=[]
    for (phase,n,p),v in sorted(data.items()):
        m=3*n
        def col(s):return np.array([float(z[s]) for z in v]).reshape(50,-1)
        raw,l,h,y=[col(k) for k in ('raw_lower','lower','upper','opposite')]
        B=[dual[n,int(z['network']),p,int(z['config'])] for z in v]
        def dcol(s):return np.array([float(z[s]) for z in B]).reshape(50,-1)
        assert np.array_equal(dcol('parity_lower'),l) and np.array_equal(dcol('original_upper'),h)
        dl=dcol('intersect_low');dh=dcol('intersect_high')
        idx=np.random.default_rng(381017+n).integers(50,size=(2000,50))
        info=dict(phase=phase,n=n,pct=p)
        for name,i,j in [('unrounded',raw,h),('parity',l,h),('intersection',dl,dh)]:
            r=slope_stats(i,j,m,y,idx)
            if name=='parity':
                z=slope_ref[phase,n,p]
                assert np.allclose([r[k] for k in ('slope','lo','hi')],[float(z[k]) for k in ('midpoint_slope','lo','hi')],equal_nan=True,atol=1e-10)
            rows.append(dict(**info,method=name,**r))
        if phase=='scan':
            v0=data['density',n,p]
            mat=np.array([float(z['opposite']) for z in v0]).reshape(50,2)
            for s_count,repeats in [(2,2),(2,10),(10,10)]:
                response=mat if repeats==2 else y[:,:s_count]
                comparison.append(dict(**info,placements=s_count,paths_per_placement=repeats,
                    **slope_stats(l[:,:s_count],h[:,:s_count],m,response,idx)))
            # Cross-check the ratio from all pairwise secants, separately from Eq. 9.
            i,j=np.triu_indices(y.shape[1],1)
            x=(l+h)/(2*m)
            dx=x[:,i]-x[:,j];dy=y[:,i]-y[:,j]
            if (dx*dx).sum():
                assert np.isclose((dx*dy).sum()/(dx*dx).sum(),float(slope_ref[phase,n,p]['midpoint_slope']))
        if phase=='main' and (n,p)==(40,15):
            assert (l==h).all()
            for cost in sorted(np.unique(l)):
                small.append(dict(violations=int(cost),frustration=cost/m,configurations=(l==cost).sum(),
                               persistent_opposition=y[l==cost].mean(),alignment=col('same')[l==cost].mean()))
            for g in range(50):
                if {16,18}<=set(l[g]):
                    u,w=[y[g,l[g]==t].mean() for t in (16,18)]
                    cells.append(dict(graph=g,mean16=u,mean18=w,drop_pp=100*(u-w)))
    write(out('bounds_joint'),rows)
    write(out('scan_convergence'),comparison)
    write(out('exact_levels'),small)
    write(out('exact_matched'),cells)
    d=np.array([r['drop_pp'] for r in cells])
    b=np.random.default_rng(381057).integers(len(d),size=(2000,len(d)))
    lo,hi=np.quantile(d[b].mean(1),[.025,.975])
    write(out('exact_contrast'),[dict(graphs=len(d),mean_drop_pp=d.mean(),low=lo,high=hi)])
    print('Parity, alternate endpoints, paired contrasts and joint graph bounds verified.')

def matched():
    records=[];checks=[]
    base=defaultdict(dict)
    for phase in ['main',*MATCHED_BETA]:
        beta=MATCHED_BETA.get(phase,.5)
        for n in SIZES:
            vals=defaultdict(list)
            for g in range(10):
                part='first' if phase=='main' else 'full'
                stem=OUT/phase/f'n{n}_r{g:02d}_{part}'
                x=read(str(stem)+'_metrics_v2.csv')
                net=read(str(stem)+'_network_v2.csv')
                info=[(z['edges'],z['config'],z['negative_indices']) for z in net]
                if phase=='main':base[n,g]['graph']=info
                assert base[n,g]['graph']==info and len(x)==155 and all(float(z.get('beta',.5))==beta for z in net)
                for z in x:
                    assert int(z['seed'])==seed(2,n,g,3,int(z['replicate']))
                    vals[int(z['pct']),g].append(float(z['opposite']))
            for q in PROPORTIONS:
                y=np.array([np.mean(vals[q,g]) for g in range(10)])
                if phase=='main':base[n,q]['opp']=y
                delta=y-base[n,q]['opp']
                b=np.random.default_rng(381017+n).integers(10,size=(2000,10))
                lo,hi=np.quantile(delta[b].mean(1),[.025,.975])
                records.append(dict(n=n,pct=q,beta=beta,graphs=10,placement_count=1 if q==0 else 10,repeats=5,
                            mean=y.mean(),delta_from_matched_050=delta.mean(),paired_lo=lo,paired_hi=hi,
                            random_variance_factor=5*math.tanh(beta)**2,
                            uniform_factor=5*(1-2*q/100)*math.tanh(beta)))
    for n in SIZES:
        for g in range(50):
            def raw(phase,key):
                return read(OUT/phase/f'n{n}_r{g:02d}_full_{key}_v2.csv')
            a={(z['config'],z['seed']):z['states'] for z in raw('density','states')}
            b={(z['config'],z['seed']):z['states'] for z in raw('scan','states')}
            assert len(a)==24 and len(b)==600 and all(b[k]==v for k,v in a.items())
            raw_config=raw('scan','network')
            original=read(OUT/'main'/('n%d_r%02d_%s_network_v2.csv'%(n,g,'first' if g<10 else 'full')))[0]
            for z in raw_config:
                p,c=map(int,z['config'].split('_'))
                assert z['edges']==original['edges'] and int(z['sign_seed'])==seed(2,n,g,2,p,c)
                sel=np.random.default_rng(int(z['sign_seed'])).choice(3*n,3*n*p//100,replace=False)
                assert sorted(sel)==list(map(int,z['negative_indices'].split()))
            assert len(raw_config)==60
            assert all(int(z['seed'])==seed(2,n,g,3,int(z['replicate'])) for z in raw('scan','metrics'))
            checks.append(dict(n=n,graph=g,original=len(a),expanded=len(b),identical=sum(b[k]==v for k,v in a.items()),added=len(b)-len(a)))
    write(out('temperature_matched'),records)
    write(out('scan_nesting'),checks)
    print('Verified all 3,600 embedded paths and five temperature contrasts.')

def checks():
    summarize()
    matched()
if __name__=='__main__':checks()
