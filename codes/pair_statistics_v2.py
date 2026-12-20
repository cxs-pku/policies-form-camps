"""Reconstruct finite-window pair statistics from the archived country states.
Shares and slopes are expressed as fractions. Percentages label design conditions.
"""
import base64
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

from simulation_v2 import OUT, out, unpack, write as write_csv
def write(tag, rows):
    write_csv(out(tag),rows)
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as h:
        yield from csv.DictReader(h)
def table(tag):
    return read(OUT/(tag+"_v2.csv"))
def emp():
    panels=defaultdict(lambda:defaultdict(dict))
    for z in table('case_panel'):
        if z['included_complete_cohort']=='1':
            panels[z['policy']][z['country']][int(z['year'])]=int(float(z['state']))
    rows=[]; patterns=[]
    for name,panel in sorted(panels.items()):
        years=sorted(next(iter(panel.values())))
        x=np.array([[states[t] for t in years] for states in panel.values()])
        n,t=x.shape
        i,j=np.triu_indices(n,1)
        delta=x[i]-x[j]
        opp=(delta!=0).sum(1)*10>=9*t
        from collections import Counter
        histories=Counter(''.join(map(str,row)) for row in x)
        for key,freq in sorted(histories.items()):
            comp=key.translate(str.maketrans('01','10'))
            patterns.append(dict(policy=name,states=key,units=freq,opposite_history=comp,
                    complementary_units=histories[comp],unique_opposite_pairs=freq*histories[comp] if key<comp else 0))
        flipped=np.any(delta==1,axis=1)&np.any(delta==-1,axis=1)
        switches=(np.diff(x,axis=1)!=0).any(1).astype(int)
        changes=switches[i]+switches[j]
        counts=np.bincount(changes[opp],minlength=3)
        assert opp.sum()==next(int(z['observed_pairs']) for z in table('case_summary') if z['policy']==name)
        assert counts[0]==(x.sum(1)==0).sum()*(x.sum(1)==t).sum()
        weighted=""
        if name=="smoke":
            yrs=(delta[:,:-1]!=0)@np.diff(years)
            weighted=(yrs*10>=9*(years[-1]-years[0])).sum()
            assert weighted==1740 and years[-1]-years[0]==17
        rows.append(dict(policy=name,countries=n,waves=t,pairs=len(i),qualify=opp.sum(),
             always_zero=(x.sum(1)==0).sum(),always_one=(x.sum(1)==t).sum(),
             neither_changed=counts[0],only_one_changed=counts[1],both_changed=counts[2],
             neither_fraction=counts[0]/opp.sum(),qualify_exchanged_sides=(opp&flipped).sum(),
             already_opposite_at_start=(opp&(delta[:,0]!=0)).sum(),
             entries=(np.diff(x,axis=1)==1).sum(),exits=(np.diff(x,axis=1)==-1).sum(),
             smoke_at_least_16_years=weighted))
    write('policy_pairs',rows)
    write('policy_sequences',patterns)
    assert sum(r['unique_opposite_pairs'] for r in patterns if r['policy']=='tax')==3659

def support():
    rows=[]
    for phase in ('main','density','scan'):
        d=defaultdict(lambda:defaultdict(list))
        for z in table(phase+'_configurations'):
            if int(z['pct']):
                d[int(z['n']),int(z['pct'])][int(z['network'])].append(int(z['lower'])+int(z['upper']))
        for (n,p),nets in sorted(d.items()):
            a=np.array([nets[i] for i in sorted(nets)])
            informative=np.ptp(a,axis=1)>0
            # Same index resampling as analysis_v2.py. Zero-variance samples have no slope.
            b=np.random.default_rng(381017+n).integers(len(nets),size=(2000,len(nets)))
            empty=(~informative[b].any(axis=1)).sum()
            rows.append(dict(phase=phase,n=n,negative_pct=p,networks=len(a),informative=informative.sum(),
                configs_per_graph=a.shape[1],bootstrap_draws=2000,undefined_draws=empty))
    write('network_support',rows)
    levels=[]
    for phase in ('beta025','main','beta100','random_graph','sensitivity'):
        dd=defaultdict(list)
        for z in table(phase+'_configurations'):
            dd[int(z['n']),int(z['pct'])].append(z)
        for (n,p),v in sorted(dd.items()):
            levels.append(dict(setting=phase,n=n,negative_pct=p,graphs=len(set(z['network'] for z in v)),
                sign_draws_per_graph=sum(z['network']==v[0]['network'] for z in v),repeats=v[0]['trajectories'],
                trajectories=sum(int(z['trajectories']) for z in v),mean_opposition=np.mean([float(z['opposite']) for z in v]),
                mean_alignment=np.mean([float(z['same']) for z in v]),mean_unsatisfied=np.mean([float(z['unsatisfied']) for z in v])))
    write('response_levels',levels)

@lru_cache(maxsize=4)
def edges(n):
    return np.triu_indices(n,1)
def distance(x):
    n=x.shape[1]
    i,j=edges(n)
    packed=np.packbits(x.T,axis=1)
    words=np.pad(packed,((0,0),(0,(-packed.shape[1])%8))).copy().view(np.uint64)
    d=np.bitwise_count(words[i]^words[j]).sum(1,dtype=np.int16)
    return d
def overlap():
    records=[]
    for fp in sorted((OUT/"extended").glob("*_states_v2.csv")):
        for z in read(fp):
            x=unpack(z)
            assert len(x)==801
            a=distance(x[201:401])>=180
            b=distance(x[601:801])>=180
            inter=(a&b).sum()
            union=(a|b).sum()
            records.append(dict(n=z['n'],network=z['network'],negative_pct=z['config'].split('_')[0],
                config=z['config'],seed=z['seed'],pairs=len(a),early=a.sum(),late=b.sum(),
                intersection=inter,union=union,jaccard=inter/union if union else "",
                expected_intersection_if_relabelled=int(a.sum())*int(b.sum())/len(a),
                category=("both_empty" if not union else "one_empty" if not a.any() or not b.any() else "disjoint" if not inter else "overlap"),
                abs_difference=abs(a.mean()-b.mean())))
    assert len(records)==120
    write("window_membership",records)
    groups=['both_empty','one_empty','disjoint','overlap']
    rows=[]
    for s in ['all',0,15,30,45]:
        subset=[r for r in records if s=='all' or int(r['negative_pct'])==s]
        d=np.array([r['abs_difference'] for r in subset])
        j=[r['jaccard'] for r in subset if r['union']]
        # A single random permutation of the country labels in the later window
        # preserves every pair inside that window, including shared endpoints.
        # A given earlier pair maps to a later pair with probability 1 / C(N,2).
        both=[r['jaccard'] for r in subset if min(r['early'],r['late'])>0]
        drop=max(subset,key=lambda r:r['intersection'])
        minus=[r for r in subset if r is not drop]
        rows.append(dict(negative_pct=s,tracks=len(subset),**{k:sum(r['category']==k for r in subset) for k in groups},
              median_abs=np.median(d),p95_abs=np.quantile(d,.95),max_abs=d.max(),nonempty_union=len(j),
              median_jaccard=np.median(j) if j else "",mean_jaccard=np.mean(j) if j else "",
              both_nonempty=len(both),median_jaccard_both_nonempty=np.median(both) if both else "",
              total_intersections=sum(int(r['intersection']) for r in subset),
              expected_intersections=sum(r['expected_intersection_if_relabelled'] for r in subset),
              largest_intersection=int(drop['intersection']),
              intersections_without_largest=sum(int(r['intersection']) for r in minus),
              expected_without_largest=sum(r['expected_intersection_if_relabelled'] for r in minus)))
    write('window_overlap_summary',rows)
    print('120 window checks, both empty',sum(r['union']==0 for r in records),
          'nonempty intersection',sum(r['intersection']>0 for r in records),
          'median Jaccard among nonempty unions',np.median([r['jaccard'] for r in records if r['union']]))

def main():
    counts=defaultdict(list)
    thresholds=(80,85,90,95)
    for fp in sorted((OUT/'main').glob('*_states_v2.csv')):
        net=int(fp.name.split('_')[1][1:])
        graph={z['config']:z for z in read(fp.with_name(fp.name.replace('_states_','_network_')))}
        ed=next(iter(graph.values()))['edges']
        assert all(z['edges']==ed for z in graph.values())
        i,j=np.array([list(map(int,e.split('-'))) for e in ed.split()]).T
        assert len(i)==3*int(next(iter(graph.values()))['n'])
        neg={}
        for key,row in graph.items():
            neg[key]=np.zeros(len(i),bool)
            neg[key][[int(k) for k in row['negative_indices'].split()]]=True
        for z in read(fp):
            n=int(z['n'])
            p,c=map(int,z['config'].split('_'))
            x=unpack(z)
            assert x.shape==(401,n)
            d=distance(x[201:401])
            hist=np.bincount(d,minlength=201)
            values=[hist[2*u:].sum()/len(d) for u in thresholds]
            values.extend((hist[:21].sum()/len(d),np.mean((1.-d.astype(float)/100.)**2)))
            # Decompose pair order into what is fixed by adoption totals and
            # what depends on variation in relative positions among pairs.
            k=x[201:401].sum(1,dtype=np.int32)
            dbar=np.mean(k*(n-k))/len(d)
            fixed=(1.-2.*dbar)**2
            heterogeneity=np.var(d.astype(float)/100.)
            assert abs(fixed+heterogeneity-values[-1])<2.e-14
            values.extend([fixed,heterogeneity])
            # Satisfaction changes between sweep endpoints exactly when
            # one endpoint switches. Count from signed violations, then
            # verify by counting edges across the set of switching nodes.
            window=x[201:401]
            bad=(window[:,i]!=window[:,j])^neg[z['config']]
            changed=window[1:]!=window[:-1]
            edge_flips=(bad[1:]!=bad[:-1]).sum(axis=1)
            assert np.array_equal(edge_flips,(changed[:,i]!=changed[:,j]).sum(axis=1))
            assert not np.any(edge_flips%2)
            h=changed.sum(1,dtype=np.int64)
            pair_flips=h*(n-h)
            assert np.all(pair_flips>=edge_flips)
            edge_rate=edge_flips.mean()/len(i)
            pair_rate=pair_flips.mean()/len(d)
            values.extend([edge_rate,pair_rate,edge_rate-pair_rate,bad.mean()])
            counts[n,p,net,c].append(values)
    assert len(counts)==4650 and all(len(v)==10 for v in counts.values())
    cells=defaultdict(list)
    configs=[]
    for z in table('main_configurations'):
        n,p,g,c=[int(z[k]) for k in ('n','pct','network','config')]
        val=np.mean(counts[n,p,g,c],axis=0)
        assert abs(val[2]-float(z['opposite']))<1e-12 and abs(val[4]-float(z['same']))<1e-12
        assert abs(val[11]-float(z['unsatisfied']))<1.e-12
        configs.append(dict(**z,opp80=val[0],opp85=val[1],opp95=val[3],Q200=val[5],count_term=val[6],dispersion_term=val[7],
                            edge_turnover=val[8],pair_turnover=val[9],turnover_gap=val[10]))
        if p:
            cells[n,p].append([g,c,float(z['f_low']),float(z['f_high']),*val[:6],float(z['unsatisfied']),*val[6:11]])
    write('pair_configurations',configs)
    levels=[]
    for n in (40,80,160):
        for p in (0,15,30,45):
            v=[z for z in configs if int(z['n'])==n and int(z['pct'])==p]
            b=np.random.default_rng(381017+n).integers(50,size=(2000,50))
            for metric in ('opposite','same','unsatisfied','Q200','opp80','opp85','opp95','count_term','dispersion_term','edge_turnover','pair_turnover','turnover_gap'):
                a=np.array([float(z[metric]) for z in v]).reshape(50,-1).mean(1)
                l,u=np.quantile(a[b].mean(1),[.025,.975])
                levels.append(dict(n=n,pct=p,metric=metric,mean=a.mean(),lo=l,hi=u))
    write('pair_levels',levels)
    rows=[]; influence=[]
    for (n,p),data in sorted(cells.items()):
        a=np.array(sorted(data)).reshape(50,10,-1)
        assert (a[:,:,0]==np.arange(50)[:,None]).all()
        lo,hi=a[:,:,2],a[:,:,3]
        x=np.rint((lo+hi)*3*n)/(6*n)
        x=np.where(np.ptp(x,axis=1)[:,None]>0,x-x.mean(1,keepdims=True),0.)
        sxx=(x*x).sum(1)
        idx=np.random.default_rng(381017+n).integers(50,size=(2000,50))
        metrics=['opposition']*4+['alignment','Q200','unsatisfied','count_term','dispersion_term','edge_turnover','pair_turnover','turnover_gap']
        for column,metric in enumerate(metrics,4):
            threshold=thresholds[column-4] if column<8 else (90 if column==8 else "")
            y=a[:,:,column]
            centered=np.where(np.ptp(y,axis=1)[:,None]>0,y-y.mean(axis=1,keepdims=True),0.)
            sxy=(x*centered).sum(1)
            b=sxy.sum()/sxx.sum()
            low=np.minimum(lo*centered,hi*centered).sum()
            high=np.maximum(lo*centered,hi*centered).sum()
            boot=sxy[idx].sum(1)/sxx[idx].sum(1)
            q1,q2=np.quantile(boot,[.025,.975])
            if metric=='opposition' and threshold==90:
                loo=(sxy.sum()-sxy)/(sxx.sum()-sxx)
                for graph,value in enumerate(loo):
                    influence.append(dict(n=n,pct=p,omitted_graph=graph,slope=value,
                                      full=b,change=value-b,weight=sxx[graph]/sxx.sum()))
                ref=next(z for z in table('slopes') if z['phase']=='main' and int(z['pct'])==p and int(z['n'])==n and z['outcome']=='opposite')
                assert np.allclose([b,q1,q2],[float(ref[k]) for k in ['midpoint_slope','lo','hi']],rtol=0,atol=1.e-10)
            rows.append(dict(n=n,negative_pct=p,metric=metric,threshold_pct=threshold,mean=y.mean(),
                midpoint_slope=b,bootstrap_025=q1,bootstrap_975=q2,numerator_min=low,numerator_max=high,
                sign_bound='negative' if high<0 else ('positive' if low>0 else 'unresolved')))
    write('threshold_checks',[z for z in rows if z['metric'] in ('opposition','alignment','Q200','unsatisfied')])
    turnover=[z for z in rows if z['metric'] in ('edge_turnover','pair_turnover','turnover_gap')]
    for (n,p) in cells:
        a,b,c=[z for z in turnover if z['n']==n and z['negative_pct']==p]
        assert all(abs(a[k]-b[k]-c[k])<1.e-11 for k in ['mean','midpoint_slope'])
    write('turnover_slopes',turnover)
    parts=[z for z in rows if z['metric'] in ('Q200','count_term','dispersion_term')]
    for (n,p) in cells:
        a,b,c=[z for z in parts if z['n']==n and z['negative_pct']==p]
        assert all(abs(a[k]-b[k]-c[k])<1.e-11 for k in ['mean','midpoint_slope'])
    write('order_decomposition',parts)
    write('graph_deletion',influence)
    print('Verified every main configuration and the nine archived 90% midpoint slopes and intervals.')
    for t in thresholds:
        r=[z for z in rows if z['metric']=='opposition' and z['threshold_pct']==t]
        print('Threshold, negative midpoints, negative bootstrap intervals, negative sign bounds', t,
            sum(z['midpoint_slope']<0 for z in r),sum(z['bootstrap_975']<0 for z in r),sum(z['sign_bound']=='negative' for z in r))

def pair_statistics():
    emp()
    support()
    overlap()
    main()

if __name__=='__main__':pair_statistics()

