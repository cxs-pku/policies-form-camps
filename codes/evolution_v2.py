"""Network summaries, exact trajectory counts and rolling pair order from saved states."""
from collections import defaultdict
import itertools
import numpy as np
from simulation_v2 import OUT,read,write,out,unpack,SIZES,PROPORTIONS,triangle

def rolling_order(x, length=10):
    """All complete windows, including sweep zero, via the temporal overlap identity."""
    n=x.shape[-1]
    s=x.astype('float32')*2-1
    prod=(s @ s.transpose(0,2,1)).astype('float64')**2
    sums=np.pad(prod.cumsum(1).cumsum(2),((0,0),(1,0),(1,0)))
    hi=np.arange(length,x.shape[1]+1)
    lo=hi-length
    square=sums[:,hi,hi]+sums[:,lo,lo]-sums[:,lo,hi]-sums[:,hi,lo]
    return (square/(n*length**2)-1)/(n-1)

def examples():
    triangle()
    cases=[([(0,1),(1,2),(0,2)],[-1,-1,1],[1,-1,1]),
           ([(0,1),(1,2),(0,2)],[1,1,-1],[1,1,1]),
           ([(0,1),(1,2),(2,3),(3,0),(0,2)],[-1,-1,1,1,1],[1,-1,1,1]),
           ([(0,1),(1,2),(2,3),(3,0),(0,2)],[-1,1,1,1,-1],[-1,1,1,1])]
    log=[]
    for panel,(e,sg,x) in zip('ABCD',cases):
        states=list(itertools.product([-1,1],repeat=len(x)))
        def U(s):return sum(s[i]*s[j]*a<0 for (i,j),a in zip(e,sg))
        minimum=min(map(U,states))
        assert U(x)==minimum==(panel in 'BD')
        for s in states:
            log.append(dict(panel=panel,edges=' '.join('%s%s'%('ABCD'[i],'ABCD'[j]) for i,j in e),
                        signs=' '.join(map(str,sg)),spins=' '.join(map(str,s)),U=U(s),minimum=minimum,
                        shown=int(list(s)==x)))
    write(out('example_enumeration'),log)

def evolution():
    examples()
    network_summaries=[]
    by=defaultdict(list)
    for path in sorted((OUT/'main').glob('*_states_v2.csv')):
        n,g=(int(v[1:]) for v in path.name.split('_')[:2])
        by[n,g].append(path)
    assert len(by)==150
    series=[];series50=[];data=[];pairdata=[];gaps=[];gapcheck=defaultdict(list)
    for n in SIZES:
        kk=defaultdict(list)
        observed=defaultdict(list)
        for g in range(50):
            arrays=defaultdict(list)
            signs={}
            for path in by[n,g]:
                metadata=read(path.with_name(path.name.replace('states','network')))
                e=np.array([list(map(int,w.split('-'))) for w in metadata[0]['edges'].split()])
                for row in metadata:
                    sign=np.ones(len(e),dtype=np.int8)
                    sign[list(map(int,row['negative_indices'].split()))]=-1
                    signs[row['config']]=sign
                for z in read(path):
                    arrays[int(z['config'].split('_')[0])].append((z['config'],unpack(z)))
            for p in PROPORTIONS:
                x=np.stack([v for _,v in arrays[p]])
                length=len(x)
                assert x.shape==((100 if p else 10),401,n)
                k=x.sum(axis=2,dtype='int32')
                kk[p].append(k)
                diff=2.*k*(n-k)/(n*(n-1))
                sg=np.stack([signs[label] for label,_ in arrays[p]])
                # Accumulate without keeping a time-by-edge matrix for all paths at once.
                unmatched=np.empty_like(diff)
                for start in range(0,length,10):
                    part=x[start:start+10]
                    unequal=part[:,:,e[:,0]]!=part[:,:,e[:,1]]
                    unmatched[start:start+10]=(unequal!=(sg[start:start+10,None,:]<0)).mean(axis=2)
                q=rolling_order(x[:,:51])
                if g==0:
                    for t in (9,30,50):
                        z=x[0,t-9:t+1].astype(float)*2-1
                        direct=np.mean(((z.T@z/10)**2)[np.triu_indices(n,1)])
                        assert abs(direct-q[0,t-9])<1.e-12
                a=k.mean(0)/n;d=diff.mean(0);u=unmatched.mean(0)
                Q=np.full(401,np.nan);Q[9:51]=q.mean(0)
                observed[p].append(np.stack([a,d,u,Q]))
                for t in range(401):
                    network_summaries.append(dict(n=n,network=g,pct=p,sweep=t,trajectory_count=length,
                        final_window=int(t>=201),adoption=a[t],opposite_pairs=d[t],unsatisfied=u[t],
                        rolling_order_10=Q[t] if 9<=t<=50 else ""))
        for p in PROPORTIONS:
            z=np.stack(observed[p])
            k=np.vstack(kk[p])
            h=2.*k*(n-k)/(n*(n-1))
            assert len(k)==(5000 if p else 500)
            for metric,v in enumerate((k/n,h)):
                quant=np.quantile(v,[.1,.5,.9],axis=0)
                target=1 if metric==0 else .52
                y=np.floor(v*(40/target)+.5).astype(int)
                for t in range(401):
                    hist=np.bincount(y[:,t],minlength=41)
                    assert len(hist)==41 and hist.sum()==len(v)
                    row=dict(n=n,pct=p,sweep=t,tracks=len(v),bin_step=target/40,q10=quant[0,t],
                          q50=quant[1,t],q90=quant[2,t],**{'count_%02d'%i:w for i,w in enumerate(hist)})
                    (data if metric==0 else pairdata).append(row)
            for m,label in enumerate(['adoption','opposite_pairs','unsatisfied','rolling_order_10']):
                for t in range(401):
                    if m==3 and not 9<=t<=50:continue
                    a=z[:,m,t]
                    q1,median,q3=np.quantile(a,[.25,.5,.75])
                    row=dict(n=n,pct=p,metric=label,sweep=t,tracks=len(k),networks=50,mean=a.mean(),
                             q25=q1,median=median,q75=q3)
                    series.append(row)
                    if m and t<=50:series50.append(row)
            for t in [5,10,20,30,40,50]:
                delta=abs(h[:,t].mean()-h[:,201:].mean())
                gapcheck[t].append(delta)
                gaps.append(dict(n=n,pct=p,sweep=t,opposition_mean=h[:,t].mean(),
                        mean_201_400=h[:,201:].mean(),abs_gap=delta))
    write(out("early_comparison"),gaps)
    write(out("early_maxima"),[dict(sweep=t,max_abs_gap=max(gaps)) for t,gaps in sorted(gapcheck.items())])
    write(out("main_timeseries_network"),network_summaries)
    write(out("main_timeseries"),series)
    write(out("fig05_adoption_trajectories_data"),[r for r in data if r['sweep']<=50])
    write(out("fig06_opposition_trajectories_data"),series50)
    write(out("figA2_adoption_data"),data)
    write(out("figA3_disagreement_data"),pairdata)
    print("All adoption and instantaneous pair densities verified for 401 sweeps.",flush=True)
if __name__=='__main__':evolution()
