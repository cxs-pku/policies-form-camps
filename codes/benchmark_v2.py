"""Exact expectation under conditional randomization of transitions.
States are binary, allocations from each previous state follow the hypergeometric law.
"""
import itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from pair_statistics_v2 import OUT, read, write, table, unpack, distance

def expected(x,include_order=False):
    """Uniform random unordered pair, states 0, 1, 2 adopters.
    Track number of waves in agreement, truncating when > floor(T/10).
    Given group sizes and transitions, within-origin allocations are uniform without replacement.
    For a mixed pair the two allocations are independent. Initial labels are fixed, the pair random.
    """
    batch,t,n=x.shape
    k=t//10
    a=x.sum(axis=2,dtype=np.int32).astype(float)
    e=((x[:,1:]==1)&(x[:,:-1]==0)).sum(axis=2,dtype=np.int32).astype(float)
    b=n-a
    hist=np.zeros((batch,3,k+1))
    hist[:,1,0]=2*a[:,0]*b[:,0]/(n*(n-1))
    if k:
        hist[:,0,1]=b[:,0]*(b[:,0]-1)/(n*(n-1))
        hist[:,2,1]=a[:,0]*(a[:,0]-1)/(n*(n-1))
    if include_order:
        # For Q retain the probability, first and second unnormalised moments of
        # the cumulative pair product separately at each pair state, with no cutoff.
        delta=np.array([1.,-1.,1.])
        prob=np.column_stack((b[:,0]*(b[:,0]-1),2*a[:,0]*b[:,0],a[:,0]*(a[:,0]-1)))/(n*(n-1))
        moments=np.stack((prob,prob*delta,prob),axis=2)
    mat=np.empty((batch,3,3))
    for r in range(t-1):
        g0,g1=b[:,r],a[:,r]
        pos0=e[:,r]
        pos1=a[:,r+1]-pos0
        for origin,num,pos in [(0,g0,pos0),(2,g1,pos1)]:
            neg=num-pos
            den=np.maximum(num*(num-1),1.)
            mat[:,0,origin]=neg*(neg-1)/den
            mat[:,1,origin]=2*pos*neg/den
            mat[:,2,origin]=pos*(pos-1)/den
        den=np.maximum(g0*g1,1.)
        mat[:,0,1]=(g0-pos0)*(g1-pos1)/den
        mat[:,1,1]=((g0-pos0)*pos1+pos0*(g1-pos1))/den
        mat[:,2,1]=pos0*pos1/den
        z=mat@hist
        hist[:,1,:]=z[:,1,:]
        hist[:,::2,1:]=z[:,::2,:-1]
        hist[:,::2,0]=0.
        if include_order:
            moments=mat@moments
            moments[:,:,2]+=2*delta*moments[:,:,1]+moments[:,:,0]
            moments[:,:,1]+=delta*moments[:,:,0]
    ret=hist.sum((1,2))
    assert np.all((ret>=0)&(ret<1+1.e-10))
    if include_order:
        p,m1,m2=moments.sum(axis=1).T
        np.testing.assert_allclose(p,1.,rtol=1.e-12)
        np.testing.assert_allclose(m1,t-4*(a*b).sum(1)/(n*(n-1)),rtol=1.e-11,atol=1.e-11)
        assert np.all((m2>=0)&(m2<=t*t+1.e-7))
        return ret,m2/t**2
    return ret

def toy():
    # Independent enumeration of all binary histories with the fixed first wave
    # and the same observed transitions on a four-country, four-wave toy example.
    x=np.array([[1,1,0,0],[0,1,0,1],[0,1,1,0],[1,1,0,0]],int)
    def tr(x):
        return tuple((int((s>r).sum()),int((s<r).sum())) for r,s in zip(x,x[1:]))
    target=tr(x)
    values=[];orders=[]
    for states in itertools.product([0,1],repeat=12):
        y=np.vstack([x[0],np.reshape(states,(3,4))])
        if tr(y)==target:
            values.append(np.mean(distance(y.astype(np.uint8))==4))
            orders.append(np.mean([(np.mean(y[:,i]==y[:,j])*2-1)**2 for i,j in itertools.combinations(range(4),2)]))
    assert len(values)==64 and np.isclose(np.mean(values),expected(x[None,:,:])[0])
    exact=expected(x[None],True)[1][0]
    assert np.isclose(np.mean(orders),exact)
    log=[dict(test='four_waves',histories=len(values),enumerated=np.mean(values),recursion=expected(x[None])[0],
              enumerated_Q=np.mean(orders),recursion_Q=exact)]
    # Ten waves allow one agreement. Independently enumerate by legal identity assignments.
    for label,y in [('one_agreement',np.array([[0,1,1],[0,1,1],[0,1,0],[0,1,0],[0,1,0],[0,0,1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]])),
                    ('zero_exits',np.array([[1,0,0,0]]*4+[[1,1,0,0]]*5+[[1,1,1,0]])),
                    ('empty_groups',np.array([[0]*3]+[[1]*3]*9))]:
        paths=[[y[0]]]
        for change in tr(y):
            paths=[p+[s] for p in paths for s in map(np.asarray,itertools.product((0,1),repeat=y.shape[1]))
                   if tr([p[-1],s])[0]==change]
        vals=[np.mean([np.sum(z[:,i]!=z[:,j])>=9 for i,j in itertools.combinations(range(y.shape[1]),2)]) for z in map(np.asarray,paths)]
        answer,q=map(lambda z:z[0],expected(y[None],True))
        qs=[np.mean([(np.mean(z[:,i]==z[:,j])*2-1)**2 for i,j in itertools.combinations(range(y.shape[1]),2)]) for z in map(np.asarray,paths)]
        assert abs(answer-np.mean(vals))<1e-13
        assert abs(q-np.mean(qs))<1e-13
        log.append(dict(test=label,histories=len(paths),enumerated=np.mean(vals),recursion=answer,
                   enumerated_Q=np.mean(qs),recursion_Q=q))
    write('benchmark_validation',log)
    print("Toy enumeration verified over",len(values),"assignments.")

def panels():
    pp=defaultdict(lambda:defaultdict(dict))
    for z in table('case_panel'):
        if z['included_complete_cohort']=='1':
            pp[z['policy']][z['country']][int(z['year'])]=int(float(z['state']))
    rows=[]
    for name,p in sorted(pp.items()):
        x=np.array([[states[t] for t in sorted(states)] for states in p.values()],dtype=np.uint8).T
        r=next(z for z in table('case_summary') if z['policy']==name and z['model']=='prior_state_transition_counts')
        ev,q=map(lambda z:z[0],expected(x[None],True))
        qrow=next(z for z in table('case_order') if z['policy']==name and z['model']=='prior_state_transition_counts')
        assert abs(ev-float(r['mean']))<0.00025
        rows.append(dict(policy=name,countries=x.shape[1],waves=len(x),observed=float(r['observed']),
            mean_4999=float(r['mean']),exact_conditional_mean=ev,observed_minus_exact=float(r['observed'])-ev,
            Q=float(qrow['Q']),Q_mean_4999=float(qrow['mean']),expected_Q=q,Q_gap=float(qrow['Q'])-q))
    write('benchmark_panels',rows)
    print(rows,flush=True)


def integer_enumeration(x,order=False):
    """Independent count of labelled allocations under the fixed transition totals.

    Here a specific pair is followed and choices OUTSIDE that pair are counted
    with integer binomial coefficients. Probability division occurs only once.
    The resulting counts include a uniform draw of the initial unordered pair.
    """
    import math
    t,n=x.shape
    def choose(n,r):
        return math.comb(n,r) if 0<=r<=n else 0
    pos=int(x[0].sum())
    hist={(j,int(j!=1)):choose(pos,j)*choose(n-pos,2-j) for j in range(3)}
    total=choose(n,2)
    limit=t if order else t//10
    for s,d in zip(x,x[1:]):
        g1=int(sum(int(v) for v in s))
        g0=n-g1
        enters=int((d>s).sum())
        exits=int((d<s).sum())
        paths=choose(g0,enters)*choose(g1,exits)
        assert paths>0
        total*=paths
        new=defaultdict(int)
        for old in range(3):
            if old>g1 or 2-old>g0:continue
            mult=[0,0,0]
            for i in range(3-old):
                for j in range(old+1):
                    z=choose(2-old,i)*choose(g0-2+old,enters-i)*choose(old,j)*choose(g1-old,exits-j)
                    mult[old+i-j]+=z
            assert sum(mult)==paths
            for (state,a),weight in hist.items():
                if state!=old or not weight:continue
                for j,ways in enumerate(mult):
                    if ways and a+(j!=1)<=limit:
                        new[j,a+(j!=1)]+=ways*weight
        hist=new
    count=sum(hist.values())
    if order:
        assert count==total
        return sum(v*(2*l-t)**2 for (j,l),v in hist.items()),total*t*t
    assert 0<=count<=total
    return count,total

def independently_check(tracks):
    # Include the largest conditional probability at every size and sign fraction,
    # including the three positive controls, plus every complete policy panel.
    test=[]
    def compare(label,x,recorded,q):
        count,total=integer_enumeration(x)
        check=count/total
        if count==0:assert recorded==0
        else:assert abs(recorded/check-1)<5e-12
        qa,qb=integer_enumeration(x,order=True)
        assert abs(q-qa/qb)<1.e-12
        test.append(dict(history=label,N=x.shape[1],T=len(x),float_recursion=recorded,
                 integer_path_ratio=check,ratio_error=abs(recorded/check-1) if count else 0,
                 numerator_bits=count.bit_length(),denominator_bits=total.bit_length(),
                 exact_zero=int(count==0),recursion_Q=q,integer_Q=qa/qb,passed=1))
    cases=defaultdict(lambda:defaultdict(dict))
    for row in table('case_panel'):
        if row['included_complete_cohort']=='1':
            cases[row['policy']][int(row['year'])][row['country']]=int(float(row['state']))
    for z in table('benchmark_panels'):
        label=z['policy']
        d=cases[label]
        x=np.array([[d[t][c] for c in sorted(d[t])] for t in sorted(d)])
        compare(label,x,float(z['exact_conditional_mean']),float(z['expected_Q']))
    cells=defaultdict(list)
    for r in tracks:cells[int(r['n']),int(r['config'].split('_')[0])].append(r)
    for (n,p),a in sorted(cells.items()):
        r=max(a,key=lambda z:z['conditional_mean'])
        net=int(r['network']);k=int(r['replicate'])
        part='full' if net>=10 else ('first' if k<5 else 'extra')
        file=OUT/'main'/f'n{n}_r{net:02d}_{part}_states_v2.csv'
        rec=next(z for z in read(file) if z['config']==r['config'] and z['seed']==r['seed'])
        label=f"n{n}_r{net:02d}_c{r['config']}_k{k}"
        compare(label,unpack(rec)[201:401],float(r['conditional_mean']),float(r['expected_Q']))
    assert len(test)==15
    write('benchmark_integer_checks',test)
    print('Verified 12 simulated paths and all three panels with integer allocation counts.',flush=True)

def simulation():
    totals=defaultdict(list)
    qt=defaultdict(list)
    tracks=[]
    for fp in sorted((OUT/'main').glob('*_states_v2.csv')):
        rows=list(read(fp))
        n=int(rows[0]['n'])
        x=np.stack([unpack(z)[201:401] for z in rows])
        assert x.shape[1]==200
        ev,order=expected(x,True)
        for z,p,q in zip(rows,ev,order,strict=True):
            totals[n,int(z['config'].split('_')[0])].append(p)
            qt[n,int(z['config'].split('_')[0])].append(q)
            tracks.append(dict(n=n,network=fp.name.split('_')[1][1:],config=z['config'],
                replicate=int(z['replicate'])+5*('_extra_' in fp.name),seed=z['seed'],conditional_mean=p,expected_Q=q))
    assert sum(map(len,totals.values()))==46500
    write('benchmark_tracks',tracks)
    independently_check(tracks)
    result=[]
    for (n,p),v in sorted(totals.items()):
        obs=next(float(z['mean']) for z in table('estimates')
                 if z['phase']=='main' and int(z['n'])==n and int(z['pct'])==p and z['metric']=='opposite')
        qobs=next(float(z['mean']) for z in table('pair_levels') if int(z['n'])==n and int(z['pct'])==p and z['metric']=='Q200')
        qmean=np.mean(qt[n,p])
        result.append(dict(n=n,negative_pct=p,trajectories=len(v),sweeps=200,
            observed_mean=obs,exact_conditional_mean=np.mean(v),mean_difference=obs-np.mean(v),
            Q=qobs,expected_Q=qmean,Q_gap=qobs-qmean))
    write('benchmark_simulation',result)
    print('Compared expected conditional fraction with all 46,500 archived main histories.',flush=True)
def benchmarks():
    toy()
    panels()
    simulation()

if __name__=='__main__':benchmarks()

