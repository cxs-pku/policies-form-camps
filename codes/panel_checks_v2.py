"""Exploratory checks on observed policy histories with no fitted edge signs."""
from collections import defaultdict, Counter
from itertools import product
from math import comb,ceil,tanh,atanh,sqrt,exp
import numpy as np
from simulation_v2 import ROOT,OUT,read,write,out

def regions():
    """Use WHO geographic codes, carried as a dated, compact extract on replay."""
    folder=ROOT/'data'
    file=folder/'coded_regions_v2.csv'
    sources=[('smoke',folder/'WHO_MPOWER_P_source_v2.csv'),('tax',folder/'WHO_SSB_CCS_source_v2.csv')]
    if all(f.exists() for name,f in sources):
        groups=defaultdict(set)
        for name,f in sources:
            for v in read(f):
                if v['SpatialDimType']=='COUNTRY':
                    groups[name,v['SpatialDim']].add(v['ParentLocationCode'])
        assert all(len(codes)==1 for codes in groups.values())
        recs=[dict(policy=name,country=iso,region=next(iter(codes))) for (name,iso),codes in sorted(groups.items())]
        if file.exists():assert read(file)==recs
        else:write(file,recs)
    return {(r['policy'],r['country']):r['region'] for r in read(file)}

def fit(X,y):
    b=np.zeros(X.shape[-1])
    for step in range(60):
        fitted=1/(1+np.exp(-(X@b)))
        H=X.T@(X*(fitted*(1-fitted))[:,None])
        delta=np.linalg.solve(H,X.T@(y-fitted))
        b+=delta
        if np.linalg.norm(delta)<1.e-11:break
    assert np.max(np.abs(X.T@(y-1/(1+np.exp(-(X@b))))))<1.e-7
    return b

def predict(name,X,iso,dates,codes):
    # Use only two-year steps. The smoke-free 2007 to 2008 interval is one year.
    train,test=([1,2,3,4,5],[6,7,8]) if name=='smoke' else ([0],[1])
    assert max(train)<min(test) and all(dates[t+1]-dates[t]==2 for t in train+test)
    groups=np.array([codes[name,i] for i in iso])
    W=(groups[:,None]==groups[None,:]).astype(float)
    np.fill_diagonal(W,0.)
    assert W.sum(axis=1).min()>0
    W/=W.sum(1,keepdims=True)
    exposure=X@W.T
    for j,g in enumerate(groups):
        assert np.allclose(exposure[:,j],X[:,(groups==g)&(np.arange(len(iso))!=j)].mean(1))
    Z=np.stack([np.ones_like(X),X,exposure],axis=-1)
    target=X[1:];prob=[];coef=[]
    for k in (2,3):
        a=fit(Z[train,:,:k].reshape(-1,k),target[train].reshape(-1))
        prob.append(1/(1+np.exp(-(Z[test,:,:k]@a))))
        coef.append(a)
    rows=[]
    for t,h in enumerate(test):
        for j,k in enumerate(iso):
            rows.append(dict(policy=name,country=k,region=groups[j],from_year=dates[h],to_year=dates[h+1],
                  lag=X[h,j],exposure=exposure[h,j],observed=target[h,j],own=prob[0][t,j],regional=prob[1][t,j]))
    y=target[test]
    boot=np.random.default_rng(981).integers(len(iso),size=(4999,len(iso)))
    common=dict(policy=name,training=' '.join(str(dates[h+1]) for h in train),
                testing=' '.join(str(dates[h+1]) for h in test),n=len(iso),
                train_size=target[train].size,test_size=y.size,changes=int((X[test]!=y).sum()),
                baseline_coef=' '.join(f'{x:.12g}' for x in coef[0]),region_coef=' '.join(f'{x:.12g}' for x in coef[1]))
    scores=[]
    for score,loss in [('Brier',lambda p:(y-p)**2),('log',lambda p:-y*np.log(p)-(1-y)*np.log1p(-p))]:
        a,b=map(loss,prob)
        # Paired test losses for fixed fitted models. Country clusters only.
        d=(b-a).mean(0);lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
        scores.append(dict(**common,score=score,own=a.mean(),with_region=b.mean(),difference=d.mean(),lower=lo,upper=hi))
    return rows,scores

def evaluate():
    raw=defaultdict(lambda:defaultdict(dict))
    for z in read(out('case_panel')):
        if z['included_complete_cohort']=='1':raw[z['policy']][z['country']][int(z['year'])]=int(z['state'])
    reg=regions()
    hist=[];frequency=[];summary=[];risk=[];pred=[];scores=[]
    for name,group in raw.items():
        iso=sorted(group);dates=sorted(group[iso[0]])
        x=np.array([[group[ID][t] for ID in iso] for t in dates],int)
        T,n=x.shape
        entered=np.diff(x,axis=0)==1
        exits=np.diff(x,axis=0)==-1
        mono=~exits.any(0); n0=int(mono.sum())
        k=(9*T+9)//10
        i,j=np.triu_indices(n,1)
        qualify=(x[:,i]!=x[:,j]).sum(0)>=k
        included=mono[i]&mono[j]
        counts=np.r_[x[0,mono].sum(),np.diff(x[:,mono].sum(1)),n0-x[-1,mono].sum()]
        assert counts.sum()==n0 and counts.min()>=0
        exact=np.triu(np.outer(counts,counts),k=k).sum()
        assert exact==(included&qualify).sum()
        adoption=T-x[:,mono].sum(0)+1
        s,t=np.triu_indices(n0,1)
        # Check every distance in the monotone subset, including never adopters.
        assert np.array_equal(np.abs(adoption[s]-adoption[t]),np.count_nonzero(x[:,mono][:,s]!=x[:,mono][:,t],axis=0))
        for a,fr in enumerate(counts,1):
            frequency.append(dict(policy=name,wave=a,year=dates[a-1] if a<=T else 'never',first=fr))
        for j0,country in enumerate(iso):
            hist.append(dict(policy=name,country=country,entries=entered[:,j0].sum(),exits=exits[:,j0].sum(),
                       nondecreasing=int(mono[j0]),qualifying_pairs=np.sum(qualify&((i==j0)|(j==j0)))))
        summary.append(dict(policy=name,n=n,T=T,threshold=k,no_exit=n0,no_exit_pairs=comb(n0,2),
                         qualifying=qualify.sum(),no_exit_qualifying=exact,share_of_qualifying=exact/qualify.sum(),
                         no_exit_pair_rate=exact/comb(n0,2),involving_exit=int(qualify.sum()-exact)))
        initial=int(x[0].sum());stable=int(np.all(x==1,axis=0).sum())
        for beta in (.25,.5,1.):
            eps=1/(1+exp(12*beta))
            survival=(1-eps)**(T-1)
            tail=sum(comb(initial,k0)*survival**k0*(1-survival)**(initial-k0) for k0 in range(stable,initial+1))
            risk.append(dict(policy=name,beta=beta,prior_positive=x[:-1].sum(),exits=exits.sum(),
                   exit_rate=exits.sum()/x[:-1].sum(),minimum_conditional_exit=eps,
                   initial=initial,always_positive=stable,intervals=T-1,
                   maximum_survival=survival,upper_tail_bound=tail))
        if name!='parenthood':
            r,b=predict(name,x,iso,dates,reg);pred+=r;scores+=b
    for tag,rows in [('monotone',summary),('monotone_cohorts',frequency),('monotone_membership',hist),
                     ('retention_bound',risk),('holdout_predictions',pred),('holdout_scores',scores)]:
        write(out(tag),rows)
    print('Panel monotonicity, retention limits and paired predictive scores checked.')
    theory()

def theory():
    rows=[]
    for b in (.25,.45,.48,.5,.55,1.):
        for p in (0,.15,.3,.45):
            rows.append(dict(degree=6,beta=b,negative_fraction=p,uniform=5*(1-2*p)*tanh(b),
                   variance=5*tanh(b)**2,beta_variance=atanh(1/sqrt(5)),
                   negative_uniform=(1-1/(5*tanh(b)))/2))
    write(out('tree_reference'),rows)
    E=[(0,1),(1,2),(2,3),(3,0),(0,2)]
    rows=[]
    for kind,r in enumerate([(-1,1,1,1),(-1,-1,1,1)],1):
        signs=[r[i]*r[j] for i,j in E]
        assert signs.count(-1)==3
        for state in product((-1,1),repeat=4):
            u=sum(s*state[i]*state[j]<0 for s,(i,j) in zip(signs,E))
            opposed=state.count(1)*state.count(-1)
            if not u:assert opposed==kind+2
            rows.append(dict(example=kind,edge_order='AB BC CD DA AC',signs=' '.join(map(str,signs)),
                         state=' '.join(map(str,state)),U=u,H=2*u-5,opposite=opposed,pairs=6,ground=int(u==0)))
    assert Counter(z['opposite'] for z in rows if z['ground'])=={3:2,4:2}
    write(out('fixed_count_gauge'),rows)
    # Complete small even-degree graphs test the cut parity identity.
    from itertools import combinations
    checks=[]
    for n,edges in [(3,list(combinations(range(3),2))),(4,[(0,1),(1,2),(2,3),(3,0)]),
                    (5,list(combinations(range(5),2)))]:
        s=np.array(list(product((-1,1),repeat=n)))
        a,b=np.array(edges).T
        t=s[:,a]*s[:,b]
        signs=np.array(list(product((-1,1),repeat=len(a))))
        costs=(len(edges)-signs@t.T)//2
        assert (costs%2==((signs<0).sum(1)%2)[:,None]).all()
        checks.append(dict(n=n,edges=len(a),signs=len(signs),states=len(s),cases=costs.size,valid=1))
    write(out('parity_enumeration'),checks)

if __name__=='__main__':evaluate()
