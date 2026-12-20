"""Independent graph and seed replication of the complete Figure 4 grid.

This diagnostic never replaces the primary or scan archives. New draws use
an independent namespace and a deterministic branch node budget. Both heat
bath implementations must match before per-path opposition counts are kept.
The distributed sufficient statistics can be reaggregated without C#.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import base64,hashlib,math,os,subprocess,tempfile
import numpy as np
from simulation_v2 import ROOT,WORK,WORKERS,SIZES,seed,read,write,out,network,unpack,measure,engine,CREATE_FLAGS
from comparison_v2 import slope_stats

FRACS=tuple(range(5,46,5))
STREAM=70983
NODE_LIMIT=120000
def inputs(n,g):
    source=seed(STREAM,n,g,1)
    E=network(n,np.random.default_rng(source))
    assert len(E)==3*n and (np.bincount(E.ravel())==6).all()
    draws=[seed(STREAM,n,g,3,k) for k in range(10)]
    assert len(set(draws))==10
    assignments={}
    for p in FRACS:
        for k in range(10):
            v=seed(STREAM,n,g,2,p,k)
            neg=np.random.default_rng(v).choice(3*n,3*n*p//100,replace=False)
            signs=np.ones(3*n,dtype=int)
            signs[neg]=-1
            assert 100*len(neg)==3*n*p
            assignments[f'{p}_{k}']=(v,signs)
    return E,source,draws,assignments

def run_batch(task):
    root,programs,n,g=task
    E,source,draws,assignments=inputs(n,g)
    folder=root/f'n{n}_g{g:02d}'
    folder.mkdir()
    command=folder/'spec'
    spec=[f'{n} {3*n} 400 {NODE_LIMIT} 3600000 0.5',*[' '.join(map(str,z)) for z in E.T],
          ' '.join(['0']*n),' '.join(map(str,draws))]
    for key,(v,signs) in assignments.items():
        spec.append(f'{key} {v} '+''.join(np.where(signs<0,'-','+')))
    command.write_text('\n'.join(spec)+'\n',encoding='utf8')
    states,other,certs=[folder/k for k in ['first','second','bounds']]
    subprocess.run([programs[0],command,states,certs],creationflags=CREATE_FLAGS,check=True)
    subprocess.run([programs[1],command,other],creationflags=CREATE_FLAGS,check=True)
    lower={z['config']:z for z in read(certs)}
    assert len(lower)==90
    obs=[]
    for u,v in zip(read(states),read(other),strict=True):
        assert all(u[k]==v[k] for k in ('config','seed','states'))
        x=unpack(u)
        assert x.shape==(401,n)
        config=u['config']
        a,c=map(int,config.split('_'))
        k=int(u['replicate'])
        assert int(u['seed'])==draws[k]
        s=x[201:].astype('f')*2-1
        count=int(np.count_nonzero(np.triu((s.T@s)<=-160,1)))
        # A second calculation uses explicitly packed pair mismatches on run 0.
        if k==0:
            alt=measure(x[201:],E,assignments[config][1])
            assert count==round(alt['opposite']*math.comb(n,2))
        obs.append(dict(n=n,graph=g,pct=a,placement=c,repeat=k,seed=draws[k],qualifying=count,
              sha256=hashlib.sha256(base64.b64decode(u['states'],validate=True)).hexdigest(),matched=1))
    assert len(obs)==900
    net=dict(n=n,graph=g,graph_seed=source,edges=' '.join(f'{i}-{j}' for i,j in E))
    cfg=[]
    for key,(v,s) in assignments.items():
        p,c=map(int,key.split('_'))
        r=lower[key]
        assert float(r['solver_s'])<3600 and int(r['solver_seed'])==v
        cfg.append(dict(n=n,graph=g,pct=p,placement=c,seed=v,negative_indices=' '.join(map(str,np.where(s<0)[0])),
             lower=r['lower'],upper=r['upper'],witness=r['witness'],nodes=r['nodes']))
    for item in (command,states,other,certs):
        assert item.resolve().parent==folder.resolve() and folder.resolve().parent==root.resolve()
        item.unlink()
    folder.rmdir()
    return net,cfg,obs

def simulate():
    first=engine()
    with tempfile.TemporaryDirectory(dir=WORK,prefix='independent_grid_') as d:
        root=Path(d)
        compiler=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        alt=root/'audit.exe'
        subprocess.run([compiler,'/nologo','/optimize+','/out:'+str(alt),ROOT/'codes'/'ReplayAudit_v2.cs'],
                       check=True,creationflags=CREATE_FLAGS)
        jobs=[(root,(first,alt),n,g) for g in range(50) for n in SIZES]
        networks=[];assignments=[];obs=[]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for k,(a,b,c) in enumerate(pool.map(run_batch,jobs),1):
                networks.append(a);assignments.extend(b);obs.extend(c)
                if k%15==0:print('Fresh graph check',k,'of',len(jobs),flush=True)
    write(out('replication_graphs'),networks)
    write(out('replication_bounds'),assignments)
    write(out('replication_paths'),obs)

def summarize():
    configs=defaultdict(dict);obs=defaultdict(dict)
    for z in read(out('replication_bounds')):
        n,g,p,c=(int(z[k]) for k in ('n','graph','pct','placement'))
        assert (p,c) not in configs[n,g]
        configs[n,g][p,c]=z
    for z in read(out('replication_paths')):
        n,g,p,c,r=(int(z[k]) for k in ('n','graph','pct','placement','repeat'))
        assert r not in obs[n,g,p,c]
        assert len(z['sha256'])==64 and len(bytes.fromhex(z['sha256']))==32 and z['matched']=='1'
        assert 0<=int(z['qualifying'])<=math.comb(n,2)
        obs[n,g,p,c][r]=(int(z['seed']),int(z['qualifying']))
    assert len(configs)==150 and len(obs)==13500 and sum(map(len,configs.values()))==13500
    records=[];rep=defaultdict(list)
    graphs=read(out('replication_graphs'))
    assert sorted((int(x['n']),int(x['graph'])) for x in graphs)==[(n,g) for n in SIZES for g in range(50)]
    main={int(z['graph_seed']) for n in SIZES for g in range(50)
         for z in [read(ROOT/'outputs'/'main'/('n%d_r%02d_%s_network_v2.csv'%(n,g,'first' if g<10 else 'full')))[0]]}
    assert len(main)==150 and len({z['graph_seed'] for z in graphs})==150
    assert not main.intersection(int(z['graph_seed']) for z in graphs)
    fresh_draws=set()
    main_draws={seed(2,n,g,3,r) for n in SIZES for g in range(50) for r in range(10)}
    for a in graphs:
        n,g=int(a['n']),int(a['graph'])
        E,graph_id,draws,placements=inputs(n,g)
        assert not fresh_draws.intersection(draws) and not main_draws.intersection(draws)
        fresh_draws.update(draws)
        assert int(a['graph_seed'])==graph_id and a['edges']==' '.join(f'{i}-{j}' for i,j in E)
        for key,(v,s) in placements.items():
            p,c=map(int,key.split('_'))
            z=configs[n,g][p,c]
            b=obs[n,g,p,c]
            assert int(z['seed'])==v and z['negative_indices']==' '.join(map(str,np.where(s<0)[0]))
            assert set(z['witness'])<={'0','1'}
            w=np.array([1 if k=='1' else -1 for k in z['witness']])
            cost=int((s*w[E[:,0]]*w[E[:,1]]<0).sum())
            lo=int(z['lower']);hi=int(z['upper'])
            assert len(w)==n and 0<=lo<=hi==cost and int(z['nodes'])<=NODE_LIMIT
            m=3*n
            assert (hi-m*p//100)%2==0
            lo+=(hi-lo)%2
            assert len(b)==10 and draws==[b[j][0] for j in range(10)]
            tot=sum(k for seed_,k in b.values())
            assert 0<=tot<=10*math.comb(n,2)
            rep[n,p].append((lo,hi,tot/(10*math.comb(n,2))))
    primary={(int(r['n']),int(r['pct'])):r for r in read(out('slopes')) if r['phase'] in ('main','scan') and r['outcome']=='opposite'}
    for (n,p),x in sorted(rep.items()):
        assert len(x)==500
        l,h,y=np.array(x).reshape(50,10,3).transpose(2,0,1)
        idx=np.random.default_rng(381017+n).integers(50,size=(2000,50))
        alt=slope_stats(l,h,3*n,y,idx)
        # Within each graph the sum over pairwise contrasts is ten times the
        # centered cross-product. Check the estimator by this separate route.
        i,j=np.triu_indices(10,1)
        dx=(l+h)[:,i]-(l+h)[:,j]
        dy=y[:,i]-y[:,j]
        assert np.count_nonzero(np.any(dx,axis=1))==alt['informative']
        if np.any(dx):
            assert math.isclose(6*n*(dx*dy).sum()/(dx*dx).sum(),alt['slope'],abs_tol=1e-12)
        else:
            assert math.isnan(alt['slope'])
        assert (alt['informative']>1)==math.isfinite(alt['lo'])==math.isfinite(alt['hi'])
        row=primary[n,p]
        records.append(dict(n=n,pct=p,main_or_scan=row['phase'],graphs=50,placements=500,paths=5000,
            archived_slope=row['midpoint_slope'],archived_support=row['informative'],archived_sign=row['sign'],**alt))
    assert len(records)==27
    write(out('replication_slopes'),records)
    print('Fresh networks. 135,000 matching paths across two implementations. Estimable slopes',
          sum(np.isfinite(r['slope']) for r in records),'negative slopes',sum(r['slope']<0 for r in records),flush=True)

if __name__=='__main__':
    simulate()
    summarize()

