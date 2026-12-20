"""Check both the original and expanded Fig. 4 designs with two dynamics implementations.
Native stage requires Windows .NET Framework. Archive verification is portable.
"""
import csv
import os
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import subprocess
import numpy as np
from simulation_v2 import OUT,ROOT,WORK,SIZES,WORKERS,CREATE_FLAGS,PROPORTIONS,DENSITY_PROPORTIONS,engine,network,seed,read,write,out,unpack

def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def other(f,key):
    return f.with_name(f.name.replace('_states_',f'_{key}_'))

def sources(phases):
    return sorted(f for phase in phases for f in (OUT/phase).glob('*_states_v2.csv'))

def replay_file(fn, tmpdir, programs):
    phase=fn.parent.name
    n,g=[int(z[1:]) for z in fn.name.split('_')[:2]]
    rep_start=5 if '_extra_' in fn.name else 0
    count=2 if phase=='density' else 10 if '_full_' in fn.name else 5
    seeds=[seed(2,n,g,3,i) for i in range(rep_start,rep_start+count)]
    graph_seed=seed(2,n,g,1)
    E=network(n,np.random.default_rng(graph_seed))
    m=len(E)
    assert m==3*n and (np.bincount(E.ravel())==6).all()
    lines=[f'{n} {m} 400 120000 400 0.5',*[' '.join(map(str,c)) for c in E.T],
           ' '.join(['0']*n),' '.join(map(str,seeds))]
    b={v['config']:v for v in read(other(fn,'bounds'))}
    met={(v['pct']+'_'+v['config'],int(v['seed'])):v for v in read(other(fn,'metrics'))}
    signs={}
    for v in read(other(fn,'network')):
        tag=v['config'];p,c=map(int,tag.split('_'))
        assert int(v['graph_seed'])==graph_seed
        assert v['edges']==' '.join(f'{l}-{r}' for l,r in E)
        assert set(map(float,v['field'].split()))=={0.}
        sign_seed=seed(2,n,g,2,p,c)
        neg=np.zeros(m,bool)
        neg[np.random.default_rng(sign_seed).choice(m,m*p//100,replace=False)]=True
        assert sign_seed==int(v['sign_seed']) and int(neg.sum())*100==m*p
        assert np.array_equal(np.flatnonzero(neg),list(map(int,v['negative_indices'].split())))
        signs[tag]=neg
        lines.append(' '.join([tag,str(sign_seed),''.join(np.where(neg,'-','+')),
                               b[tag]['lower'],b[tag]['upper'],b[tag]['witness']]))
    expected=[f'{p}_{c}' for p in (DENSITY_PROPORTIONS if phase in ('density','scan') else PROPORTIONS)
              for c in range((2 if phase=='density' else 10) if p else 1)]
    assert sorted(expected)==sorted(signs)
    base=tmpdir/(phase+'_'+fn.stem)
    input_file=base.with_suffix('.in')
    input_file.write_text('\n'.join(lines)+'\n')
    def run(args,destination):
        subprocess.run(args,check=True,creationflags=CREATE_FLAGS)
        return {(v['config'],int(v['seed'])):v['states'] for v in read(destination)}
    replay=base.with_suffix('.a'); alt=base.with_suffix('.b')
    one=run([programs[0],input_file,replay,base.with_suffix('.bounds')],replay)
    two=run([programs[1],input_file,alt],alt)
    data=read(fn)
    assert len(data)==len(met)==len(one)==len(two)==count*len(signs)
    i,j=np.triu_indices(n,1)
    # Alternative measurement uses exact integer dot products via single
    # precision BLAS (absolute sums <= 200), not packed Hamming distances.
    errors=np.zeros(4);slots=0
    for v in data:
        key=v['config'],int(v['seed'])
        assert int(v['seed'])==seeds[int(v['replicate'])]
        if one[key]!=v['states'] or two[key]!=v['states']:
            raise ValueError(f'Path mismatch in {fn.name} at {key}')
        X=unpack(v)
        assert X.shape==(401,n)
        Y=X[201:401].astype('f')*2-1
        gram=Y.T@Y
        z=gram[i,j]
        ud=(200-gram[E[:,0],E[:,1]]*np.where(signs[key[0]],-1,1))/400
        stat=np.array([np.mean(z<=-160),np.mean(z>=160),X[201:].mean(),ud.mean()])
        vals=np.array([float(met[key][k]) for k in ('opposite','same','adoption','unsatisfied')])
        errors=np.maximum(errors,np.abs(vals-stat))
        slots+=X.size
    assert max(errors)<1.e-12
    return dict(phase=phase,n=n,graph=g,batch=fn.name,paths=len(data),recorded_spin_states=slots,
                regenerated_graph=1,regenerated_assignments=len(signs),engine_exact=len(data),
                independent_exact=len(data),max_abs_opp=errors[0],max_abs_align=errors[1],
                max_abs_adoption=errors[2],max_abs_conflict=errors[3],sha256=digest(fn),
                network_sha256=digest(other(fn,'network')),metrics_sha256=digest(other(fn,'metrics')),
                original_program=digest(programs[2]),independent_program=digest(programs[3]))

def rerun(scan_only=False):
    original=engine()
    src=ROOT/'codes'/'ReplayAudit_v2.cs'
    with tempfile.TemporaryDirectory(dir=WORK,prefix='independent_') as tmp:
        tmp=Path(tmp); alternate=tmp/'check.exe'
        compiler=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
        subprocess.run([compiler,'/nologo','/optimize+','/out:'+str(alternate),src],check=True,creationflags=CREATE_FLAGS)
        programs=(original,alternate,src.with_name('Engine_v2.cs'),src)
        files=sources(['scan']) if scan_only else sources(['main','density','scan'])
        with ThreadPoolExecutor(WORKERS) as pool:
            rows=[]
            for i,z in enumerate(pool.map(lambda path:replay_file(path,tmp,programs),files),1):
                rows.append(z)
                if i%30==0:print('Fig. 4 replay',i,'of',len(files),flush=True)
        if scan_only:
            rows=[z for z in read(out('fig04_resimulation')) if z['phase']!='scan']+rows
        assert sum(int(z['paths']) for z in rows)==140100
        write(out('fig04_resimulation'),rows)
    audit()

def audit():
    rows=read(out('fig04_resimulation'))
    assert len(rows)==480
    for z,fn in zip(rows,sources(['main','density','scan']),strict=True):
        assert z['batch']==fn.name and z['phase']==fn.parent.name and z['sha256']==digest(fn)
        for key in ('network','metrics'):assert z[key+'_sha256']==digest(other(fn,key))
        for key in ('max_abs_opp','max_abs_align','max_abs_adoption','max_abs_conflict'):assert float(z[key])<1e-12
        assert z['paths']==z['independent_exact']==z['engine_exact'] and int(z['regenerated_graph'])==1
        assert z['original_program']==digest(ROOT/'codes'/'Engine_v2.cs')
        assert z['independent_program']==digest(ROOT/'codes'/'ReplayAudit_v2.cs')
    for tag,expected in [('main',46500),('density',3600),('scan',90000)]:
        assert sum(int(z['paths']) for z in rows if z['phase']==tag)==expected
    full=[z for z in rows if z['phase']!='density']
    assert sum(int(z['paths']) for z in full)==136500
    print("Both implementations reproduce 136,500 main and scan paths including the nested 3,600.")
    print("Spin records in the nonduplicated design",sum(int(z['recorded_spin_states']) for z in full))

if __name__=='__main__':rerun()
