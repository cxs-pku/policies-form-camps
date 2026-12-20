"""Prepare one self-contained CSV per figure. Evolution produces Figs 5, 6, A2 and A3."""
from figure_style_v2 import *
from collections import defaultdict

def save_data(number,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    write(dataset(number),[{k:r.get(k,"") for k in keys} for r in rows])

def prepare():
    rows=get(read(out('example_enumeration')),shown=1)
    assert [r['minimum'] for r in rows]==['0','1','0','1']
    save_data('01',rows)
    signs=[1,1,-1,-1]; peers=[1,1,-1,1]
    assert sum(np.multiply(signs,peers))==2
    rows=[dict(panel='A',spins='1 '+' '.join(map(str,peers)),signs=' '.join(map(str,signs)),field=2)]
    for _,b,_,_,_ in BETA:
        for h in np.linspace(-6,6,241):
            rows.append(dict(panel='B',beta=b,field=h,probability=1/(1+np.exp(-2*float(b)*h))))
    save_data('02',rows)
    main=read(out('main_configurations'))
    scan=read(out('scan_configurations'))
    save_data('03',[{k:z[k] for k in 'phase n pct network config f_low f_mid f_high exact'.split()} for z in main+scan])
    slopes=get(read(out('slopes')),outcome='opposite')
    joint=read(out('bounds_joint'))
    detail={(r['n'],r['pct']):r for r in get(joint,method='intersection') if r['phase'] in ('scan','main')}
    save_data('04',[dict(**z,dual_midpoint=detail[z['n'],z['pct']]['slope']) for z in slopes if z['phase'] in ['main','scan']])
    levels=[r for r in read(out('pair_levels')) if r['metric'] in ('opposite','same','unsatisfied')]
    levels.extend(dict(n=r['n'],pct=r['pct'],metric=r['metric'],mean=r['mean'],lo=r['level_lo'],hi=r['level_hi']) for r in read(out('replica_levels')))
    save_data('07',levels)
    estimates=read(out('estimates'))
    temperatures=[r[0] for r in BETA]
    save_data('08',[dict(kind='level',**r) for r in get(estimates,metric='opposite') if r['phase'] in temperatures]+
                [dict(kind='slope',**r) for r in slopes if r['phase'] in temperatures]+
                [dict(kind='matched',**r) for r in read(out('temperature_matched')) if r['pct']=='45' and .45<=float(r['beta'])<=.55])
    rows=[]
    for (a,b,c),case in zip(('ABC','DEF','GHI'),('smoke','tax','parenthood'),strict=True):
        for panel,tag in [(a,'uptake'),(b,'distances'),(c,'summary'),(c,'sensitivity_summary')]:
            rows.extend(dict(panel=panel,source=tag,**r) for r in get(read(out('case_'+tag)),policy=case))
        rows.extend(dict(panel=b,source='composition',**r) for r in get(read(out('policy_pairs')),policy=case))
    save_data('09',rows)
    save_data('10',read(out('ai_policy_events')))
    rows=[]
    bins=get(read(out('centered_bins')),phase='main',outcome='opposite')
    for n in SIZES:
        for p in PROPORTIONS[1:]:
            block=get(main,n=n,pct=p)
            xx=vals(block,'f_mid').reshape(50,10)
            yy=vals(block,'opposite').reshape(50,10)
            x=(xx-xx.mean(1,keepdims=True)).reshape(-1)
            y=(yy-yy.mean(1,keepdims=True)).reshape(-1)
            b=float(get(slopes,n=n,pct=p,phase='main')[0]['midpoint_slope'])
            assert abs(x@y/(x@x)-b)<1e-12
            rows.extend(dict(n=n,pct=p,kind='configuration',network=z['network'],config=z['config'],
                          x=u,y=v,slope=b,configs=1,exact=z['exact']) for z,u,v in zip(block,x,y))
            groups=get(bins,n=n,pct=p)
            assert sum(int(r['configs']) for r in groups)==500
            rows.extend(dict(n=n,pct=p,kind='bin',x=r['x'],y=r['y'],slope=b,configs=r['configs']) for r in groups)
    save_data('A1',rows)
    rows=[dict(panel='AB',**z) for z in read(out('window_membership'))]
    rows.extend(dict(panel='C',**z) for z in get(read(out('bound_coverage')),phase='main'))
    rows.extend(dict(panel='C2',**z) for z in get(joint,phase='main',method='intersection'))
    rows.extend(dict(panel='D',**z) for z in get(estimates,phase='main') if z['metric'] in ['excess_low','excess_high'])
    rows.extend(dict(panel='EF',**z) for z in slopes if z['phase'] in ['sensitivity','random_graph'])
    save_data('A4',rows)
    for number in FILES:
        assert dataset(number).exists()
if __name__=='__main__':prepare()

