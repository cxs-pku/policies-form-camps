"""Numerical acceptance checks for both raw-source and coded-input runs."""
from collections import Counter
from pathlib import Path
import math,re,itertools
import numpy as np
from simulation_v2 import ROOT,OUT,FIG,SIZES,PROPORTIONS,read,out,write

from tables_v2 import rows, one
from figure_style_v2 import FILES,stem,dataset

def validate():
    log=[]
    def check(name,actual,expected):
        if isinstance(expected,float):
            ok=math.isclose(actual,expected,rel_tol=1e-9,abs_tol=1e-13)
        else:ok=(actual==expected)
        if not ok: raise AssertionError(f"{name} returned {actual!r}, expected {expected!r}")
        log.append(dict(test=name,observed=str(actual),expected=str(expected),passed=1))
    for key,n in [('main',46500),('density',3600),('scan',90000),('sensitivity',450),
                  *[('matched'+z,4650) for z in ('025','045','048','055','100')],('beta025',4650),
                  ('beta100',4650),('random_graph',4650)]:
        v=rows(key+'_configurations')
        check(key+' archive replay',int(one('archive_coverage',phase=key)['checked_paths']),n)
        check(key+' paths',sum(int(t['trajectories']) for t in v),n)
        if key=='main':
            check('assignments',len(v),4650)
            check('graphs',len(set((z['n'],z['network']) for z in v)),150)
            check('repeats',set(int(z['trajectories']) for z in v),{10})
    check('expanded scan assignments',len(rows('scan_configurations')),9000)
    check('complete sign sampling',len(rows('scan_slopes')),18)
    check('main sign sampling',len(rows('slopes',phase='main',outcome='opposite')),9)
    check('Fig 3 assignment points',len(read(dataset('03'))),13650)
    examples=read(dataset('01'))
    check('Energy gain relative to consensus for Fig 1',
          [2*(z['signs'].split().count('-1')-int(z['minimum'])) for z in examples],[4,0,4,2])
    placements=rows('main_configurations')+rows('scan_configurations')
    check('Consensus bounds every ground-state energy',all(
          0<=int(z['lower'])<=int(z['upper'])<=int(z['pct'])*int(z['edge_count'])//100 and
          abs((int(z['pct'])/100-float(z['f_mid']))*2*int(z['edge_count'])-
              (2*(int(z['pct'])*int(z['edge_count'])//100)-int(z['lower'])-int(z['upper'])))<1.e-10
          for z in placements),True)
    matched=rows('exact_matched')
    check('Graphs with lower, equal and higher persistent opposition at 18 violations',
          tuple(sum(int(np.sign(float(z['drop_pp'])))==s for z in matched) for s in (1,0,-1)),(34,13,0))
    check('Mean opposition at the two exact minima',
          tuple(round(100*np.mean([float(z[k]) for z in matched]),4) for k in ('mean16','mean18')),(.4237,.0007))
    check('Fig 4 plotted conditions',len(read(dataset('04'))),27)
    repeat=rows('replication_slopes')
    designs={(z['n'],z['pct']):z for z in read(dataset('04'))}
    check('Independent graph grid',len(repeat),27)
    diagnostic=rows('fig04_diagnosis')
    check('Figure 4 independent integer cross-products',sum(z['integer_crosscheck']=='pass' for z in diagnostic),27)
    check('No spurious zero for a constant predictor',
        all(bool(z['plotted_slope'])==bool(int(z['plotted_graphs'])) for z in diagnostic),True)
    check('Change in support at 40 countries and ten percent',
        [int(one('fig04_diagnosis',n=40,negative_pct=10)[k+'_graphs']) for k in ('initial','more_runs','plotted','independent')],[1,1,13,18])
    check('Single contributing graph omitted from resamples',
          int(one('fig04_diagnosis',n=40,negative_pct=5)['independent_lost_draws']),720)
    check('Graph replication covers every condition once',
        sorted((z['n'],z['pct']) for z in repeat),sorted(designs))
    check('Independent graph paths',sum(int(z['paths']) for z in repeat),135000)
    check('Distinct networks in replication',len(rows('replication_graphs')),150)
    check('Independent graph sign placements',len(rows('replication_bounds')),13500)
    check('Independent graph slope signs',sum(float(z['slope'])<0 for z in repeat),27)
    check('Independent graph support at five percent',
          [int(z['informative']) for z in repeat if z['pct']=='5'],[1,2,7])
    check('No interval with only one contributing network',
          sum(int(z['informative'])==1 and math.isnan(float(z['lo'])) and math.isnan(float(z['hi'])) for z in repeat),1)
    check('Independent graph intervals clear zero above five percent',
          sum(float(z['hi'])<0 for z in repeat if int(z['pct'])>5),24)
    check('Main replication signs fixed by optimization',
          sum(z['sign']=='-' for z in repeat if z['main_or_scan']=='main'),5)
    check('Reported slopes remain from the original graphs',
          all(z['archived_slope']==designs[z['n'],z['pct']]['midpoint_slope'] and
              z['archived_support']==designs[z['n'],z['pct']]['informative'] and
              z['archived_sign']==designs[z['n'],z['pct']]['sign'] for z in repeat),True)
    check('Negative signs determined before applying cut parity',
          sum(z['sign']=='-' for z in rows('bounds_joint',method='unrounded',phase='main')),4)
    check('Five signs after applying cut parity',
          sum(z['sign']=='-' for z in rows('bounds_joint',method='parity',phase='main')),5)
    check('No contribution of the tied cell to an estimated slope',
          one('scan_slopes',n=40,pct=5)['sign'],'not_estimable')
    check('First two paths and first two assignments recovered',
          sum(int(z['identical']) for z in rows('scan_nesting')),3600)
    check('Both dynamics programs reproduce original design and complete scan',
          sum(int(z['paths']) for z in rows('fig04_resimulation') if z['phase']!='density'
              and z['independent_exact']==z['engine_exact']==z['paths']),136500)
    check('Fig 4 scan matching',rows('scan_slopes'),[{k:z[k] for k in rows('scan_slopes')[0]} for z in read(dataset('04')) if z['phase']=='scan'])
    log[-1].update(observed='all expanded slope cells',expected='all expanded slope cells')
    check('Fig 7 summaries',len(read(dataset('07'))),72)
    check('Fig 8 paired panel points',len(rows('fig08_sensitivity_data',kind='matched')),12)
    check('sparse contrasts',[(int(r['n']),int(r['pct']),int(r['informative']),int(r['undefined_draws']))
        for r in rows('scan_slopes') if int(r['informative'])<10],[(40,5,0,2000),(80,5,4,28),(160,5,7,1)])
    check('40 country 10 percent graphs',int(one('scan_slopes',n=40,pct=10)['informative']),13)
    check('40 country 10 percent slope',round(float(one('scan_slopes',n=40,pct=10)['midpoint_slope']),3),-.316)
    check('scan nesting',sum(int(z['identical']) for z in rows('scan_nesting')),3600)
    check('scan additions',sum(int(z['added']) for z in rows('scan_nesting')),86400)
    check('two implementations equal',sum(int(z['paths']) for z in rows('fig04_resimulation') if z['phase']!='density'
            and z['paths']==z['independent_exact']==z['engine_exact']),136500)
    check('all nonduplicated country states',sum(int(z['recorded_spin_states']) for z in rows('fig04_resimulation') if z['phase']!='density'),5108740000)
    check('even degree parity test',sum(int(z['cases']) for z in rows('parity_enumeration') if z['valid']=='1'),33088)
    check('balanced example',sorted(int(z['opposite']) for z in rows('fixed_count_gauge') if z['ground']=='1'),[3,3,4,4])
    check('direct replica checks',len(rows('replica_direct')),12)
    check('all replica correlations',len(rows('replica_configurations')),4650)
    check('independent replica identity',max(abs(float(r['Q200'])-float(r['Qcross'])-float(r['Qvariance'])) for r in rows('replica_configurations'))<1.e-13,True)
    check('negative replica intervals',sum(float(z['hi'])<0 for z in rows('replica_levels',metric='Qcross') if int(z['pct'])),9)
    check('all observation schedules',len(rows('coarse_graphs')),1800)
    check('positive signed excess on all schedules',sum(float(z['gap'])>0 for z in rows('coarse_comparison') if int(z['pct'])),27)
    check('matching temperatures',len(rows('temperature_matched')),72)
    pair=one('temperature_matched',n=80,pct=45,beta=0.55)
    check('Matched 0.55 versus 0.50 in percentage points',
        [round(float(pair[k])*100,3) for k in ('delta_from_matched_050','paired_lo','paired_hi')],[.808,.670,.971])
    check('Matched 80-country means in percent',
          [round(float(one('temperature_matched',n=80,pct=45,beta=t)['mean'])*100,3)
           for t in (.25,.45,.48,.5,.55,1.)],[0.,.033,.150,.330,1.138,23.022])
    for n in SIZES:
        for p in PROPORTIONS[1:]:
            values=sorted(rows('temperature_matched',n=n,pct=p),key=lambda z:float(z['beta']))
            check(f'matched response {n}/{p}',bool(np.all(np.diff([float(v['mean']) for v in values])>0)),True)
    check('paired exact graphs',int(one('exact_contrast')['graphs']),47)
    check('paired exact opposition',round(float(one('exact_contrast')['mean_drop_pp']),3),.423)
    check('dual certificates checked',len(rows('dual_bounds')),13650)
    for p,k,n in [('smoke',1710,189),('tax',3560,173),('parenthood',4095,189)]:
        z=one('monotone',policy=p)
        check(p+' pairs in no-exit subset',(int(z['no_exit_qualifying']),int(z['no_exit'])),(k,n))
    check('forecast tests',len(rows('holdout_predictions')),761)
    check('all loss checks',sum(float(z['lower'])<0<float(z['upper']) for z in rows('holdout_scores')),4)
    check('leave retention',round(float(one('retention_bound',policy='parenthood',beta=0.5)['upper_tail_bound']),5),.01993)
    check('matched extensions',len(rows('extension_checks')),120)
    check('main order checks',len(rows('pair_configurations')),4650)
    check('exact optimization cases',sum(int(r['exact_match']) for r in rows('native_checks')),248)
    check('test topologies',len(rows('optimizer_validation_summary')),8)
    check('small examples',[z['minimum'] for z in rows('example_enumeration',shown=1)],list('0101'))
    check('benchmark tests',all(abs(float(z['enumerated'])-float(z['recursion']))<1e-12 for z in rows('benchmark_validation')),True)
    check('main benchmarks',len(rows('benchmark_tracks')),46500)
    iv=rows('benchmark_integer_checks')
    check('independent allocation counts',len(iv),15)
    check('integer counts and floating recursion',max(float(v['ratio_error']) for v in iv)<5.e-12,True)
    check('positive controls exact zeros',sum(int(v['exact_zero']) for v in iv),3)
    check('no contrast at 5 percent',one('density_slopes',n=40,pct=5)['sign'],'not_estimable')
    check('nested two-placement zero at 10 percent',one('density_slopes',n=40,pct=10)['sign'],'zero')
    check('graph deletions',len(rows('graph_deletion')),450)
    check('negative deletion estimates',sum(float(z['slope'])<0 for z in rows('graph_deletion')),450)
    for key,t,direction in [('opposition',80,-1),('opposition',85,-1),('opposition',90,-1),
                           ('opposition',95,-1),('alignment',90,-1),('Q200','',-1),('unsatisfied','',1)]:
        z=rows('threshold_checks',metric=key,threshold_pct=t)
        check(key+str(t)+' signed conditions',len(z),9)
        check(key+str(t)+' signed slopes',sum(float(v['midpoint_slope'])*direction>0 for v in z),9)
        check(key+str(t)+' ordered graph intervals',sum(float(v['bootstrap_025'])<=float(v['bootstrap_975']) for v in z),9)
    check('signed order components',len(rows('order_decomposition')),27)
    check('negative pair variance slopes',sum(float(r['midpoint_slope'])<0 for r in rows('order_decomposition',metric='dispersion_term')),9)
    for n in SIZES:
        for q in PROPORTIONS[1:]:
            total,count,dispersion=[one('order_decomposition',n=n,negative_pct=q,metric=key)
                           for key in ('Q200','count_term','dispersion_term')]
            for k in ('mean','midpoint_slope'):
                check(f'order identity {k} {n}/{q}',float(total[k]),float(count[k])+float(dispersion[k]))
    for z in rows('network_support'):
        row=one('slopes',phase=z['phase'],n=z['n'],pct=z['negative_pct'],outcome='opposite')
        check(f"support {z['n']} / {z['negative_pct']}",(row['informative'],row['undefined_draws']),(z['informative'],z['undefined_draws']))
        if int(z['informative'])<2:assert not math.isfinite(float(row['lo']))
    w=one('window_overlap_summary',negative_pct='all')
    check('window partition',tuple(int(w[k]) for k in ('both_empty','one_empty','disjoint','overlap')),(62,21,12,25))
    check('median Jaccard over positive unions',float(w['median_jaccard']),0.)
    check('both windows have qualifying pairs',int(w['both_nonempty']),37)
    check('median conditional Jaccard',float(w['median_jaccard_both_nonempty']),1./11.)
    check('total pair recurrences',int(w['total_intersections']),152)
    check('relabelled overlap',float(w['expected_intersections']),3.883351705217003)
    check('largest intersection removed',int(w['intersections_without_largest']),80)
    check('remaining relabelled overlap',round(float(w['expected_without_largest']),2),2.55)
    # Independent comparison of pair identities using integer inner products.
    from simulation_v2 import unpack
    windows={(z['n'],z['network'],z['config'],z['seed']):z for z in rows('window_membership')}
    reproduced=0
    for file in sorted((OUT/'extended').glob('*_states_v2.csv')):
        for path in read(file):
            z=windows[path['n'],path['network'],path['config'],path['seed']]
            spin=2*unpack(path).astype(np.int32)-1
            def pairs(first):
                part=spin[first:first+200]
                return set(zip(*np.where(np.triu(part.T@part<=-160,k=1))))
            early,late=pairs(201),pairs(601)
            assert (len(early),len(late),len(early&late),len(early|late))==tuple(int(z[k]) for k in ('early','late','intersection','union'))
            reproduced+=1
    check('matched pair sets from inner products',reproduced,120)
    ex=one('window_membership',n=160,network=10,config='45_0',seed=341605748)
    check('equal counts and changed membership',tuple(int(ex[k]) for k in ('early','late','intersection')),(22,22,6))
    # Exhaustively permute country labels in one five-country example.
    # Pair events share countries and need not be independent.
    early={(0,1),(0,2),(3,4)}
    late={(1,3),(2,4),(1,4),(1,2)}
    intersections=[len(early & {tuple(sorted((p[i],p[j]))) for i,j in late})
                   for p in itertools.permutations(range(5))]
    check('label permutation expectation',float(np.mean(intersections)),len(early)*len(late)/math.comb(5,2))
    check('distinct main conditional rows',len({(z['n'],z['network'],z['config'],z['replicate']) for z in rows('benchmark_tracks')}),46500)
    check('positive means above own conditional benchmark',sum(float(z['mean_difference'])>0 for z in rows('benchmark_simulation')),9)
    check('largest conditional expectation',max(float(z['exact_conditional_mean']) for z in rows('benchmark_simulation'))<2.4e-12,True)
    check('continuous order independent integer controls',sum(abs(float(z['integer_Q'])-float(z['recursion_Q']))<1.e-12 for z in rows('benchmark_integer_checks')),15)
    check('continuous order exhaustive examples',sum(abs(float(z['enumerated_Q'])-float(z['recursion_Q']))<1.e-12 for z in rows('benchmark_validation')),4)
    check('signed order above transition expectation at all schedules',
          sum(float(z['Q_gap'])>0 for z in rows('coarse_comparison') if int(z['pct']))+
          sum(float(z['Q_gap'])>0 for z in rows('benchmark_simulation') if int(z['negative_pct'])),36)
    check('all-positive order at 200 sweeps within one millionth of transition expectation',
          max(abs(float(z['Q_gap'])) for z in rows('benchmark_simulation') if int(z['negative_pct'])==0)<1.e-6,True)
    check('Jaccard missing',sum(z['jaccard']=='' for z in rows('window_membership')),62)
    for p,counts in [('smoke',(194,10,18721,1730,1100,630,0,0)),('tax',(179,3,15931,3659,3560,0,99,99)),
                     ('parenthood',(190,54,17955,4095,2948,1108,39,0))]:
        r=one('policy_pairs',policy=p)
        check(p+' composition',tuple(int(r[k]) for k in ('countries','waves','pairs','qualify','neither_changed','only_one_changed','both_changed','qualify_exchanged_sides')),counts)
        a=one('benchmark_panels',policy=p)
        check(p+' exact vs MC within 0.01 percentage points',abs(float(a['mean_4999'])-float(a['exact_conditional_mean']))<.0001,True)
        for m in ['wave_margins','prior_state_transition_counts']:
            r=one('case_summary',policy=p,model=m)
            check(p+' '+m+' draws',len(rows('case_draws',policy=p,model=m)),4999)
            check(p+' '+m+' relative to range',float(r['observed'])>float(r['hi']) if m=='wave_margins' else float(r['lo'])<=float(r['observed'])<=float(r['hi']),True)
            q=one('case_order',policy=p,model=m)
            stats=rows('case_order_draws',policy=p,model=m)
            check(p+' '+m+' order draws match persistence draws',
                   [(z['seed'],z['draw']) for z in stats]==[(z['seed'],z['draw']) for z in rows('case_draws',policy=p,model=m)],True)
            values=np.array([float(z['Q']) for z in stats])
            check(p+' '+m+' order quantiles',np.allclose([float(q['lo']),float(q['hi'])],np.quantile(values,[.025,.975]),atol=1.e-14),True)
            check(p+' '+m+' order from distance frequencies',float(q['Q']),
                   sum(float(h['share'])*(1-2*int(h['waves_opposite'])/int(q['T']))**2 for h in rows('case_distances',policy=p)))
            check(p+' '+m+' order exact vs draws',abs(values.mean()-float(q['exact_independent'] or a['expected_Q']))<.00025,True)
            check(p+' '+m+' order relative to range',float(q['Q'])>float(q['hi']) if m=='wave_margins' else float(q['lo'])<=float(q['Q'])<=float(q['hi']),True)
    check('elapsed time threshold',one('case_sensitivity_summary',policy='smoke',model='wave_margins')['threshold'],'15.3')
    check('two wave sensitivity',one('case_sensitivity_summary',policy='tax',model='wave_margins')['observed_pairs'],'7206')
    check('AI type counts',dict(Counter(z['type_label'] for z in rows('ai_policy_events'))),
                        dict(Strategy=17,Framework=19,Legislation=2,Regulation=2))
    check('AI jurisdictions',len({z['country_code'] for z in rows('ai_policy_events')}),19)
    check('AI candidate rows',len(rows('ai_policy_source_audit')),292)
    check('AI scope removals',len(rows('ai_scope_checks')),15)
    check('main instantaneous gap',round(float(one('early_maxima',sweep=50)['max_abs_gap'])*100,2),.19)
    check('centered points',len(rows('figA1_diagnostics_data',kind='configuration')),4500)
    for num in ('05','A2','A3'):
        data=read(dataset(num))
        check(num+' columns',len(data),12*(51 if num=='05' else 401))
        check(num+' bin counts',all(sum(int(t[f'count_{i:02d}']) for i in range(41))==int(t['tracks']) for t in data),True)
    for num in FILES:check(num+' plot files',all(p.is_file() and p.stat().st_size>0 for p in (dataset(num),FIG/(stem(num)+'_v2.pdf'))),True)
    check('PDF figures',len(list(FIG.glob('fig*.pdf'))),14)
    study=read(dataset('09'))
    for letters,policy in zip(('ABC','DEF','GHI'),('smoke','tax','parenthood'),strict=True):
        for j,kind in enumerate(('uptake','distances','summary','sensitivity_summary','composition')):
            src='policy_pairs' if kind=='composition' else 'case_'+kind
            subset=rows(src,policy=policy)
            plotted=[z for z in study if z['policy']==policy and z['source']==kind]
            check('Fig 9 '+policy+' '+kind,len(plotted)==len(subset) and all(
                p['panel']==letters[(0,1,2,2,1)[j]] and all(p[k]==v for k,v in r.items()) for p,r in zip(plotted,subset)),True)
    check('Fig 10 AI records',read(dataset('10'))==rows('ai_policy_events'),True)
    last=one('case_uptake',policy='smoke',year=2024)
    k=int(last['adopters'])
    check('Opposite pairs in the final smoke-free observation',k*(int(last['observed_countries'])-k),9085)
    first=one('case_uptake',policy='smoke',year=2007)
    check('Opposite pairs in the first smoke-free observation',int(first['adopters'])*(int(first['observed_countries'])-int(first['adopters'])),1840)
    for z in log:
        if z['test']=='bibliography pairs':z.update(observed='matching keys',expected='matching keys')
    write(out('validation'),log)
    write(out('solver_summary'),[dict(assignments=4650,exact=sum(int(v['exact']) for v in rows('main_configurations')),
         **{f'negative_signs_{u}':sum(v['sign_bound']=='negative' for v in rows('threshold_checks',metric='opposition',threshold_pct=u)) for u in (80,85,90,95)})])
    print(f'{len(log)} numerical and structural checks passed.',flush=True)
if __name__=='__main__':validate()

