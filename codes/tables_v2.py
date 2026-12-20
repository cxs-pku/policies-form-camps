"""Build the final formatted table-data CSV files from archived results.

Raw values and uncertainty calculations are retained in the corresponding
analysis outputs.
"""
import csv,math,re
from simulation_v2 import read,write,out,SIZES,PROPORTIONS
def rows(name,**where):
    return [r for r in read(out(name)) if all(r[k]==str(v) for k,v in where.items())]
def one(name,**where):
    r=rows(name,**where)
    if len(r)!=1:raise ValueError((name,where,len(r)))
    return r[0]
def num(x):return f'{int(x):,}'
def pct(x,d=2):return f'{float(x)*100:.{d}f}'
def mathnum(x,d=3):return f'{float(x):.{d}f}'
def interval(l,h,d=2):return f'[{pct(l,d)}, {pct(h,d)}]'
def sci(x):
    x=float(x)
    if not x:return '$0$'
    a,b=f'{x:.2e}'.split('e')
    return '$'+a+r'\times 10^{'+str(int(b))+'}$'
def cell(r):
    star=r'^{\ast}' if r['sign_bound']!='unresolved' else ''
    d=4 if r['metric']=='count_term' and abs(float(r['midpoint_slope']))<.01 else 2
    return '$'+mathnum(r['midpoint_slope'],max(3,d))+star+r'\, ['+mathnum(r['bootstrap_025'],d)+r', '+mathnum(r['bootstrap_975'],d)+']$'
def rec(num_,heading,body):
    z=[dict(zip(heading,r)) for r in body]
    assert len(set(heading))==len(heading) and all(len(r)==len(heading) for r in body)
    write(out('table'+num_),z)
    # Re-read exactly what readers receive.
    return [list(r.values()) for r in read(out('table'+num_))]
def table(no,title,key,headers,content,note='',fmt=None,pad='4pt',small=False):
    csv_headers=headers if no!='A6' else [f'{col.strip()}_{side}' for side in ('left','right') for col in headers[:6]]
    content=rec(no,csv_headers,content)
    def joined(v):return ' & '.join(v)+r' \\'
    start=r'\begin{table}[pos=htbp]'+'\n'+r'\centering'+'\n'
    cap=title if no=='01' else r'\rev{'+title+'}'
    head=r'\caption{'+cap+r'}\label{tab:'+key+'}'
    font=r'\sffamily\footnotesize' if small else r'\sffamily\small'
    env='tabularx' if fmt and 'X' in fmt else 'tabular*'
    cols=fmt or 'l'+'r'*(len(headers)-1)
    setup=r'\setlength{\tabcolsep}{'+pad+r'}\renewcommand{\arraystretch}{1.13}'
    open_=r'\begin{'+env+r'}{\linewidth}{'+(r'@{}' if env=='tabularx' else r'@{\extracolsep{\fill}}')+cols+r'@{}}'
    end_=r'\end{'+env+'}'
    lines=[start+head,font,setup,r'\color{change}',open_,r'\toprule',joined(headers),r'\midrule']
    for i,row in enumerate(content):
        if (no=='A2' and i in (6,12)) or (no in ['A1','A3'] and i in (3,6)) or (no=='05' and i in (4,)):
            lines.append(r'\addlinespace[2pt]')
        lines.append(joined(row))
    lines.extend([r'\bottomrule',end_])
    if note:lines.append(r'\par\smallskip\begin{minipage}{\linewidth}\raggedright\footnotesize\rev{'+note+r'}\end{minipage}')
    return '\n'.join(lines+[r'\end{table}'])
def tables():
    t={}
    dic=[
        [r'\old{$s_i$}',r'\old{Policy spin}','policy state',r'\old{$\{-1,+1\}$}','A binary policy criterion'],
        [r'\old{$h_i$}',r'\old{Local field}',r'\old{domestic pressure}','$0$','Domestic covariates'],
        [r'\old{$J_{ij}$}',r'\old{Signed coupling}',r'\old{similarity or differentiation pressure}',r'$\{-1,+1\}$','Independent bilateral observations'],
        [r'\old{$\beta$}',r'\old{Inverse temperature}','response to pressure','$0.5$','Pressure scale and decision opportunities'],
        ['$f$',r'\old{Frustration}','minimum conflict','Bounded','Signed network'],
        ['$U/M$','Unsatisfied fraction','realized conflict','Measured','Signs and states'],
        [r'$P_{\rm opp}$','Persistent opposition','persistent disagreement','Measured','Policy histories'],
        ['$Q_T$','Pairwise order','stability of relative positions','Measured','Policy histories'],
        [r'$Q_{\times}$','Order across runs','recurring relative positions','Measured','Independent repeats on the same signed graph']]
    t['01']=table('01','Core model dictionary.','modelcore',[r'\old{Symbol}',r'\old{Object}','Policy interpretation','Main setting','Evidence required'],dic,
        r'Each existing edge has unit magnitude. The fields and inverse temperature are controls. The last five quantities are calculated from the network, the histories or both. The sign of a policy state follows its coding rule.',
        fmt=r'l>{\raggedright\arraybackslash}p{28mm}>{\raggedright\arraybackslash}Xl>{\raggedright\arraybackslash}p{38mm}',small=True)
    designs=[]
    for phase,title,levels in [('main','Main','0, 15, 30, 45'),('scan','Density scan','5, 10, 20, 25, 35, 40'),
                  ('sensitivity',r'Fields $h_i=\pm0.5$','0, 15, 30, 45'),('beta025',r'$\beta=0.25$','0, 15, 30, 45'),
                  ('beta100',r'$\beta=1$','0, 15, 30, 45'),('random_graph','Random graphs','0, 15, 30, 45')]:
        r=rows(phase+'_configurations')
        graphs={len(set(z['network'] for z in r if z['n']==str(n))) for n in SIZES}
        assert len(graphs)==1
        c=len([z for z in r if z['n']=='40' and int(z['network'])==0 and z['pct']==r[-1]['pct']])
        designs.append([title,levels,str(graphs.pop()),str(c),r[0]['trajectories'],num(sum(int(z['trajectories']) for z in r))])
    matched=[rows('matched'+k+'_configurations') for k in ['025','045','048','055','100']]
    totals=[sum(int(z['trajectories']) for z in collection) for collection in matched]
    assert totals==[4650]*5
    designs.append([r'Matched $\beta$ values','0, 15, 30, 45','10','10','5',num(sum(totals))])
    designs.append(['Extension','0, 15, 30, 45','5','Subset','Subset',num(len(rows('long_sample')))])
    repeats=rows('replication_slopes')
    assert len(repeats)==27 and {v['graphs'] for v in repeats}=={'50'}
    assert {v['paths'] for v in repeats}=={'5000'} and {v['placements'] for v in repeats}=={'500'}
    designs.append(['Independent graphs','5 to 45 in steps of 5','50','10','10',num(sum(int(r['paths']) for r in repeats))])
    t['02']=table('02','Simulation design at each of three system sizes.','design',
        ['Setting',r'Negative ties (\%)','Graphs per size','Assignments','Repeats','Paths'],designs,
        r'Path totals cover $N=40,80,160$. The number of sign assignments applies to each graph at each nonzero fraction. At zero there is one assignment. The scan includes the initial 3,600 paths. The matched comparison adds 4,650 paths at each of five inverse temperatures to a subset of the main experiment. The extension follows existing paths. Random graphs use target percentages. The independent sample repeats all nine signed fractions.',small=True)
    names={'smoke':'Smoke-free protection','tax':'Beverage tax','parenthood':'Paid leave for mothers'}
    cases=[]
    for p,name in names.items():
        r=one('policy_pairs',policy=p)
        u=one('case_summary',policy=p,model='wave_margins')
        cases.append([name,r['countries'],u['first_year']+' to '+u['last_year'],u['threshold']+'/'+r['waves']]+
           [num(r[k]) for k in ['pairs','qualify','neither_changed','only_one_changed','both_changed','qualify_exchanged_sides']]+
           [num(one('monotone',policy=p)['no_exit_qualifying'])])
    t['03']=table('03','Composition of country pairs in persistent disagreement.','composition',
        ['Policy','$N$','Years','Rule','Pairs','Qualify','Neither','One','Both','Swap','No exit'],cases,
        r'The rule gives the minimum number of observations in disagreement divided by the panel length. Neither, one and both count the members of qualifying pairs that changed state. Swap counts pairs that exchanged sides. No exit counts qualifying pairs in which neither member ever moved from the positive to the negative state. The leave series covers economies.',small=True,pad='2pt')
    comparison=[]
    for p,name in names.items():
        q=rows('case_summary',policy=p)
        for i,z in enumerate(q):
            qtest=one('case_order',policy=p,model=z['model'])
            comparison.append([name if not i else '',('Annual totals' if p=='parenthood' else 'Wave totals') if not i else 'Transitions',
                pct(z['observed']) if not i else '',pct(z['mean'],3),interval(z['lo'],z['hi'],3),f"{float(z['upper_tail']):.4f}",
                mathnum(qtest['Q'],4) if not i else '',f"[{mathnum(qtest['lo'],4)}, {mathnum(qtest['hi'],4)}]"])
    t['04']=table('04','Persistent disagreement and pairwise order under two randomizations.','random',
            ['Policy','Condition',r'$P_{\rm opp}$','Mean',r'Central 95\%','$p_{+}$',r'$Q_T$',r'95\% for $Q_T$'],comparison,
            r'The first four numerical columns give the observed percentage of persistently opposed pairs, the mean and central 95\% range of randomized percentages, and the upper tail $p_{+}$. The latter is one plus the number of draws at least as large as the observation, divided by 5,000. The last two columns give observed pairwise order and its central range in the same 4,999 draws. Both rules preserve the adoption totals. The second also preserves entries and exits.',small=True,pad='1.5pt')
    bridge=[]
    for T,key in [(3,'tax'),(10,'smoke'),(54,'parenthood'),(200,'main')]:
        if T==200:
            r=[x for x in rows('benchmark_simulation') if int(x['negative_pct'])]
            ox,ex='observed_mean','exact_conditional_mean'
        else:
            r=[x for x in rows('coarse_comparison',schedule=key) if int(x['pct'])]
            ox,ex='observed','expected'
        assert len(r)==9 and all(int(x.get('paths',x.get('trajectories')))==5000 for x in r)
        obs,exp=[sum(float(a[k]) for a in r)/9 for k in [ox,ex]]
        bridge.append(['Simulated',str(T),str((9*T+9)//10),pct(obs,4),sci(100*exp) if exp<.00001 else pct(exp,4),'$'+pct(obs-exp,4)+'$']+
                      [mathnum(sum(float(a[k]) for a in r)/9,4) for k in ('Q','expected_Q')])
    for p in ('tax','smoke','parenthood'):
        r=one('benchmark_panels',policy=p)
        bridge.append([names[p],r['waves'],str((9*int(r['waves'])+9)//10),pct(r['observed'],4),pct(r['exact_conditional_mean'],4),'$'+pct(r['observed_minus_exact'],4)+'$',
                       mathnum(r['Q'],4),mathnum(r['expected_Q'],4)])
    t['05']=table('05','Observed and expected persistence at four observation frequencies.','bridge',
            ['History','$T$','Minimum',r'$P_{\rm opp}$ (\%)',r'Expected (\%)','Gap (pp)',r'$Q_T$',r'Expected $Q_T$'],bridge,
            r'The minimum is the number of disagreements required in $T$ observations. The gap is the observed percentage minus its expectation in percentage points (pp). Both expectations come from the exact recursion conditional on transitions at the stated frequency. Simulation means weight the nine signed conditions equally, with 5,000 paths each. Short schedules preserve the relative timing of the corresponding policy observations.',pad='2pt',small=True)
    for k in ('A1','A3'):
        grid=[]
        for n in SIZES:
            for p in PROPORTIONS[1:]:
                items=[('opposition',90),('alignment',90),('unsatisfied',''),('Q200','')] if k=='A1' else [('opposition',q) for q in (80,85,90,95)]
                grid.append([str(n),str(p)]+[cell(one('threshold_checks',n=n,negative_pct=p,metric=m,threshold_pct=q)) for m,q in items])
        main=k=='A1'
        heads=([r'$P_{\rm opp}$',r'$P_{\rm align}$',r'$\overline{U}/M$',r'$Q_{200}$'] if main else [str(u)+r'\%' for u in (80,85,90,95)])
        t[k]=table(k,'Within-graph slopes for four measures of conflict and order.' if main else 'Sensitivity of the opposition slope to the persistence threshold.',
            'slopes' if main else 'thresholds',['$N$',r'Neg. (\%)']+heads,grid,
            r'Each cell gives the midpoint slope and its central 95\% interval over 2,000 graph resamples. An asterisk marks a sign determined by the optimization bounds. Slopes use fractions for both axes.',
            small=True,pad='1pt')
    heads=['$N$',r'Neg. (\%)',r'Count term',r'Variance term',r'$Q_{\times}$',r'$\overline Q-Q_{\times}$']
    partition=[]
    for n in SIZES:
        for p in PROPORTIONS[1:]:
            a,b=[one('order_decomposition',n=n,negative_pct=p,metric=m) for m in ('count_term','dispersion_term')]
            def replica(field):
                z=one('replica_levels',n=n,pct=p,metric=field)
                return cell(dict(metric=field,midpoint_slope=z['slope'],bootstrap_025=z['lo'],bootstrap_975=z['hi'],
                    sign_bound='unresolved' if z['sign']=='?' else z['sign']))
            partition.append([str(n),str(p),cell(a),cell(b),replica('Qcross'),replica('Qvariance')])
    d=rec('A1_components',heads,partition)
    part=[r'\par\medskip\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}',r'\toprule',
          ' & '.join(heads)+r' \\',r'\midrule']
    part.extend(' & '.join(row)+r' \\' for row in d)
    part.extend([r'\bottomrule\end{tabular*}',r'\par\smallskip\begin{minipage}{\linewidth}\raggedright\footnotesize\rev{The first two slopes in the lower panel split $Q_{200}$ into $(1-2\overline D)^2$ and $4\,\mathrm{Var}_{i<j}(q_{ij})$ within each path. The last two split the mean over runs into the product across distinct runs and the sample variance across runs. Each pair of slopes sums to the slope for $Q_{200}$ before rounding.}\end{minipage}'])
    t['A1']=t['A1'].replace(r'\end{table}','\n'.join(part+[r'\end{table}']))
    den=[]
    def fresh(n,p):
        z=one('replication_slopes',n=n,pct=p)
        return [z['informative'],'$'+mathnum(z['slope'])+'$' if int(z['informative']) else 'n.e.']
    for z in rows('slopes',phase='scan',outcome='opposite'):
        g=int(z['informative'])
        interval_=('$['+mathnum(z['lo'])+', '+mathnum(z['hi'])+']$') if g>1 else 'n.a.'
        star=r'^{\ast}' if z['sign']=='negative' else ''
        aa='$'+mathnum(z['midpoint_slope'])+star+'$' if g else 'n.e.'
        q=one('bound_coverage',phase='scan',n=z['n'],pct=z['pct'])
        a,b=[float(z[k])*1000 for k in ('numerator_low','numerator_high')]
        w=one('bounds_joint',phase='scan',method='intersection',n=z['n'],pct=z['pct'])
        den.append([z['n'],z['pct'],str(g),num(z['undefined_draws']),aa,interval_,q['exact'],
                    f'$[{a:.3f}, {b:.3f}]$', '$'+mathnum(w['slope'])+'$' if g else 'n.e.']+fresh(z['n'],z['pct']))
    t['A2']=table('A2','Graph support, optimization bounds and replication of the density scan.','scan',
           ['$N$',r'Neg. (\%)','$g$','Lost draws','Slope',r'95\% interval','Exact',r'$10^3$ numerator bounds','Tighter',r"$g'$",r"$B'$"],den,
           r'Of 50 graphs, $g$ supply variation. Lost draws have undefined slopes and are excluded from the interval. Exact gives the number of solved assignments out of 500. An asterisk marks a sign fixed by the bounds. Tighter uses their intersection with the independent bounds. With $g=0$ the slope is not estimable (n.e.). The last columns give support and midpoint slope on 50 new graphs. The estimate with $g^{\prime}=1$ is descriptive.',pad='1.7pt',small=True)
    heads=['$N$',r'Neg. (\%)','Lower','Upper','Tighter','Lower (T)','Upper (T)','Fixed draws',r"$g'$",r"$B'$"]
    dual=[]
    for n in SIZES:
        for p in PROPORTIONS[1:]:
            a,b=[one('bounds_joint',phase='main',n=n,pct=p,method=m) for m in ('parity','intersection')]
            dual.append([str(n),str(p)]+['$'+mathnum(z[k])+'$' for z,k in [
                (a,'lower_slope'),(a,'upper_slope'),(b,'slope'),(b,'lower_slope'),(b,'upper_slope')]]+[num(a['signed_negative_boot'])]+fresh(n,p))
    d=rec('A3_bounds',heads,dual)
    part=[r'\par\medskip\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}',r'\toprule',
          ' & '.join(heads)+r' \\',r'\midrule']
    part.extend(' & '.join(row)+r' \\' for row in d)
    part.extend([r'\bottomrule\end{tabular*}',r'\par\smallskip\begin{minipage}{\linewidth}\raggedright\footnotesize\rev{At 90\%, Lower and Upper use the corresponding endpoints in place of midpoints. Tighter uses intersected bounds. T marks its endpoint checks. The endpoint slopes are sensitivity checks. The numerator bounds test whether the sign is fixed. Fixed draws are resamples in which the primary upper bound on the numerator is negative. The last columns give support and midpoint slope on 50 new graphs.}\end{minipage}'])
    t['A3']=t['A3'].replace(r'\end{table}','\n'.join(part+[r'\end{table}']))
    diag=[]
    for z in rows('window_overlap_summary'):
        diag.append([z['negative_pct'].capitalize(),z['tracks'],z['both_empty'],z['one_empty'],z['disjoint'],z['overlap'],
                     mathnum(z['mean_jaccard']) if z['nonempty_union']!='0' else 'n.a.',
                     pct(z['median_abs']),pct(z['p95_abs']),pct(z['max_abs'])])
    dd=rows('long_diagnostics_summary',metric='opposite_pair_share')
    t['A4']=table('A4','Changes in persistent disagreement and the identities of qualifying pairs.','windows',
             [r'Neg. (\%)','Paths','Both empty','One empty','Disjoint','Overlap',r'Mean $J$','Median','P95','Max'],diag,
             r'The last three columns summarize absolute changes in percentage points. The Jaccard index $J$ excludes empty unions. Disjoint requires two nonempty sets. For the instantaneous share of opposite pairs, median lag-one correlations were '+mathnum(dd[0]['median_lag1_autocorrelation'])+' and '+mathnum(dd[1]['median_lag1_autocorrelation'])+
             r' and median effective sample sizes were '+mathnum(dd[0]['median_effective_sample_size'],1)+' and '+mathnum(dd[1]['median_effective_sample_size'],1)+
             r' for sweeps 201 to 400 and 601 to 800, respectively.',small=True,pad='1.5pt')
    bounds=[]
    for size in SIZES:
        for p in PROPORTIONS:
            v=one('bound_coverage',phase='main',n=size,pct=p)
            vals=[float(one('estimates',phase='main',n=size,pct=p,metric=z)['mean']) for z in ['f_low','f_high','excess_low','excess_high']]
            bounds.append([str(size),str(p),v['exact']+'/'+v['configs'],interval(*vals[:2]),pct(v['width_mean']),interval(*vals[2:])])
    heads=['$N$',r'Neg. (\%)','Exact',r'Mean $f$ bounds',r'Mean width',r'Mean excess bounds']
    extra=rec('A4_bounds',heads,bounds)
    part=[r'\par\smallskip\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}',r'\toprule',
          r' & \multicolumn{3}{c}{$N=40$} & \multicolumn{3}{c}{$N=80$} & \multicolumn{3}{c}{$N=160$} \\',
          r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}',
          r'Neg. (\%)'+r' & Exact & $f$ & Excess'*3+r' \\',r'\midrule']
    for p in PROPORTIONS:
        line=[str(p)]
        for r in extra:
            if str(p)==r[1]:
                line.extend([r[2].split('/')[0],r[3],r[5]])
        assert len(line)==10
        part.append(' & '.join(line)+r' \\')
    part.extend([r'\bottomrule\end{tabular*}',r'\par\smallskip\begin{minipage}{\linewidth}\raggedright\footnotesize\rev{Exact counts solved assignments out of 50 at zero negative ties and 500 elsewhere. The intervals are mean optimization bounds for $f$ and excess conflict $\overline U/M-f$ in percentage points.}\end{minipage}'])
    t['A4']=t['A4'].replace(r'\end{table}','\n'.join(part+[r'\end{table}'])).replace('Changes in persistent disagreement and the identities of qualifying pairs.','Changes in persistent disagreement, pair identities and optimization bounds.')
    emp=[]
    for z in rows('case_sensitivity_summary'):
        smoke=z['policy']=='smoke'
        first=z['model']=='wave_margins'
        emp.append([('At least 16 years' if smoke else 'At least 2 of 3') if first else '',
                   'Wave totals' if first else 'Transitions',num(z['observed_pairs']) if first else '',pct(z['observed']) if first else '',
                   pct(z['mean'],3),interval(z['lo'],z['hi'],3),mathnum(z['upper_tail'],4)])
    t['A5']=table('A5','Sensitivity to elapsed time for smoke-free protection and the number of tax observations.','coding',
        ['Rule','Condition','Pairs','Observed','Mean',r'Central 95\%','$p_{+}$'],emp,
        r'Percentages use 18,721 and 15,931 pairs. Protection compares group 5 with groups 2 to 4. Each interval takes its starting value. Tax responses compare Yes with No. For mothers, Yes denotes a legal right to at least 14 weeks of paid leave. Missing responses are excluded from the complete cohorts.',small=True)
    heads=['Policy','Test years','Cases','Changes','Own','Regional','Difference',r'95\% interval']
    d=[]
    for r in rows('holdout_scores',score='Brier'):
        d.append([names[r['policy']],r['testing'].replace(' ', ', '),r['test_size'],r['changes']]+
              [mathnum(r[k],6) for k in ('own','with_region','difference')]+
              ['$['+mathnum(r['lower'],6)+', '+mathnum(r['upper'],6)+']$'])
    d=rec('A5_forecast',heads,d)
    part=[r'\par\medskip\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}',r'\toprule',
          ' & '.join(heads)+r' \\',r'\midrule']
    part.extend(' & '.join(row)+r' \\' for row in d)
    part.extend([r'\bottomrule\end{tabular*}',r'\par\smallskip\begin{minipage}{\linewidth}\raggedright\footnotesize\rev{The lower panel gives Brier scores on later observations. Difference is the score including regional adoption minus the score using only the focal country’s prior state. Smaller scores indicate more accurate predictions. Intervals resample countries with fitted probabilities held fixed.}\end{minipage}'])
    t['A5']=t['A5'].replace(r'\end{table}','\n'.join(part+[r'\end{table}'])).replace('Sensitivity to elapsed time for smoke-free protection and the number of tax observations.','Policy coding, alternative persistence rules and forecasts of later observations.').replace('country’s','country\'s')
    events=rows('ai_policy_events')
    checks={z['url']:z['status'] for z in rows('ai_policy_url_checks')}
    def ev(z):
        s=z['catalogue_status']
        links=z['reachable_official_domain_links'].split(' | ')
        status=checks[links[0]]
        assert 200<=int(status)<400
        return [z['record_id'],z['catalogue_start_year'],z['country_code'],z['type_label'],'C' if 'complete' in s.lower() else 'A',status]
    assert len(events)==40
    t['A6']=table('A6','National initiatives in the AI catalogue, ordered down each half by start year.','audit',
        ['ID','Year','ISO','Type','Status','HTTP','ID ','Year ','ISO ','Type ','Status ','HTTP '],
        [ev(a)+ev(b) for a,b in zip(events[:20],events[20:])],
        r'ID is the catalogue identifier. ISO gives the economy code. A denotes active and C denotes complete. HTTP records the archived response for the first qualifying link. A successful request checks accessibility. Regulatory categories follow the catalogue.',
        fmt='rrllcr@{\\hspace{5mm}}rrllcr',pad='1.6pt',small=True)
    return t

def write_table_csvs():
    tables()

if __name__=='__main__':
    write_table_csvs()
