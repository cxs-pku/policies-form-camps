"""Draw simulation panels. Each accepts its own archived, plot-ready CSV."""
from figure_style_v2 import *
from matplotlib.colors import LinearSegmentedColormap,PowerNorm
from matplotlib import patheffects
from matplotlib.ticker import FuncFormatter

OPPOSITION_SLOPE = r'Slope of $P_{\mathrm{opp}}$ on $f$'

def frustration(data):
    fig,ax=grid(1,3,8.5,letters=False,left=.085,right=.982,top=.848,bottom=.318,w=.155,sharey=True)
    rng=np.random.default_rng(111252)
    for j,n in enumerate(SIZES):
        a=ax[0,j];c=SIZE[n]
        xpos=np.arange(0,46,5)
        width=[]
        for p in xpos:
            block=get(data,n=n,pct=p)
            v=vals(block,'f_mid')*100
            assert len(v)==(50 if not p else 500)
            width.append(100*np.mean(vals(block,'f_high')-vals(block,'f_low')))
            a.scatter(p+rng.uniform(-1.41,1.41,len(v)),v,s=2.1,alpha=.126,c=[dark(c)],lw=0)
            if not np.ptp(v):
                a.hlines(v[0],p-1.75,p+1.75,color=dark(c),lw=1.2,zorder=5)
                if not p:a.plot(0,0,'o',color=dark(c),ms=3.3)
                continue
            a.boxplot([v],positions=[p],widths=3.3,patch_artist=True,showfliers=False,manage_ticks=False,
                 boxprops=dict(facecolor=pale(c,.82 if p in PROPORTIONS else .26),edgecolor=dark(c),lw=.72),
                 capprops=dict(color=dark(c),lw=.6),whiskerprops=dict(color=dark(c),lw=.6),
                 medianprops=dict(color=DARK,lw=1.03))
        a.set(xlim=(-3,48),ylim=(-.8,26),xticks=xpos,yticks=np.arange(0,26,5),title=f'N = {n}')
        a.tick_params(axis='x',labelbottom=False,length=1.8)
        b=a.get_position()
        strip=fig.add_axes([b.x0,.147,b.width,.134])
        strip.set(xticks=xpos,xlim=a.get_xlim(),yticks=(0,8),ylim=(0,8))
        strip.bar(xpos,width,width=3.3,color=[pale(c,.82 if p in PROPORTIONS else .37) for p in xpos],ec=dark(c),lw=.55)
        strip.set_axisbelow(True);strip.grid(axis='y')
        if j==0:strip.set_ylabel('Gap (pp)',labelpad=4)
        else:strip.tick_params(labelleft=False)
    ax[0,0].set_ylabel('Frustration (%)')
    fig.supxlabel('Negative ties (%)',fontsize=8,y=.017)
    legend(fig,[Patch(fc=pale(MID,f),ec=MID,lw=.6,label=l) for f,l in [(.82,'Main experiment'),(.26,'Expanded scan')]]+
        [Line2D([],[],color=MID,ls='none',marker='o',alpha=.55,ms=3,label='Sign assignment')],y=.977)
    return fig

def slopes(data):
    fig,ax=grid(1,3,8.5,letters=False,left=.097,right=.982,top=.848,bottom=.258,w=.142,sharey=True)
    assert len(data)==27
    for j,n in enumerate(SIZES):
        a=ax[0,j];c=SIZE[n]
        rows=sorted(get(data,n=n),key=lambda r:int(r['pct']))
        x=vals(rows,'pct');y=vals(rows,'midpoint_slope');support=vals(rows,'informative')
        l,h=vals(rows,'lo'),vals(rows,'hi')
        # Keep one marker per estimate. Estimates with tightened bounds and the
        # independent graph sample are reported beside each other in Tables A2 and A3.
        for xx in x[support<10]:
            a.axvspan(xx-2.47,xx+2.47,facecolor=pale(MID,.095),linewidth=0,zorder=-1)
        a.axhline(0,color=DARK,lw=.74,ls=(0,(3.1,2.1)))
        a.plot(x,np.where(support>=10,y,np.nan),lw=.85,color=pale(c,.72),zorder=1)
        a.set(title=f'N = {n}',ylim=(-1.26,.106),xlim=(2,48),xticks=x,yticks=[-1.2,-.9,-.6,-.3,0])
        a.tick_params(axis='x',labelbottom=False,length=0)
        p=a.get_position()
        strip=fig.add_axes([p.x0,.153,p.width,.086])
        strip.set(xticks=x,xlim=a.get_xlim(),ylim=(0,1),yticks=[])
        strip.set_facecolor(WHITE)
        strip.spines['left'].set_visible(False)
        strip.tick_params(axis='x',length=2,pad=2.5)
        if j==0:strip.text(-.055,.50,'g',va='center',ha='right',transform=strip.transAxes,fontsize=8,style='italic')
        for i,r in enumerate(rows):
            k=int(support[i])
            strip.add_patch(plt.Rectangle((x[i]-2.4,.065),4.8,.87,color=pale(c,.23*k/50),lw=0))
            strip.text(x[i],.48,str(k),ha='center',va='center',fontsize=7,weight='bold' if k<10 else 'normal',color=dark(RED) if k<10 else DARK)
            if not k:
                a.annotate("n.e.",(x[i],-.12),ha='center',va='center',fontsize=7,color=DARK)
                continue
            marker='o' if r['phase']=='main' else 's'
            fc=c if r['sign']!='unresolved' else WHITE
            if k>1:
                assert a.get_ylim()[0]<l[i]<=h[i]<a.get_ylim()[1]
                a.vlines(x[i],l[i],h[i],color=c,lw=.9,zorder=3)
                a.plot([x[i]]*2,[l[i],h[i]],color=dark(c),ls='none',marker='_',mew=.75,ms=4,zorder=3)
            a.plot(x[i],y[i],marker=marker,ls='none',ms=5.1 if r['phase']=='main' else 3.95,
                   mfc=fc,mec=dark(c) if fc!=WHITE else c,mew=.88,zorder=5)
    ax[0,0].set_ylabel(OPPOSITION_SLOPE)
    fig.supxlabel('Negative ties (%)',fontsize=8,y=.022)
    legend(fig,[Line2D([],[],marker=m,color=DARK,ms=ms,ls='none',mfc=fc,label=label) for m,ms,fc,label in [
        ('o',4.6,MID,'Main'),('s',3.9,MID,'Expanded scan'),('o',4,DARK,'Sign determined'),('o',4,WHITE,'Sign unresolved')]]+
        [Patch(fc=pale(MID,.12),ec=LIGHT,lw=.52,label='Fewer than 10 graphs')],space=1.15,y=.977)
    return fig

def density(data,num):
    pairs=num=='A3'
    tmax=50 if num=='05' else 400
    ymax=.52 if pairs else 1.
    fig,axs=grid(3,4,13,letters=False,left=.111,right=.978,top=.866,bottom=.104,w=.16,d=.279,sharey=True,sharex=True)
    cmap=LinearSegmentedColormap.from_list('mass',[PALE,pale(BLUE,.46),pale(BLUE,.87),BLUE,dark(BLUE)])
    norm=PowerNorm(gamma=.365,vmin=0,vmax=1)
    for i,n in enumerate(SIZES):
        for j,p in enumerate(PROPORTIONS):
            z=get(data,n=n,pct=p)
            t=vals(z,'sweep');den=vals(z,'tracks')
            mass=np.array([vals(z,f'count_{b:02d}') for b in range(41)])/den
            assert np.allclose(mass.sum(0),1) and len(z)==tmax+1
            a=axs[i,j]
            step=ymax/40
            for spine in a.spines.values():
                spine.set_visible(True);spine.set_linewidth(.55);spine.set_color(MID)
            a.grid(False)
            a.imshow(mass,extent=(-.5,tmax+.5,-step/2,ymax+step/2),cmap=cmap,norm=norm,
               origin='lower',interpolation='nearest',aspect='auto',rasterized=True)
            if tmax==400:
                a.axvspan(200.5,400.5,color=MID,lw=0,alpha=.085)
                for boundary in (200.5,400.5):
                    a.axvline(boundary,ls=(0,(3,1.6)),lw=.65,color=MID)
            for col,c,ls,width in [('q10',DARK,(0,(3.6,2.1)),.67),('q90',DARK,(0,(1,1.35)),.73),('q50',RED,'-',.64)]:
                if pairs and col!='q50':
                    a.plot(t[::10],vals(z,col)[::10],color=c,linestyle='none',marker='v' if col=='q10' else '^',
                           ms=2.3,mew=.18,mec=WHITE)
                    continue
                a.plot(t,vals(z,col),color=c,ls=ls,lw=width,alpha=.97,
                    path_effects=[patheffects.Stroke(linewidth=width+.42,foreground=WHITE,alpha=.65),patheffects.Normal()])
            if i==0:a.set_title(f'{p}%',pad=4)
            if j==0:a.set_ylabel(f'N = {n}',labelpad=4)
            a.set(xticks=np.arange(0,tmax+1,10 if tmax==50 else 100),xlim=(-.5,tmax+.5),
                    ylim=(-step*1.1,ymax+step*1.1),yticks=[0,.25,.50] if pairs else [0,.50,1.])
            a.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x*100:.0f}'))
    fig.supylabel('Pairs in opposite states (%)' if pairs else 'Adoption (%)',x=.006,fontsize=8)
    fig.supxlabel('Sweep',fontsize=8,y=.018)
    items=[Line2D([],[],color=c,ls=ls,lw=.95,label=label) for c,ls,label in
            [(DARK,(0,(3.6,2.1)),'10th'),(RED,'-','Median'),(DARK,(0,(1,1.35)),'90th')]]
    if pairs:
        for i,m in [(0,'v'),(2,'^')]:
            items[i].set_linestyle('none');items[i].set_marker(m);items[i].set_markersize(3.4)
    if tmax==400:items.append(Patch(fc=pale(MID,.22),ec=LIGHT,lw=.5,label='Sweeps 201 to 400'))
    legend(fig,items,y=.979,x=.727 if tmax==400 else .694,space=1.25)
    left=.085 if tmax==400 else .16
    fig.text(left,.962,'Bin share',fontsize=7,va='center')
    key=fig.add_axes([left+.093,.953,.19,.021])
    key.imshow(np.linspace(0,1,101)[None,:],aspect='auto',cmap=cmap,norm=norm,extent=(0,1,0,1))
    key.set(xticks=[0,.5,1],xticklabels=['0%','50%','100%'],yticks=[])
    key.tick_params(length=1.5,pad=1,labelsize=7)
    for v in key.spines.values():v.set_lw(.35)
    return fig

def evolution(data):
    fig,axs=grid(3,3,13,letters=False,left=.101,right=.977,top=.89,bottom=.104,w=.16,d=.266,sharex=True,sharey='row')
    for i,(metric,ylabel,yl,ticks) in enumerate([
        ('opposite_pairs','Opposite pairs (%)',(-1,53),[0,25,50]),
        ('unsatisfied','Unsatisfied ties (%)',(-1,53),[0,25,50]),
        ('rolling_order_10',r'$Q_{10}$',(-.02,1.03),[0,.5,1])]):
        for j,n in enumerate(SIZES):
            a=axs[i,j]
            for ix,((p,c),ls,marker) in enumerate(zip(FRACTION.items(),LINES,('o','s','^','D'))):
                z=get(data,n=n,pct=p,metric=metric)
                t=vals(z,'sweep');scale=1 if i==2 else 100
                a.fill_between(t,vals(z,'q25')*scale,vals(z,'q75')*scale,lw=0,color=c,alpha=.16)
                a.plot(t,vals(z,'median')*scale,color=c,ls=ls,lw=1.14)
                a.plot(t,vals(z,'median')*scale,color=c,ls='none',marker=marker,ms=3.35,markevery=(2+ix*3,12),mec=WHITE,mew=.4,zorder=8)
            a.set(xticks=np.arange(0,51,10),xlim=(0,50),ylim=yl,yticks=ticks)
            if not i:a.set_title(f'N = {n}')
            if not j:a.set_ylabel(ylabel)
    fig.supxlabel('Sweep',fontsize=8,y=.02)
    legend(fig,[Line2D([],[],color=c,ls=ls,marker=m,ms=3.45,label=f'{p}% negative') for (p,c),ls,m in zip(FRACTION.items(),LINES,('o','s','^','D'))],y=.984)
    return fig

def outcomes(data):
    fig,axs=grid(2,3,12,letters=False,left=.093,right=.982,top=.907,bottom=.113,w=.444,d=.295)
    metrics=[('opposite','Persistent opposition (%)',100,(-.035,.85),[0,.2,.4,.6,.8]),
             ('same','Persistent alignment (%)',100,(-4,104),[0,25,50,75,100]),
             ('unsatisfied','Unsatisfied ties (%)',100,(-1,31),[0,10,20,30]),
             ('Q200',r'Within runs  $Q_{200}$',1,(-.04,1.04),[0,.25,.5,.75,1]),
             ('Qcross',r'Across runs  $Q_{\times}$',1,(-.04,1.04),[0,.25,.5,.75,1]),
             ('Qvariance','Variance across runs',1,(-.0015,.033),[0,.01,.02,.03])]
    for k,(metric,title,mult,yl,ticks) in enumerate(metrics):
        a=axs.flat[k]
        for i,(n,marker) in enumerate(zip(SIZES,MARK)):
            z=get(data,n=n,metric=metric)
            assert len(z)==4
            x=vals(z,'pct')+(i-1)*2.15
            y=vals(z,'mean')*mult
            error(a,x,y,vals(z,'lo')*mult,vals(z,'hi')*mult,SIZE[n],marker,3.85,cap=1.85)
        for p in (7.5,22.5,37.5):a.axvline(p,color=LIGHT,lw=.42,ls=(0,(2,2)),zorder=-1)
        a.set(xlim=(-6,51),xticks=PROPORTIONS,ylim=yl,yticks=ticks)
        a.set_ylabel(title,rotation=90,labelpad=4.0)
    fig.supxlabel('Negative ties (%)',fontsize=8,y=.02)
    legend(fig,size_key(),y=.98)
    return fig

def temperature(data):
    fig,axs=grid(3,3,14.3,letters=False,left=.103,right=.977,top=.891,bottom=.103,w=.175,d=.53,sharey='row',height_ratios=[1,1,.94])
    for j,n in enumerate(SIZES):
        for i,(kind,col,scale) in enumerate([('level','mean',100),('slope','midpoint_slope',1)]):
            a=axs[i,j]
            if i:a.axhline(0,color=MID,lw=.68,ls='--')
            for g,(phase,beta,c,marker,ls) in enumerate(BETA):
                z=get(data,n=n,kind=kind,phase=phase)
                x=vals(z,'pct')+(g-1)*(2.35 if i==0 else 2.05)
                y=vals(z,col)*scale
                l,h=vals(z,'lo')*scale,vals(z,'hi')*scale
                a.plot(x,y,color=c,ls=ls,lw=1.22 if phase=='main' else .98)
                a.errorbar(x,y,yerr=[np.maximum(y-l,0),np.maximum(h-y,0)],fmt=marker,ms=3.8,mew=.62,
                   color=c,ls='none',elinewidth=.82,capsize=1.56,clip_on=False,zorder=4)
            if not i:
                a.set(title=f'N = {n}',xlim=(-6,51),xticks=PROPORTIONS,ylim=(0,26),yticks=range(0,26,5))
            else:a.set(xlim=(9,51),xticks=PROPORTIONS[1:],ylim=(-8.3,.56),yticks=[-8,-6,-4,-2,0])
            if j==0:a.set_ylabel(OPPOSITION_SLOPE if i else 'Persistent opposition (%)')
        a=axs[2,j]
        z=sorted(get(data,n=n,kind='matched'),key=lambda r:float(r['beta']))
        x=vals(z,'beta')
        assert len(x)==4 and np.allclose(x,[.45,.48,.5,.55])
        y=vals(z,'delta_from_matched_050')*100
        a.axhline(0,color=MID,lw=.69,ls='--')
        a.axvline(.50,color=MID,lw=.62,ls=':')
        a.plot(x,y,color=PURPLE,ls='-',lw=1.06)
        error(a,x,y,vals(z,'paired_lo')*100,vals(z,'paired_hi')*100,PURPLE,'D',3.65)
        a.set(xticks=x,xticklabels=[f'{b:.2f}' for b in x],xlim=(.44,.56),ylim=(-.86,1.52),yticks=[-.5,0,.5,1,1.5])
        if not j:a.set_ylabel('Paired change (pp)')
    legend(fig,beta_key(),y=.977)
    for i in (0,1):
        fig.text(.545,axs[i,1].get_position().y0-.055,'Negative ties (%)',fontsize=8,ha='center',va='top')
    fig.supxlabel('Inverse temperature at 45% negative ties',fontsize=8,y=.017)
    return fig

def centred(data):
    fig,axs=grid(3,3,14,letters=False,left=.109,right=.979,top=.894,bottom=.102,w=.23,d=.34)
    for i,n in enumerate(SIZES):
        for j,p in enumerate(PROPORTIONS[1:]):
            a=axs[i,j];z=get(data,n=n,pct=p,kind='configuration')
            u=get(data,n=n,pct=p,kind='bin')
            x=vals(z,'x')*100;y=vals(z,'y')*100
            a.axvline(0,c=MID,ls='--',lw=.55)
            a.axhline(0,c=MID,ls='--',lw=.55)
            ok=vals(z,'exact')==1
            a.scatter(x[ok],y[ok],color=SIZE[n],s=6.5,alpha=.34,lw=0)
            a.scatter(x[~ok],y[~ok],edgecolors=dark(SIZE[n]),facecolors='none',s=7,alpha=.41,lw=.47)
            xx=np.array([x.min(),x.max()])
            a.plot(xx,xx*float(z[0]['slope']),lw=1.1,c=DARK)
            a.plot(vals(u,'x')*100,vals(u,'y')*100,ls='none',marker='D',color=RED,ms=3.6,mec=WHITE,mew=.45,zorder=5)
            if not i:a.set_title(f'{p}% negative')
            if not j:a.set_ylabel(f'N = {n}')
            a.xaxis.set_major_locator(MaxNLocator(5,steps=[1,2,2.5,5,10]))
            a.yaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
    fig.supxlabel('Centered frustration (percentage points)',fontsize=8,y=.015)
    fig.supylabel('Centered persistent disagreement (percentage points)',fontsize=8,x=.005)
    legend(fig,[Line2D([],[],color=BLUE,marker='o',ls='none',ms=3.2,alpha=.85,label='Exact'),
                Line2D([],[],color=BLUE,marker='o',mfc=WHITE,ls='none',ms=3.2,label='Midpoint'),
                Line2D([],[],color=RED,marker='D',ls='none',ms=3.6,label='Bin mean'),
                Line2D([],[],color=DARK,lw=1.1,label='Within-graph slope')],y=.977)
    return fig

def diagnostics(data):
    fig,axs=grid(2,3,13,left=.084,right=.976,top=.93,bottom=.128,w=.415,d=.51)
    a,b,c,d,e,f=axs.flat
    z=get(data,panel='AB')
    x=vals(z,'early')/vals(z,'pairs')*100;y=vals(z,'late')/vals(z,'pairs')*100
    lim=max(x.max(),y.max())*1.08
    a.set(xlim=(-.16,lim),ylim=(-.16,lim),
          xlabel='Sweeps 201 to 400 (%)',ylabel='Sweeps 601 to 800 (%)')
    a.plot([0,lim],[0,lim],color=MID,ls='--',lw=.7)
    a.set_box_aspect(1)
    a.set_aspect('equal',adjustable='box')
    for n,m in zip(SIZES,MARK):
        mask=vals(z,'n')==n
        a.scatter(x[mask],y[mask],color=SIZE[n],marker=m,alpha=.66,s=10,lw=0,clip_on=False,zorder=4)
    a.set_xticks(np.arange(0,lim,2));a.set_yticks(a.get_xticks())
    b.set_axis_off()
    counts=[len(get(z,category=label)) for label in ['both_empty','one_empty','disjoint','overlap']]
    inn=b.inset_axes([.40,.54,.57,.455]);inn.set_facecolor(WHITE)
    inn.barh(range(4),counts,color=[LIGHT,MID,OCHRE,GREEN],height=.62)
    inn.set(yticks=range(4),yticklabels=['Both empty','One empty','Disjoint','Overlap'],xticks=[],xlim=(0,83),ylim=(3.5,-.5))
    inn.tick_params(axis='y',pad=2,length=0)
    for spine in inn.spines.values():spine.set_visible(False)
    for i,v in enumerate(counts):inn.text(v+3,i,str(v),va='center',ha='left',fontsize=7)
    inner=b.inset_axes([.11,0,.875,.43])
    j=np.array([float(r['jaccard']) for r in z if r['jaccard']!=''])
    inner.hist(j,bins=np.linspace(0,1,11),color=BLUE,edgecolor=WHITE,lw=.45)
    inner.set(xticks=[0,.5,1],xlim=(0,1),xlabel='Jaccard index',ylabel='Paths',yticks=[0,20,40])
    inner.text(.97,.91,f'n = {len(j)}',transform=inner.transAxes,ha='right',va='top',fontsize=7)
    c.set(ylabel='Mean bound width (pp)',ylim=(-.4,8.1))
    d.set(ylabel='Excess conflict (pp)',ylim=(-.6,17))
    for i,(n,m) in enumerate(zip(SIZES,MARK)):
        col=SIZE[n]
        u=get(data,panel='C',n=n)
        v=get(data,panel='C2',n=n)
        x=vals(u,'pct')+(i-1)*2.6
        w=vals(u,'width_mean')*100
        new=np.r_[0,vals(v,'gap_pp')]
        assert (new<=w+1.e-7).all()
        c.vlines(x,new,w,lw=1.05,color=col)
        c.plot(x,w,marker=m,c=col,ms=4.0,ls='none')
        c.plot(x,new,marker=m,c=col,ms=3.5,mfc=WHITE,ls='none')
        z=get(data,panel='D',n=n)
        low=get(z,metric='excess_low')
        high=get(z,metric='excess_high')
        yy=(vals(low,'mean')+vals(high,'mean'))*50
        error(d,vals(low,'pct')+(i-1)*2.35,yy,vals(low,'mean')*100,vals(high,'mean')*100,col,m,3.5,cap=1.6)
        for ax,phase,kind in [(e,'sensitivity','Domestic fields'),(f,'random_graph','Random graphs')]:
            ax.set_ylabel(kind+'\n'+OPPOSITION_SLOPE,labelpad=2.5)
            v=get(data,panel='EF',phase=phase,n=n)
            error(ax,vals(v,'pct')+(i-1)*2.8,vals(v,'midpoint_slope'),vals(v,'lo'),vals(v,'hi'),col,m,3.4,cap=1.6)
    for ax in [c,d]:ax.set(xlabel='Negative ties (%)',xticks=PROPORTIONS,xlim=(-6,51))
    for ax in [e,f]:
        ax.set(xlabel='Negative ties (%)',xticks=PROPORTIONS[1:],xlim=(8,52),ylim=(-3.85,.58))
        ax.axhline(0,lw=.65,c=MID,ls='--')
    inside(a,size_key(),loc='center right',anchor=(.995,.43),frame=True)
    inside(c,[Line2D([],[],color=MID,marker='o',ls='none',ms=3.7,label='Parity'),
        Line2D([],[],color=MID,marker='o',mfc=WHITE,ls='none',ms=3.6,label='Tighter')],loc='upper left',frame=True)
    inside(d,size_key(),loc='upper left',frame=True)
    for panel in (e,f):inside(panel,size_key(),loc='lower left',frame=True)
    return fig

def simulation_figures(only=None):
    configure()
    for k,fn in [('03',frustration),('04',slopes),('05',density),('06',evolution),('07',outcomes),
                 ('08',temperature),('A1',centred),('A2',density),('A3',density),('A4',diagnostics)]:
        if only is None or k in only:
            data=read(dataset(k))
            fig=fn(data,k) if fn==density else fn(data)
            save(fig,k)
if __name__=='__main__':
    import sys
    simulation_figures(sys.argv[1:] or None)
