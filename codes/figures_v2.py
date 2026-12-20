"""Network illustrations and empirical policy histories. Render each figure from its named CSV."""
from figure_style_v2 import *

def triangles(data):
    fig,axs=grid(2,2,10.4,left=.049,right=.977,top=.937,bottom=.029,w=.153,d=.274)
    for a,r in zip(axs.flat,data):
        decorate_net(a)
        s=list(map(int,r['spins'].split()))
        t=len(s)==3
        coords=[(-.845,-.618),(0,.765),(.845,-.618)] if t else [(-.74,.713),(.74,.713),(.74,-.713),(-.74,-.713)]
        bb=a.get_position()
        span=2.10*18*bb.width/(10.4*bb.height)
        a.set(xlim=(-.287*span,.713*span),ylim=(-1.04,1.06))
        a.set_aspect('equal')
        signs=dict(zip(r['edges'].split(),map(int,r['signs'].split())))
        for z,sg in signs.items():
            i,j=map('ABCD'.index,z)
            link(a,coords[i],coords[j],sg,sg*s[i]*s[j]<0)
        for i,((x,y),spin) in enumerate(zip(coords,s)):
            node(a,x,y,spin,358)
            a.annotate('ABCD'[i],(x,y),xytext=(15.5 if x>=0 else -15.5,0),textcoords='offset points',va='center',ha='center',fontsize=8)
        # Show the signed product on a cycle basis, next to the same drawing.
        c1=signs['AB']*signs['BC']*signs['AC']
        c2=None if t else signs['AC']*signs['CD']*signs['DA']
        assert (c1>0 and (t or c2>0))==(r['minimum']=='0')
        labels=[r'$M_{-}$',r'$\Phi_{ABC}$']+([] if t else [r'$\Phi_{ACD}$'])+[r'$U_{\min}$']
        values=[str(sum(z<0 for z in signs.values())),'+1' if c1==1 else '−1']+([] if t else ['+1' if c2==1 else '−1'])+[r['minimum']]
        for j,(lab,value) in enumerate(zip(labels,values)):
            v=.66-.175*j+(.082 if not t else 0)
            a.text(.677,v,lab,fontsize=8,transform=a.transAxes,va='center')
            a.text(.919,v,value,ha='right',fontsize=8,transform=a.transAxes,va='center',weight='bold' if j==len(labels)-1 else 'normal')
            if j==len(labels)-1:a.plot([.67,.925],[v+.086]*2,color=LIGHT,lw=.63,transform=a.transAxes)
    return fig

def response(data):
    fig,axs=grid(1,2,7.0,left=.046,right=.975,top=.904,bottom=.18,w=.27)
    a,b=axs[0]
    rr=get(data,panel='A')[0]
    decorate_net(a)
    a.set_aspect('equal');a.set(xlim=(-1.85,1.85),ylim=(-1.08,1.08))
    s=list(map(int,rr['spins'].split()))
    coords=[(-.96,.755),(.96,.755),(-.96,-.755),(.96,-.755)]
    for i,(xy,sg) in enumerate(zip(coords,map(int,rr['signs'].split())),1):
        link(a,(0,0),xy,sg,sg*s[i]<0)
        node(a,*xy,s[i],312)
        a.annotate('ABCD'[i-1],xy,xytext=(16*np.sign(xy[0]),4.5),textcoords='offset points',ha='center',va='center')
        a.annotate('+1' if sg*s[i]>0 else '−1',xy,xytext=(16*np.sign(xy[0]),-5.5),textcoords='offset points',
            ha='center',va='center',color=dark(GREEN if sg*s[i]>0 else RED),weight='bold',fontsize=7)
    node(a,0,0,s[0],400)
    a.text(0,-.385,'Net pressure',ha='center',va='top',fontsize=7)
    a.text(0,-.624,'+2',ha='center',va='top',weight='bold',fontsize=8)
    for _,beta,c,marker,ls in BETA:
        z=get(data,panel='B',beta=beta)
        b.plot(vals(z,'field'),vals(z,'probability'),color=c,ls=ls,marker=marker,markevery=(28,48),ms=3,lw=1.35 if beta=='0.5' else 1.15)
    v=float(get(data,beta='0.5',field=2.)[0]['probability'])
    b.plot([-.8,2,2],[v,v,0],ls='--',color=MID,lw=.65)
    for x,y,lab,xy in [(0,.5,'0.5',(-2.3,.62)),(2,v,f'{v:.3f}',(3.7,.66))]:
        b.scatter(x,y,s=16,color=BLUE,ec=WHITE,lw=.65,zorder=5)
        b.annotate(lab,(x,y),xytext=xy,fontsize=7,ha='center',va='center',
            arrowprops=dict(arrowstyle='-',color=DARK,lw=.65,shrinkB=3))
    b.set(xlim=(-6,6),ylim=(0,1.03),xticks=np.arange(-6,7,2),yticks=[0,.25,.5,.75,1],xlabel='Net policy pressure',ylabel='Adoption probability')
    inside(b,beta_key(),loc='upper left',frame=True)
    return fig

def empirical(data):
    fig,axes=grid(3,3,17.6,left=.088,right=.982,top=.949,bottom=.074,w=.391,d=.55,width_ratios=[1.02,1.04,1.16])
    for letters,case,axs in zip(('ABC','DEF','GHI'),('smoke','tax','parenthood'),axes,strict=True):
        subset=get(data,policy=case)
        assert sorted({r['panel'] for r in subset})==list(letters)
        policy_row(axs,subset)
    return fig

def policy_row(axs,data):
    kind=data[0]['policy']
    smoke=kind=='smoke';tax=kind=='tax';leave=kind=='parenthood'
    a,b,c=axs
    u=get(data,source='uptake');hist=get(data,source='distances')
    year=vals(u,'year');k=vals(u,'adopters');share=k*100/float(u[0]['observed_countries'])
    a.fill_between(year,0,share,step='post',color=pale(BLUE,.132),lw=0)
    a.step(year,share,where='post',c=BLUE,lw=1.24)
    a.scatter(year,share,s=14 if not leave else 5,color=BLUE,edgecolors=WHITE,lw=.34,zorder=4)
    for i in ([0,1,-1] if tax else [0,-1]):
        a.annotate(str(int(k[i])),(year[i],share[i]),xytext=((0,12) if smoke and i==0 else (1,13) if leave and i==0 else (0 if tax else -3,7)),
            textcoords='offset points',ha='center',fontsize=7,weight='bold',color=dark(BLUE))
    a.set(xticks=[2007,2012,2018,2024] if smoke else [2017,2019,2021] if tax else [1971,1990,2010,2024],yticks=range(0,81,20) if leave else range(0,61,15) if tax else range(0,51,10),
          ylim=(0,80 if leave else 60 if tax else 50),xlabel='Year',ylabel='Paid leave for mothers\nEconomies (%)' if leave else 'Beverage tax\nCountries (%)' if tax else 'Smoke-free protection\nCountries (%)')
    a.margins(x=.075 if not tax else .13)
    t=vals(hist,'waves_opposite')
    h=vals(hist,'share')*100
    threshold=int(get(data,source='summary')[0]['threshold'])
    assert abs(h.sum()-100)<1.e-8
    for xx,yy in zip(t,h):
        color=RED if xx>=threshold else BLUE
        b.bar(xx,yy,width=.86 if leave else .75,facecolor=pale(color,.83),edgecolor=color,
                hatch='///' if xx>=threshold and not leave else None,lw=.38 if not leave else .18,zorder=3)
    b.set(ylabel='Pairs (%)',xlabel='Years in disagreement' if leave else 'Waves in disagreement',ylim=(0,20 if leave else 40),
          xticks=[0,10,20,30,40,49,54] if leave else np.arange(len(t)),yticks=range(0,21,5) if leave else range(0,41,10))
    b.axvline(threshold-.5,lw=.74,color=RED,ls='--')
    b.set_xlim(-1.45 if leave else -.67, t.max()+(1.45 if leave else .67))
    row=get(data,source='composition')[0]
    qualifying=int(row['qualify'])
    assert qualifying==sum(int(q['pairs']) for q in hist if int(q['waves_opposite'])>=threshold)
    b.text(.52,.858,f'{qualifying:,} pairs',color=dark(RED),weight='bold',horizontalalignment='center',fontsize=7,transform=b.transAxes)
    b.text(.52,.754,'in all 3 waves' if tax else 'in 49 to 54 years' if leave else 'in 9 or 10 waves',color=DARK,horizontalalignment='center',fontsize=7,transform=b.transAxes)
    # Within each group the measured bar is followed by the two conditional
    # means. Only the randomisations have a distribution conditional on the panel.
    fills=[(RED,'','Observed'),(BLUE,'////','Annual totals' if leave else 'Wave totals'),(GREEN,'....','Transitions')]
    inside(c,[Patch(fc=pale(cl,.80),ec=dark(cl),hatch=h,lw=.52,label=lab)
              for cl,h,lab in fills],loc='upper left',cols=1,frame=True)
    groups=[('summary','≥49 years' if leave else '3 waves' if tax else '≥9 waves')]
    if not leave:groups.append(('sensitivity_summary','≥2 waves' if tax else '≥16 years'))
    for i,(tag,label) in enumerate(groups):
        rr=[get(data,source=tag,model=m)[0] for m in ('wave_margins','prior_state_transition_counts')]
        assert len(get(data,source=tag))==2 and rr[0]['observed']==rr[1]['observed']
        for j,(cl,hatch,_) in enumerate(fills):
            x=i+(j-1)*(.27 if not leave else .23)
            if j==0:
                mean=lo=hi=100*float(rr[0]['observed'])
            else:
                mean,lo,hi=(100*float(rr[j-1][key]) for key in ('mean','lo','hi'))
            c.bar(x,mean,width=.227 if not leave else .19,fc=pale(cl,.80),ec=dark(cl),hatch=hatch,lw=.52,zorder=3)
            if hi>lo:
                c.vlines(x,lo,hi,lw=.84,color=DARK,zorder=4)
                c.plot([x,x],[lo,hi],ls='none',marker='_',ms=4.1,mew=.8,color=DARK,zorder=4)
            if not j or mean<.1:
                txt='0' if mean==0 else f'{mean:.3f}' if mean<.1 else f'{mean:.2f}'
                c.annotate(txt,(x,hi),xytext=(0,3.25),textcoords='offset points',fontsize=7,
                    ha='center',va='bottom',color=dark(cl),weight='bold' if not j else 'normal')
    c.set(ylabel='Pairs (%)',xlabel='Disagreement threshold',xticks=range(len(groups)),xticklabels=[s for _,s in groups],
          xlim=(-.51,.51 if leave else 1.51),ylim=(0,40 if leave else 65 if tax else 16),
          yticks=range(0,41,8) if leave else range(0,61,10) if tax else range(0,17,4))

def ai(data):
    fig,axes=grid(1,2,7.5,left=.069,right=.967,top=.902,bottom=.175,w=.42,width_ratios=[1.23,1])
    a,b=axes[0]
    types=['Strategy','Legislation','Regulation','Framework']
    cols=[BLUE,OCHRE,PURPLE,GREEN]
    labels=['Strategy','Legislation','Regulation','Framework']
    years=np.arange(2017,2025)
    base=np.zeros(len(years))
    inside(a,[Patch(fc=pale(c,.82),ec=dark(c),lw=.55,hatch=h,label=lab) for c,h,lab in zip(cols,('', '///','...','\\\\'),labels)],loc='upper center',cols=2,frame=True)
    for i,(name,col,hatch) in enumerate(zip(types,cols,('','///','...','\\\\'))):
        block=get(data,type_label=name)
        levels=[len(get(block,catalogue_start_year=y)) for y in years]
        a.bar(years,levels,.69,bottom=base,color=pale(col,.82),ec=dark(col),lw=.55,hatch=hatch)
        base+=levels
        nc=len(set(r['country_code'] for r in block))
        b.barh(i-.147,len(block),.324,color=pale(col,.82),ec=dark(col),lw=.55,hatch=hatch)
        b.hlines(i+.18,0,nc,color=dark(col),lw=.8)
        b.plot(nc,i+.18,marker='o',color=dark(col),ms=4.1)
        for j,(value,dy) in enumerate([(len(block),-.13),(nc,.18)]):
            b.text(value+.86,i+dy,str(value),va='center',ha='left',fontsize=7,color=DARK)
    for y,v in zip(years,base):
        a.text(y,v+.22,str(int(v)),ha='center',va='bottom',fontsize=7)
    a.set(xticks=years,ylim=(0,base.max()+3.34),xlabel='Catalogue start year',ylabel='Records')
    a.yaxis.set_major_locator(MaxNLocator(6,integer=True))
    b.set(yticks=range(4),yticklabels=labels,xlim=(0,22),xticks=[0,5,10,15,20],ylim=(3.55,-.55),xlabel='Count')
    b.grid(False);b.grid(axis='x')
    inside(b,[Patch(fc=MID,ec=MID,label='Records'),Line2D([],[],marker='o',ls='none',c=MID,ms=4,label='Countries')],
             loc='center right',frame=True)
    return fig

def figures(only=None):
    configure()
    for k,fn in [('01',triangles),('02',response),('09',empirical),('10',ai)]:
        if only is None or k in only:
            save(fn(read(dataset(k))),k)
if __name__=='__main__':
    import sys
    figures(sys.argv[1:] or None)

