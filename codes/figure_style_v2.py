"""Common 18 cm journal layout. Use a single, embedded Arial family throughout."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator
import numpy as np
from simulation_v2 import FIG,WORK,SIZES,PROPORTIONS,read,write,out

RED,GREEN,BLUE,OCHRE,PURPLE="#B6463E","#5E8D68","#4D74A6","#B89155","#7D679B"
DARK,MID,LIGHT,PALE,WHITE="#343434","#767676","#D7D7D7","#FBFBFB","#FFFFFF"
FRACTION=dict(zip(PROPORTIONS,(DARK,BLUE,OCHRE,PURPLE)))
SIZE=dict(zip(SIZES,(BLUE,OCHRE,PURPLE)))
MARK=('o','s','^')
LINES=('-', (0,(4,1.6)),(0,(4,1.5,1,1.5)), (0,(1.3,1.25)))
BETA=(('beta025','0.25',GREEN,'^',LINES[1]),('main','0.5',BLUE,'o','-'),('beta100','1.0',RED,'s',LINES[2]))
FILES=dict(zip('01 02 03 04 05 06 07 08 09 10 A1 A2 A3 A4'.split(),
        'triangles model frustration frustration_slopes adoption_trajectories opposition_trajectories outcomes sensitivity policy_histories ai diagnostics adoption disagreement checks'.split(),strict=True))
LOCAL_KEYS={'01':[], '02':[1], '09':[2,5,8], '10':[0,1], 'A4':[0,2,3,4,5]}
def stem(number):return 'fig'+number+'_'+FILES[number]
def dataset(number):return out(stem(number)+'_data')
def get(rows,**filters):return [r for r in rows if all(str(r[k])==str(v) for k,v in filters.items())]
def vals(rows,k):return np.array([float(r[k]) for r in rows])
def pale(c,f=.45):return tuple(1-(1-np.asarray(to_rgb(c)))*f)
def dark(c):return tuple(np.asarray(to_rgb(c))*.8)
def configure():
    font_manager.findfont("Arial",fallback_to_default=False)
    plt.rcParams.update({
        'font.family':'Arial','font.size':8,'axes.titlesize':8,'axes.labelsize':8,
        'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.7,
        'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':2.7,'ytick.major.size':2.7,
        'xtick.major.pad':2.2,'ytick.major.pad':2.2,
        'lines.linewidth':1.2,'patch.linewidth':.8,'figure.facecolor':WHITE,'axes.facecolor':PALE,
        'axes.titlepad':5.0,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#444444','text.color':DARK,'axes.labelcolor':DARK,'xtick.color':DARK,
        'ytick.color':DARK,'grid.color':LIGHT,'grid.linewidth':.4,'grid.alpha':.8,'axes.axisbelow':True,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':500,'legend.framealpha':1,'legend.edgecolor':'#999999',
        'legend.facecolor':WHITE,'legend.fancybox':False,'hatch.linewidth':.45,
        'mathtext.fontset':'custom','mathtext.rm':'Arial','mathtext.it':'Arial:italic',
        'mathtext.bf':'Arial:bold','mathtext.cal':'Arial','mathtext.sf':'Arial','mathtext.tt':'Arial',
        'mathtext.bfit':'Arial:bold:italic','mathtext.fallback':None})
def grid(rows,cols,h,left=.085,right=.98,top=.865,bottom=.17,w=.25,d=.44,letters=True,**kw):
    fig,ax=plt.subplots(rows,cols,figsize=(18/2.54,h/2.54),squeeze=False,**kw)
    fig.subplots_adjust(left=left,right=right,top=top,bottom=bottom,wspace=w,hspace=d)
    for i,a in enumerate(ax.flat):
        a.grid(axis='y')
        b=a.get_position()
        if letters:fig.text(b.x0-.015,b.y1+.009,chr(65+i),ha='left',va='bottom',fontsize=9,fontweight='bold',zorder=30)
    return fig,ax
def legend(fig,handles,y=.99,cols=None,x=.5,framed=False,space=1.65):
    lg=fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(x,y),ncol=cols or len(handles),
        handletextpad=.5,handlelength=2.25,borderaxespad=0,frameon=framed,columnspacing=space,borderpad=.32)
    lg.get_frame().set_linewidth(.55)
    return lg
def inside(a,handles,loc='upper left',cols=1,anchor=None,frame=False):
    opts=dict(loc=loc,ncol=cols,frameon=frame,borderaxespad=.43,borderpad=.34,
              handletextpad=.4,handlelength=1.18,columnspacing=.95,labelspacing=.26,fontsize=7)
    if anchor is not None:opts['bbox_to_anchor']=anchor
    key=a.legend(handles=handles,**opts)
    key.get_frame().set_linewidth(.45)
    key.get_frame().set_edgecolor(LIGHT)
    key.set_zorder(20)
    return key

def size_key():
    return [Line2D([],[],color=SIZE[n],marker=m,ls='none',markersize=4,label=f'N = {n}') for n,m in zip(SIZES,MARK)]
def beta_key():
    return [Line2D([],[],color=c,ls=ls,marker=m,markersize=3.8,label='β = '+b) for _,b,c,m,ls in BETA]
def save(fig,number):
    FIG.mkdir(parents=True,exist_ok=True)
    target=FIG/(stem(number)+'_v2.pdf')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    # Test placement on every single-figure build, including standalone draws.
    letters=[t.get_text() for t in fig.texts if t.get_fontsize()==9 and t.get_weight()=='bold']
    if number not in LOCAL_KEYS:
        assert not letters and fig.legends,number
    else:
        assert not fig.legends and not fig._supxlabel and not fig._supylabel and not fig._suptitle
        assert letters==[chr(65+i) for i in range(len(fig.axes))] and len(fig.texts)==len(letters)
        assert all(not ax.get_title() for ax in fig.axes)
        required=LOCAL_KEYS[number]
        assert [j for j,a in enumerate(fig.axes) if a.get_legend() is not None]==required
        for j in required:
            a=fig.axes[j]
            key=a.get_legend().get_window_extent(renderer)
            assert all(a.bbox.contains(*pt) for pt in key.get_points()),(number,j,key)
            # Check the whole legend, not only its label baselines.
            assert all(not key.overlaps(t.get_window_extent(renderer)) for t in a.texts if t.get_visible()),(number,j)
            assert all(not key.overlaps(p.get_window_extent(renderer)) for p in a.patches if p.get_visible()),(number,j)
            for curve in a.lines:
                if not curve.get_visible():continue
                path=curve.get_transform().transform_path(curve.get_path())
                assert not path.intersects_bbox(key,filled=False),(number,j,'under legend')
                assert not any(key.contains(*q) for q in path.vertices),(number,j,'point under legend')
            for collection in a.collections:
                if isinstance(collection,matplotlib.collections.PathCollection):
                    coords=collection.get_offset_transform().transform(collection.get_offsets())
                    assert not any(key.padded(3).contains(*q) for q in coords),(number,j,'point under legend')
                if isinstance(collection,matplotlib.collections.LineCollection):
                    assert all(not collection.get_transform().transform_path(path).intersects_bbox(key,filled=False)
                               for path in collection.get_paths()),(number,j,'interval under legend')
    if number=='07':
        assert all(a.get_ylabel() and a.yaxis.label.get_rotation()==90 and not a.get_title() for a in fig.axes)
    if number=='09':
        assert all(a.get_xlabel() and a.get_ylabel() for a in fig.axes)
        assert [len(fig.axes[i].patches) for i in LOCAL_KEYS[number]]==[6,6,3]
        assert all(fig.axes[i].get_ylabel()=='Pairs (%)' for i in LOCAL_KEYS[number])
    for t in [*fig.texts,*[lab for a in fig.axes for lab in (*a.texts,a.title,a.xaxis.label,a.yaxis.label,*[t.label1 for axis in [a.xaxis,a.yaxis] for t in axis._update_ticks()])],*[tx for lg in fig.legends for tx in lg.get_texts()],*[t for a in fig.axes if a.get_legend() for t in a.get_legend().get_texts()]]:
        if t.get_visible() and t.get_text().strip():
            box=t.get_window_extent(renderer)
            if box.width>1 and (box.x0<-.5 or box.x1>fig.bbox.width+.5 or box.y0<-.5 or box.y1>fig.bbox.height+.5):
                raise ValueError(f'{number} label outside figure {t.get_text()!r} {box} {fig.bbox.bounds}')
    fig.savefig(target,metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    plt.close(fig)
def error(a,x,y,lo,hi,c,marker='o',size=4,mfc=None,cap=2):
    a.vlines(x,lo,hi,color=c,lw=.85,zorder=3)
    for level in [lo,hi]:a.plot(x,level,ls='none',marker='_',ms=cap*2,color=c,mew=.8,zorder=3)
    a.plot(x,y,ls='none',marker=marker,ms=size,mfc=c if mfc is None else mfc,mec=c,color=c,mew=.8,zorder=4)
def decorate_net(a):
    a.set(xticks=[],yticks=[])
    a.set_axis_off();a.grid(False)
def node(a,x,y,s,size=270):
    c=BLUE if s>0 else PURPLE
    a.scatter([x],[y],s=size,c=[c],edgecolors=WHITE,linewidths=1.15,zorder=5)
    a.text(x,y,'+' if s>0 else '−',ha='center',va='center',color=WHITE,weight='bold',fontsize=10,zorder=6)
def link(a,p,q,sign,fail):
    a.plot(*np.asarray([p,q]).T,ls='-' if sign>0 else (0,(4,2)),color=GREEN if sign>0 else RED,lw=1.65,zorder=1)
    if fail:
        x,y=np.mean([p,q],axis=0)
        a.plot(x,y,marker='o',ms=8,c=WHITE,zorder=3)
        a.plot(x,y,marker='x',ms=5.2,mew=1.18,c='#111111',zorder=4)

