"""Plot native pair projections without a pulse or time propagation."""
from pi70_joint import OUT,read,np,F,T,get_native,metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

INK='#193649'
SUB='#466579'
TEAL='#007D78'
RED='#C64923'
NAVY='#385FA3'
LIGHT='#AAC2D6'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.3,
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AABDC9',
    'axes.unicode_minus':False,'legend.frameon':False,'axes.titleweight':'bold'})

def plot():
    fig,axes=plt.subplots(2,2,figsize=(13.3,8.85))
    fig.subplots_adjust(left=.089,right=.967,bottom=.127,top=.843,wspace=.32,hspace=.54)
    fig.text(.048,.934,'70S 双原子态如何影响阻塞',size=19,weight='bold')
    fig.text(.048,.89,'PairInteraction 直接投影    /    10.8 G 平行原子连线    /    单原子拉比频率 4.603 MHz    /    静态筛查',size=11,color=SUB)
    a,b,c,d=axes.ravel()
    for ax,title in zip(axes.ravel(),['3.0 μm 时的各态耦合与失谐','3.0 μm 时的耦合与失谐之比','标称间距处的全谱有效阻塞','不同交点的共振 π 脉冲时间']):
        ax.set_title(title,loc='left',pad=12,fontsize=13)
        ax.set_axisbelow(True)
        ax.grid(axis='x' if ax in (b,d) else 'y',color='#E1E8ED',lw=.85)
    z=get_native('QQ_n5l5',3.)
    e=z['delta']
    g,ratio,tpi,env=metrics(e,z['w'])
    j=np.argmin(abs(e))
    h=np.argmax(np.where(abs(e)<F,g,-1))
    m=g.argmax()
    a.set(xscale='log',yscale='log',xlabel='失谐幅度 |Δ|（MHz）',ylabel='有效拉比频率 g（MHz）',
          xlim=(.7,34000),ylim=(1.e-5,23))
    a.axvspan(.7,F,color='#FBEFE7',zorder=-2)
    a.scatter(abs(e),g,alpha=.47,edgecolors='none',s=11,c='#7097B0')
    x=np.geomspace(.7,3000,40)
    a.plot(x,x*.01,ls='--',color='#627987',lw=1)
    a.text(1.2,2.1,'g / |Δ| = 1%',size=9,color=SUB)
    a.annotate('',xy=(20,.2),xytext=(5,1.6),arrowprops={'arrowstyle':'->','color':SUB})
    for i,col,label,textpos in [(m,TEAL,'主分支',(2600,2.5)),(j,RED,'最近态',(6.8,.00005)),
                                (h,NAVY,'近共振区最强态',(11,.0028))]:
        a.scatter(abs(e[i]),g[i],s=56,c=col,zorder=6,edgecolor='white',lw=.6)
        a.annotate(label,(abs(e[i]),g[i]),textpos,color=col,size=9.3,
                    arrowprops={'arrowstyle':'-','color':col})
    selected=list(np.argsort(-ratio)[:5])+[j]
    vals=100*ratio[selected]
    colors=[TEAL if i==m else RED if i==j else NAVY if i==h else LIGHT for i in selected]
    b.barh(np.arange(len(selected)),vals,height=.54,color=colors)
    b.set(yticks=np.arange(len(selected)),yticklabels=[f'{e[i]:+.2f}' for i in selected],
          xlabel='g / |Δ|（%）',ylabel='失谐 Δ（MHz）',xlim=(0,.68))
    b.invert_yaxis()
    for i,v in enumerate(vals):
        b.text(v+.011,i,f'{v:.3f}%',va='center',color=INK,fontsize=9.3)
    b.text(.97,.06,'前五名和最近态',ha='right',transform=b.transAxes,fontsize=9.2,color=SUB)
    # Only nominal points are compared. Refined roots have no finite B_eff.
    summary=read(OUT/'summary.csv')
    radii=[2.5,3.,3.1,3.2,3.3,3.4,3.5,3.6,3.7,3.8]
    for sign,tag,col,label in [(-1,'QQ_n5l5',TEAL,'含四极，4179 态'),(1,'DD_n5l7',LIGHT,'仅偶极，4553 态')]:
        groups={float(r['R_um']):float(r['B_eff_MHz']) for r in summary if r['model']==tag and r['B_eff_MHz']}
        c.bar(np.arange(len(radii))+.17*sign,[groups[r] for r in radii],width=.33,color=col,label=label)
    c.set(xlabel='实际间距 R（μm）',ylabel='有效阻塞（MHz）',ylim=(0,850),xticks=np.arange(len(radii)),
          xticklabels=[f'{r:.1f}' for r in radii])
    c.legend(ncol=2,loc='upper center',fontsize=9)
    windows=read(OUT/'local_windows.csv')
    rows=[row for row in windows if row['model'] in ('QQ_n4l4','QQ_n5l4','QQ_n5l5','DD') or float(row['R_um'])>3.392]
    tpi=np.array([float(r['pi_time_us']) for r in rows])
    y=np.arange(len(rows))
    d.set(xscale='log',xlabel='共振 π 脉冲时间（μs）',ylabel='交点距离（μm）',xlim=(.09,35000),
          yticks=y,yticklabels=[f"{float(q['R_um']):.4f}" for q in rows],ylim=(5.7,-.7))
    d.axvline(T,ls='--',color=RED,lw=1.2)
    d.axvspan(.09,T,color='#FBEFE7',zorder=-2)
    for i,q in enumerate(rows):
        color=NAVY if q['model'].startswith('DD') else TEAL
        d.hlines(i,.09,tpi[i],color=color,lw=1.5)
        d.scatter(tpi[i],i,color=color,s=42)
        d.text(tpi[i]*1.34,i,f'{tpi[i]:.3g}',color=INK,va='center',size=9.4)
    d.text(.94,.854,'参考门长 0.335 μs',ha='right',transform=d.transAxes,size=9.8,color=RED)
    d.xaxis.set_minor_locator(NullLocator())
    fig.text(.049,.046,'上排使用 4179 态模型，浅橙色区内 |Δ| 小于单原子拉比频率。右下汇集多种截断的交点，时间尺度按单线等幅驱动计算，未模拟 CZ 门。',fontsize=9.9,color=SUB)
    fig.savefig(OUT/'joint.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':plot()
