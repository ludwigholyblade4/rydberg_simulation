"""Render the results of the numerical 2.5 um scan from local CSV files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from scipy.interpolate import PchipInterpolator
from thermal_25 import DEST, TRAP, normals, offsets, parameters, read, np

ink,blue,teal,red,gray = '#193449','#315db2','#00796b','#bb4928','#60758a'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd6de',
    'xtick.major.size':0,'ytick.major.size':0,'axes.labelpad':6,'legend.frameon':False,
    'legend.fontsize':9,'lines.solid_capstyle':'round','axes.unicode_minus':False})


def curve(ax,x,y,c,label,style='-',marker='o'):
    mask=np.isfinite(y)
    x,y=x[mask],y[mask]
    u=np.linspace(x[0],x[-1],301)
    ax.plot(u,PchipInterpolator(x,y)(u),style,color=c,label=label,lw=2.2)
    ax.plot(x,y,marker,ms=4,mec='white',mew=.55,color=c)


def density(ax):
    t=parameters('calibrated')[1]
    edges=np.arange(2.05,3.36,.0125)
    xmid=.5*(edges[1:]+edges[:-1])
    g=normals(18,682251)
    for temp in [5.,10.]:
        w=TRAP.widths(temp)[:,None]
        x,y=g[:6]*w,g[6:]*w
        bound=(TRAP.energy(x,0)<0)&(TRAP.energy(y,0)<0)
        r,xy=offsets(x[:,bound],y[:,bound],.5*t)
        def line(values,c,label,style='-'):
            hist=np.histogram(values,bins=edges)[0]/np.diff(edges)/len(values)
            ax.plot(xmid,hist,style,lw=1.85,color=c,label=label)
            if style=='-':
                ax.fill_between(xmid,hist,color=c,alpha=.075)
        if temp==5:
            line(xy,gray,'5 μK，距离只计 x、y','--')
        line(r,teal if temp==5 else red,f'{temp:g} μK，三维距离')
    ax.axvline(2.5,color=ink,lw=.9,ls=':')
    ax.axvspan(3.,3.4,color=red,alpha=.06)
    ax.text(3.15,.76,'R ≥ 3 μm',ha='center',color=red,fontsize=9)
    ax.set(xlim=(2.1,3.33),ylim=(0,4.15),xticks=np.arange(2.1,3.31,.2),
           xlabel='门中点间距 R（μm）',ylabel='概率密度（1/μm）')
    ax.legend(loc='upper right')


def plot():
    df=np.genfromtxt(DEST/'comparison.csv',names=True,delimiter=',',encoding='utf-8-sig')
    tr=df['T_uK']
    axial=[r for r in read(DEST/'axial_scan.csv') if r['mode']=='calibrated' and float(r['axial_uK'])<=10]
    tz,f,ref=np.array([[float(r[k]) for k in ['axial_uK','CZ_pct','F_ignore_z_in_R_pct']]
                       for r in axial]).T
    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12,8.65))
    fig.subplots_adjust(left=.091,right=.975,top=.826,bottom=.135,wspace=.277,hspace=.59)
    fig.text(.045,.935,'2.5 μm 间距下的 CZ 门与轴向热运动',weight='bold',fontsize=19)
    fig.text(.046,.889,'850 nm 光镊   /   束腰 1 μm   /   阱深 h × 5 MHz   /   420 与 1013 nm 沿径向对向传播   /   标称阻塞 117.96 MHz',fontsize=10.6,color=gray)
    for ax,title in zip([a,b,c,d],['A    温度与双比特门保真度','B    轴向展宽使大间距事件增多',
                                  'C    固定径向温度为 5 μK，单独改变轴向温度','D    单原子 Ramsey 相干时间']):
        ax.set_title(title,loc='left',pad=11,color=ink,fontsize=12,weight='bold')
        ax.grid(axis='y',color='#e5ecf0',lw=.8)
        ax.set_axisbelow(True)
    m=tr<=10
    for key,col,label,style in [('reference_2um_pct',blue,'2.0 μm，原校准','--'),
            ('original_25_pct',red,'2.5 μm，沿用原波形','-'),
            ('calibrated_25_pct',teal,'2.5 μm，重新校准','-')]:
        curve(a,tr[m],df[key][m],col,label,style)
    a.set(xlim=(-.1,10.1),ylim=(99.385,99.812),xticks=range(0,11,2),
          xlabel='径向与轴向温度（μK）',ylabel='CZ 保真度（%）')
    a.legend(loc='lower left')
    density(b)
    c.plot(tz,ref,ls='--',color=gray,lw=1.55,label='距离只计 x、y')
    curve(c,tz,f,teal,'三维距离，重新校准')
    c.set(xlim=(-.1,10.1),ylim=(99.597,99.774),yticks=np.arange(99.60,99.775,.04),xticks=range(0,11,2),
          xlabel='轴向温度（μK）',ylabel='CZ 保真度（%）')
    c.legend(loc='lower left')
    for ax in [a,c]:
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        y=f[tz==5][0]
        ax.scatter(5,y,s=50,facecolor=teal,edgecolor='white',zorder=4)
    c.annotate(f'{y:.3f}%',xy=(5,y),xytext=(3.55,99.695),fontsize=10,color=teal,ha='center',
               arrowprops=dict(arrowstyle='-',shrinkB=6,color=teal,lw=1))
    m=tr<=20
    curve(d,tr[m],df['T2_IRoff_us'][m],blue,'1013 nm 关')
    curve(d,tr[m],df['T2_IRon_us'][m],teal,'1013 nm 开')
    d.set(xlim=(-.18,20.2),ylim=(2.8,12.8),xlabel='径向与轴向温度（μK）',
          ylabel=r'$T_2^*$（μs）',xticks=range(0,21,5))
    d.legend(loc='upper right')
    fig.text(.046,.04,'图 A 各曲线均计入三维运动。图 C 只在计算阻塞时切换距离模型。图 D 的等待阶段关闭光镊和 420 nm 光。',fontsize=10,color=gray)
    fig.savefig(DEST/'temperature.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot()
