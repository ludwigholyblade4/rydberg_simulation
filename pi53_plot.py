"""Data figure for 53S optical projections, convergence and geometry."""
from pi53 import OUT,ROOT,read,np,F,T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator,ScalarFormatter

INK='#193649'
SUB='#506777'
TEAL='#007F79'
RED='#BC441C'
BLUE='#395E9D'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.2,'text.color':INK,
 'axes.labelcolor':INK,'xtick.color':SUB,'ytick.color':SUB,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#AAC1CB','axes.unicode_minus':False,'legend.frameon':False,'axes.titleweight':'bold'})
def col(rows,k):return np.array([float(q[k]) for q in rows])
def plot():
    fig,axes=plt.subplots(2,2,figsize=(13.3,8.82))
    fig.subplots_adjust(left=.088,right=.969,bottom=.128,top=.844,wspace=.279,hspace=.52)
    fig.text(.043,.937,'53S 双激发谱与阻塞强度',size=19,weight='bold')
    fig.text(.043,.891,'⁸⁷Rb   /   磁场 10.8 G 平行原子连线   /   Ω/2π = 4.603 MHz   /   由 PairInteraction 本征态直接投影',size=11,color=SUB)
    a,b,c,d=axes.ravel()
    for ax,title in zip(axes.ravel(),['各采样点的有效阻塞','主分支的双激发投影概率','各过零点的有效拉比频率','10 μK 下的距离涨落对 53S 阻塞的影响']):
        ax.set_title(title,loc='left',pad=12,weight='bold',fontsize=12.8)
        ax.grid(axis='y',color='#E1E8ED',lw=.8)
        ax.set_axisbelow(True)
    data=read(OUT/'summary.csv')
    old=read(ROOT/'pi70_mixing/summary.csv')
    for rows,model,name,color,style in [(data,'Q25','53S，±25 GHz',TEAL,'o-'),
            (data,'Q60','53S，±60 GHz',RED,'s'),(old,'QQ_n5l5','70S，±25 GHz',BLUE,'^-')]:
        rows=[row for row in rows if row['model']==model and row['refined_zero']=='False' and float(row['R_um'])<3.8]
        x=col(rows,'R_um')
        y=col(rows,'B_eff_MHz' if model.startswith('QQ') else 'B_spectral_MHz')
        for ax,vals in [(a,y),(b,col(rows,'main_w')*100)]:
            ax.plot(x,vals,style,color=color,mfc='none' if style=='s' else color,ms=8.8 if style=='s' else 5.4,
                lw=1.5,mew=1.4,label=name)
            ax.set(xlabel='实际距离 R（μm）',xlim=(1.74,3.78),xticks=[1.8,2.,2.2,2.5,2.8,3.,3.2,3.5,3.7])
    a.set(yscale='log',ylim=(8,1600),ylabel='有效阻塞（MHz）',yticks=[10,20,50,100,200,500,1000])
    a.yaxis.set_major_formatter(ScalarFormatter())
    a.axhline(10*F,ls='--',color=SUB,lw=.95)
    a.text(1.81,53,'10 倍单原子拉比频率',size=9,color=SUB)
    a.annotate('489 MHz',(2.,489),(1.79,1030),color=TEAL,fontsize=9.4,arrowprops={'arrowstyle':'-','color':TEAL})
    b.set(ylim=(10,105),ylabel='最大投影概率（%）')
    b.legend(loc='lower right',fontsize=9.2)
    b.annotate('约 95%',(2.5,94.74),(2.13,72),color=TEAL,fontsize=9.4,arrowprops={'arrowstyle':'-','color':TEAL})
    for rows,kind,color,marker in [(read(OUT/'roots.csv'),'53S',TEAL,'o'),
                                  (read(ROOT/'pi70_mixing/local_windows.csv'),'70S',BLUE,'^')]:
        c.scatter(col(rows,'R_um'),1000*col(rows,'Omega_sym_MHz'),marker=marker,s=21,alpha=.7,
                  edgecolors='none',color=color,label=kind)
    c.set(yscale='log',ylim=(1.e-4,10000),xlim=(1.65,3.5),ylabel='共振有效耦合 g（kHz）',xlabel='交点距离 R（μm）')
    c.axhline(500/T,color=RED,ls='--',lw=1)
    c.text(1.7,1950,'π 时间 = 334 ns',color=RED,size=9)
    c.legend(ncol=2,loc='upper right',fontsize=9)
    rows=[q for q in read(OUT/'thermal_spectra.csv') if float(q['d_um']) in (1.8,1.9,2.,2.1,2.2,2.3,2.4,2.5,2.6,2.8,3.)]
    x=col(rows,'d_um')
    for key,label,color,marker in [('B_at_R05_MHz','R 的第 5 百分位',BLUE,'^'),('B_at_R50_MHz','R 的中位数',TEAL,'o'),('B_at_R95_MHz','R 的第 95 百分位',RED,'s')]:
        d.plot(x,col(rows,key),marker+'-',ms=4,lw=1.55,label=label,color=color)
    d.set(xlabel='光镊中心间距 d（μm）',ylabel='对应距离处的有效阻塞（MHz）',yscale='log',
          ylim=(10,2500),xlim=(1.76,3.05),yticks=[10,20,50,100,200,500,1000,2000])
    d.yaxis.set_major_formatter(ScalarFormatter())
    d.axhline(10*F,ls='--',color=SUB,lw=.95)
    d.legend(fontsize=8.4,loc='upper right')
    fig.text(.043,.048,'上排均取 Δn ≤ 5、ℓ ≤ 5 并包含四极项，连线仅辅助读图。左下汇集不同截断的已定位交点。右下固定平行几何，只计距离变化。',size=9.9,color=SUB)
    fig.savefig(OUT/'comparison.png',dpi=135)
    plt.close(fig)
if __name__=='__main__':plot()
