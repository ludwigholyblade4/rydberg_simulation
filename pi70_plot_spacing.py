"""Plot only saved static data and geometric quantiles."""
from pi70_spacing import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
def read(stem):
    with (OUT/(stem+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def column(rows,key):
    return np.array([float(r[key]) for r in rows])
def plot():
    ink='#193649'
    sub='#496779'
    teal='#007F7B'
    red='#BF451C'
    blue='#3B64AC'
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.0,
        'text.color':ink,'axes.labelcolor':ink,'xtick.color':sub,'ytick.color':sub,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#AEC1CA',
        'axes.unicode_minus':False,'legend.frameon':False})
    fig,axes=plt.subplots(2,2,figsize=(12.8,8.75))
    fig.subplots_adjust(left=.082,right=.968,bottom=.122,top=.845,wspace=.255,hspace=.51)
    fig.text(.045,.937,'70S 双激发能谱与间距选择',size=19,weight='bold')
    fig.text(.045,.89,'Rb  |  10.8 G 平行原子连线  |  单原子 Ω/2π = 4.603 MHz  |  各图横轴均为实际距离 R（μm）',size=11,color=sub)
    a,b,c,d=axes.ravel()
    for ax,title in zip(axes.ravel(),['主分支保留多少目标双激发成分','离激光共振最近的能级','部分过零点的有效耦合','10 μK 下的三维间距分布']):
        ax.set_title(title,loc='left',pad=12,fontsize=13,weight='bold',color=ink)
        ax.grid(axis='y',color='#E0E8EB',lw=.8)
        ax.set_axisbelow(True)
    for n,field,col,lbl in [(60,0.,blue,'60S，零场'),(70,B,teal,'70S，10.8 G')]:
        data=[q for q in read('thesis') if float(q['n'])==n and float(q['field_G'])==field and float(q['R_um'])<=8]
        a.plot(column(data,'R_um'),column(data,'main_w')*100,'o-',color=col,ms=4,label=lbl)
    a.set(xlim=(2.38,8.12),ylim=(30,104),ylabel='最大投影概率（%）',xticks=[2.5,3,4,5,6,7,8])
    a.legend(loc='lower right',title='相同偶极截断')
    a.scatter([5],[99.389],s=75,facecolors='none',edgecolors=red,zorder=5)
    a.annotate('图 6.6 对照点',(5,99.389),(5.45,78),arrowprops={'arrowstyle':'->','color':sub},fontsize=9)
    models=[('QQ_n5l4',blue,'含四极，ℓ ≤ 4','^'),('QQ_n5l5',teal,'含四极，ℓ ≤ 5','o'),('DD_n5l7',red,'仅偶极，ℓ ≤ 7','s')]
    for tag,col,lab,m in models:
        rows=read(tag+'_points')
        if tag in ('QQ_n5l5','DD_n5l7'): rows+=read(tag+'_direct')[:1]
        b.scatter(column(rows,'R_um'),np.abs(column(rows,'nearest_MHz'))/F,s=38,marker=m,facecolors='none',edgecolors=col,lw=1.6,label=lab)
    b.set(yscale='log',xlim=(2.77,3.83),ylim=(.15,120),ylabel='最近失谐幅度 / 单原子拉比频率')
    b.axhspan(.15,1,color='#FDEFE6',zorder=-2)
    b.axhline(10,ls='--',color=sub,lw=1)
    b.set_yticks([.2,1,10,100],labels=['0.2','1','10','100'])
    b.legend(fontsize=8.5,loc='lower right')
    for tag,col,m in [('DD',red,'s'),('QQ_n4l4',teal,'o'),('QQ_n5l4',teal,'o'),('QQ_n5l4_30',teal,'o'),
                      ('QQ_n5l5',teal,'o'),('DD_n5l5',red,'s'),('DD_n5l6',red,'s'),('DD_n5l7',red,'s')]:
        rows=read(tag+'_roots')
        c.scatter(column(rows,'R_um'),column(rows,'Omega_sym_MHz')*1000,marker=m,s=20 if tag.startswith('DD_n') else 48,
                  alpha=.73 if tag.startswith('DD_n') else 1,color=col,linewidths=0)
    c.scatter([],[],marker='s',color=red,label='仅偶极')
    c.scatter([],[],marker='o',color=teal,label='含四极')
    c.set(yscale='log',xlim=(2.44,3.5),ylim=(.00001,6000),ylabel='对称单激发到该态的耦合（kHz）')
    c.legend(loc='lower left',fontsize=9)
    c.text(2.59,1100,'约 1.4–1.5 MHz',size=9)
    c.annotate('2.27 kHz',(3.393,2.27),(3.255,120),arrowprops={'arrowstyle':'->','color':sub},fontsize=9)
    thermal=[q for q in read('thermal') if float(q['d_um']) in [2.5,3,3.2,3.4,3.5,3.6,3.8]]
    d.axvspan(3.5,4.2,color='#E2F3EF')
    for i,q in enumerate(thermal):
        for low,hi,lw,col,lab in [('p01','p99',1.6,'#8DA8B9','1–99%'),('p05','p95',5,teal,'5–95%')]:
            d.plot([float(q[low]),float(q[hi])],[i,i],lw=lw,color=col,solid_capstyle='round',label=lab if i==0 else None)
        d.scatter(float(q['p50']),i,marker='o',s=24,edgecolors='white',facecolors=ink,zorder=10,label='中位数' if i==0 else None)
    d.set(yticks=range(len(thermal)),yticklabels=[q['d_um'] for q in thermal],ylim=(-.65,7.35),xlim=(2.1,4.47),ylabel='光镊中心间距（μm）')
    d.legend(fontsize=8.5,loc='upper left',ncol=3,handlelength=1.4)
    fig.text(.047,.048,'右上仅显示采样点。左下包含多个不同截断的结果。右下浅绿色为 3.5–4.2 μm，热分布只反映几何距离，未计算门误差。',fontsize=10,color=sub)
    fig.savefig(OUT/'spacing.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':plot()
