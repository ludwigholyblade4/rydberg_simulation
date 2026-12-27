"""Create bias scan figure and Ramsey/clock tables using existing results."""
from bias_field import OUT,clock,save,read,t2,slope,np
from matplotlib import use
use("Agg")
from matplotlib import pyplot as plt

def load(name):
    return np.genfromtxt(OUT/(name+'.csv'),delimiter=',',names=True,encoding='utf-8-sig')

def make():
    r,u,d,l=map(load,['scan','tuned','drift','leakage'])
    b=r['B_G']
    extra=[]
    for bi in b:
        g=(clock(bi+.001)-clock(bi-.001))/.002
        extra.append(dict(field_G=bi,clock_kHz_G=g*1e3,
                    clock_B_only_ms_10mG=np.sqrt(2)/(2*np.pi*g*.010)*.001,
                    Ryd_B_only_us_10mG=np.sqrt(2)/(2*np.pi*slope(bi)*.010),
                    T2_IRoff_zero_us=t2(bi,0,light=False)))
    save(OUT/'clock.csv',extra)
    ink,blue,orange,teal,muted='#17364a','#305aac','#bc4c24','#00796e','#516978'
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'text.color':ink,
        'axes.edgecolor':'#bdc9d0','axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted})
    fig,ax=plt.subplots(2,2,figsize=(11.5,8.3))
    fig.subplots_adjust(left=.085,right=.97,bottom=.122,top=.85,wspace=.22,hspace=.55)
    fig.text(.056,.93,'偏置磁场与 CZ 门保真度、里德堡相干时间',weight='bold',size=18)
    fig.text(.056,.895,'⁸⁷Rb    /    53S    /    峰值 Ω/2π = 4.603 MHz    /    420 nm 图 2    /    5 μK',color=muted,size=11)
    a,j,c,f=ax.flat
    for q,title in zip(ax.flat,['A   跟踪共振后，低场区对偏置场最敏感','B   高场区的门误差取决于磁场稳定度',
                              'C   Ramsey 等待期间保留红外光','D   激光频率与波形固定在 8.5 G 的校准值']):
        q.set_title(title,loc='left',color=ink,weight='bold',pad=10,fontsize=11.5)
        q.grid(axis='y',alpha=.22)
        if q!=f:
            q.axvline(8.5,ls=':',lw=1.4,c=muted)
            q.set_xlabel('偏置磁场 (G)')
    a.plot(b,r['CZ2_pct'],'o-',c=blue,label='当前波形',ms=4)
    a.plot(b,u['CZ2_pct'],'x--',c=orange,label='逐点调波形',ms=5)
    a.set(xlim=(1.7,12.3),ylim=(95.7,100.05),ylabel='CZ 保真度 (%)')
    a.legend(frameon=False,loc='lower right')
    a.text(8.7,98.2,'8.5 G',color=muted)
    for key,col,name in [('zero',teal,'无额外磁噪'),('10mG',blue,'固定 10 mG'),('rel1e3',orange,'固定 0.1%')]:
        j.plot(b,1e4*(100-r['CZ2_'+key+'_pct']),'o-',c=col,label=name,ms=3)
        c.plot(b,r['T2_'+key+'_us'],'o-',c=col,label=name,ms=3)
    j.set(xlim=(7.35,30.5),ylim=(2350,2780),ylabel='CZ 总误差 (ppm)')
    j.legend(frameon=False,loc='upper left')
    c.set(xlim=(1.5,30.5),ylim=(3.6,6.1),ylabel='基态–里德堡态 T₂* (μs)')
    c.legend(frameon=False,loc='lower left')
    f.plot(d['drift_mG'],d['CZ2_estimated_pct'],color=blue,lw=2)
    f.axvline(0,ls=':',lw=1.4,c=muted)
    f.set(xlim=(-200,200),ylabel='估算 CZ 保真度 (%)',xlabel='未补偿的静态场偏移 (mG)')
    f.set_ylim(98.4,99.9)
    f.plot(100,d['CZ2_estimated_pct'][d['drift_mG']==100][0],'o',color=orange)
    f.text(104,99.5,'99.45%',color=orange)
    fig.text(.055,.029,'A 无额外磁噪。B、C 沿用当前波形，假设纵向磁噪为两原子共模的准静态高斯涨落，标注值均为 RMS。D 单独改变场偏移。',size=9,color=muted)
    fig.savefig(OUT/'bias.png',dpi=145)

if __name__=='__main__':
    make()
