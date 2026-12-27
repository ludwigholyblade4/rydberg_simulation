"""Radial Rydberg excitation only, 850 nm tweezers."""
from thermal_gate import OUT,np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from scipy.interpolate import PchipInterpolator

def table(p):
    return np.genfromtxt(p/'temperature.csv',delimiter=',',names=True,encoding='utf-8-sig')

def main():
    full=table(OUT)
    planar=table(OUT/'planar')
    ink,teal,blue,gray,red='#17354a','#007767','#2b5bb4','#516b7f','#b84923'
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
        'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
        'axes.edgecolor':'#adc0ca','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11.7,8.6))
    fig.subplots_adjust(top=.845,bottom=.125,wspace=.27,hspace=.52,left=.09,right=.975)
    fig.text(.045,.926,'原子温度对 CZ 门和里德堡相干时间的影响',fontsize=18,weight='bold')
    fig.text(.045,.886,'径向双光子激发    /    850 nm 光镊    /    束腰 1 μm    /    阱深 h × 5 MHz    /    门期间关镊 358 ns    /    两原子间距 2 μm',color=gray,fontsize=10.4)
    a,b,c,d=axes.flat
    for q,title in zip(axes.flat,['A   包含未重捕获损失的 CZ 保真度','B   基态到里德堡态的 Ramsey 相干时间',
                                'C   各项运动误差如何随温度增长','D   门结束时，双原子中至少一个未重捕获']):
        q.set_title(title,loc='left',pad=11,color=ink,weight='bold',fontsize=11)
        q.set_xlabel('关镊前的原子温度 (μK)')
        q.grid(axis='y',alpha=.23)
    def line(ax,data,field,color,lab,end=20,start=0,scale=1,style='-'):
        t=data['temp_uK']
        mask=(t>=start)&(t<=end)
        x=t[mask]
        y=data[field][mask]*scale
        xx=np.linspace(start,end,401)
        yy=PchipInterpolator(x,np.log(y) if ax.get_yscale()=='log' else y)(xx)
        ax.plot(xx,np.exp(yy) if ax.get_yscale()=='log' else yy,style,c=color,label=lab,lw=2)
        ax.plot(x,y,'o',ms=3.7,c=color)
    line(a,full,'CZ_pct',blue,'保留三维热分布')
    line(a,planar,'CZ_pct',teal,'仅径向平面运动',style='--')
    a.set(xlim=(0,20),ylim=(99.28,99.83),ylabel='平均 CZ 保真度 (%)')
    a.axvline(5,color=gray,ls=':',lw=1)
    a.annotate('5 μK',(5,99.65),xytext=(7,0),textcoords='offset points',color=gray)
    a.legend(loc='lower left',frameon=False,fontsize=9)
    line(b,full,'T2_IRoff_us',teal,'1013 nm 关')
    line(b,full,'T2_IRon_us',blue,'1013 nm 开')
    b.set(xlim=(0,20),ylim=(2.8,13),ylabel='Ramsey T₂* (μs)')
    b.axhline(5,ls=':',lw=1,color=gray)
    b.legend(frameon=False,loc='upper right',fontsize=9)
    c.set_yscale('log')
    line(c,full,'doppler_ppm',blue,'多普勒')
    line(c,full,'spacing_ppm',red,'间距与阻塞')
    line(c,full,'release_ppm',teal,'重捕获',start=12)
    c.set(xlim=(0,20),ylim=(.5,6000),ylabel='附加门误差 (ppm)')
    c.legend(loc='upper left',frameon=False,fontsize=9)
    line(d,full,'pair_loss_ppm',blue,'保留三维热分布',end=50,scale=1e-4)
    line(d,planar,'pair_loss_ppm',teal,'仅径向平面运动',end=50,scale=1e-4,style='--')
    d.set(xlim=(0,50),ylim=(-.02,1.10),ylabel='双原子重捕获损失 (%)')
    d.legend(loc='upper left',frameon=False,fontsize=9)
    fig.text(.045,.039,'所有激发光均沿径向。B、C 保留三维热分布。0 μK 表示运动基态。高温区对阱的非谐性和初态制备更敏感，20 μK 以上仅供趋势参考。',fontsize=9.2,color=gray)
    fig.savefig(OUT/'temperature.png',dpi=150)
    plt.close(fig)
    radial(planar,ink,teal,blue,gray,red)

def radial(data,ink,teal,blue,gray,red):
    fig,(a,b,c)=plt.subplots(1,3,figsize=(13.1,4.85))
    fig.subplots_adjust(top=.75,bottom=.216,wspace=.32,left=.069,right=.98)
    fig.text(.032,.91,'关镊期间的径向运动  |  温度、CZ 保真度与 Ramsey 相干时间',fontsize=16.5,weight='bold')
    fig.text(.032,.838,'⁸⁷Rb  53S    /    850 nm 光镊    /    1 μm 束腰    /    阱深 h × 5 MHz    /    4.603 MHz 双光子驱动    /    358 ns 后重新开镊',color=gray,fontsize=10.4)
    for q,ttl in zip([a,b,c],['A   未剔除丢失的 CZ 保真度','B   基态–里德堡态相干时间','C   双原子重捕获损失']):
        q.set_title(ttl,loc='left',fontsize=11.5,fontweight='bold',color=ink,pad=10)
        q.set_xlabel('原子温度 (μK)')
        q.grid(axis='y',alpha=.23)
    def line(ax,key,color,lab,start,end,log=False):
        mask=(data['temp_uK']>=start)&(data['temp_uK']<=end)
        xx=data['temp_uK'][mask]
        yy=data[key][mask]
        x=np.linspace(start,end,251)
        z=PchipInterpolator(xx,np.log(yy) if log else yy)(x)
        ax.plot(x,np.exp(z) if log else z,c=color,lw=2.1,label=lab)
        ax.scatter(xx,yy,s=18,c=color)
    line(a,'CZ_pct',blue,None,0,20)
    a.set(xlim=(0,20),ylim=(99.66,99.795),ylabel='CZ 保真度 (%)')
    a.axvline(5,color=gray,ls=':',lw=1)
    a.annotate('5 μK  •  99.761%',(5,99.76074),xytext=(8,16),textcoords='offset points',color=blue)
    line(b,'T2_IRoff_us',teal,'1013 nm 关',0,20)
    line(b,'T2_IRon_us',blue,'1013 nm 开',0,20)
    b.axhline(5,color=gray,ls=':',lw=1)
    b.set(xlim=(0,20),ylim=(2.5,13),ylabel='Ramsey T₂* (μs)')
    b.legend(frameon=False,fontsize=9,loc='upper right')
    c.set_yscale('log')
    line(c,'pair_loss_ppm',red,None,10,50,True)
    c.set(xlim=(9,51),ylim=(1e-4,3e4),ylabel='至少一个原子逃逸 (ppm)')
    c.annotate('20 μK  •  约 22 ppm',(20,22),xytext=(8,-18),textcoords='offset points',color=red,ha='left')
    c.axvspan(20,51,color=gray,alpha=.07)
    fig.text(.031,.048,'此图仅计径向平面运动。0 μK 包含零点运动。B 比较等待期间红外光开、关两种条件。C 采用能量判据，20 μK 以上仅供趋势参考。',fontsize=9.5,color=gray)
    fig.savefig(OUT/'planar'/'radial.png',dpi=148)

if __name__=='__main__':
    main()