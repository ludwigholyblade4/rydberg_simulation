"""Plot quantitative checks with different observables on separate axes."""
from history_phase import run, OUT, power, np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

f,s,noisy,d,loss,g,w = run()
ink,teal,red,blue,muted = '#173549','#008376','#be4a25','#3456a5','#536c80'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
                     'text.color':ink,'axes.labelcolor':ink,'xtick.color':muted,
                     'ytick.color':muted,'axes.edgecolor':'#adc2cd',
                     'axes.spines.right':False,'axes.spines.top':False})
fig,axes=plt.subplots(1,3,figsize=(13.6,4.75))
fig.subplots_adjust(left=.062, right=.98, bottom=.23, top=.75,wspace=.35)
fig.text(.029,.91,'光镊里德堡激发  |  相噪的影响取决于噪声谱与驱动响应的重叠',size=17,weight='bold')
for ax,t in zip(axes,['A   由图 7a 推算的双光子频噪','B   单原子第五个半周期对比度','C   420 nm 相噪对 CZ 的贡献']):
    ax.set_title(t,loc='left',fontsize=12,color=ink,pad=11,weight='bold')
    ax.grid(axis='y',alpha=.25)
a,b,c=axes
for y,co,lab in [(noisy,red,'提高反馈增益'),(s,blue,'通常增益'),(s*power(f),teal,'通常增益 + 理想滤波')]:
    a.loglog(f*1e-6,y,color=co,label=lab,lw=2)
a.set(xlim=(.03,4),ylim=(3,2e5),xlabel='偏移频率 (MHz)',ylabel='频噪谱密度 (Hz²/Hz)')
a.legend(loc='upper left',frameon=False,fontsize=9)
mc=np.genfromtxt(OUT/'monte_carlo.csv',delimiter=',',names=True,encoding='utf8',dtype=None)
for y,co,label,case in [(loss[:,2],teal,'加理想滤波','ideal_filter'),(loss[:,0],blue,'图谱按单边读','normal'),
                       (2*loss[:,0],red,'图谱按双边读','two_sided_convention')]:
    b.plot(d/1e6,1-y,color=co,lw=2,label=label)
    z=mc[mc['case']==case]
    b.scatter(z['drive_Hz']/1e6,z['P5_minus_P4'],s=26,c=co,edgecolors='white',lw=.7,zorder=5)
b.scatter([1],[.92],s=60,marker='x',color=ink,label='论文图 8b 约值',zorder=6)
b.set(xlim=(.25,3),ylim=(.84,1.01),xlabel='双光子拉比频率 (MHz)',ylabel='布居差')
b.legend(loc='lower right',ncol=2,columnspacing=.6,handlelength=1.35,frameon=False,fontsize=8.4)
for i,col in enumerate([blue,red]):
    y=np.array([np.trapezoid(w[i],g),np.trapezoid(w[i]*power(g),g)])
    c.semilogy([0,1],y,'o-',lw=2,c=col,label='图 '+str(i+1))
    for x,num in enumerate(y):
        c.annotate(f'{num:.3g}',(x,num),xytext=(0,9) if x==0 else (1,-18),textcoords='offset points',ha='center',color=col)
c.set(xlim=(-.35,1.35),ylim=(5e-5,100),ylabel='附加门误差 (ppm)')
c.set_xticks([0,1],['原始谱','理想腔滤波后'])
c.legend(frameon=False,loc='upper right',fontsize=9)
fig.text(.029,.075,'A、B 采用 Browaeys 组 2018 年图谱，B 的曲线为弱噪声计算，圆点为时域模拟。C 固定 1013 nm，采用本项目 358 ns 门。各图理想腔的功率透射全宽均为 500 kHz。',color=muted,size=9.3)
fig.savefig(OUT/'comparison.png',dpi=155)
