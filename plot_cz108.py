"""Draw the CZ waveform and the two complementary error decompositions."""
from cz108 import OUT,read,np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
ink='#183548'
blue='#345db1'
jade='#00816d'
gray='#51667b'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd6de',
    'xtick.major.size':0,'ytick.major.size':0,'axes.labelpad':6,'legend.frameon':False,
    'legend.fontsize':10,'axes.unicode_minus':False})

def draw():
    raw=read(OUT/'summary.csv')
    budget=read(OUT/'budget.csv')
    fig,axes=plt.subplots(2,2,figsize=(12.6,9.3),gridspec_kw={'height_ratios':[.83,1.14]})
    fig.subplots_adjust(left=.139,right=.958,top=.825,bottom=.123,wspace=.32,hspace=.49)
    a,b,c,d=axes.ravel()
    fig.text(.044,.94,'10.8 G 下的双比特 CZ 门',fontsize=20,weight='bold')
    fig.text(.045,.892,'2.5 μm 间距    /    径向与轴向均为 10 μK    /    300 K 环境    /    1 mG 磁噪    /    1013 nm 强度抖动 0.5% RMS',color=gray,fontsize=11)
    for ax,title in zip([a,b,c,d],['A    双光子拉比频率','B    余弦调制相位','C    误差来源','D    错误类型对不保真度的贡献']):
        ax.set_title(title,loc='left',pad=12,fontweight='bold',fontsize=12.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y' if ax in [a,b] else 'x',color='#e3ebf0',lw=.8)
    for ax in [a,b]:
        ax.set_xlabel('门内时间（ns）')
        ax.set_xlim(-5,345)
        ax.xaxis.set_major_locator(MultipleLocator(50))
    a.set(ylabel=r'$\Omega/(2\pi)$（MHz）',ylim=(-.12,5.0))
    b.set(ylabel='调制相位（rad）',ylim=(-.84,.84))
    handles=[]
    for i,(name,color,label) in enumerate([('original',blue,'原始方波'),('edge60',jade,'优化波形')]):
        wave=np.genfromtxt(OUT/(name+'_waveform.csv'),delimiter=',',encoding='utf-8-sig',names=True)
        t=wave['t_mid_ns']
        duration=t[-1]+.5*wave['dt_ns'][0]
        row=next(v for v in raw if v['name']==name)
        handles.append(Patch(color=color,label=f"{label}    {float(row['F_pct']):.3f}%"))
        a.plot(np.r_[0,0,t,duration,duration],np.r_[0,wave['Omega_over_2pi_MHz'][0],
                     wave['Omega_over_2pi_MHz'],wave['Omega_over_2pi_MHz'][-1],0],
               lw=2.25,color=color,ls='--' if i==0 else '-',zorder=3-i)
        b.plot(t,wave['cos_phase_rad'],lw=2.25,color=color,ls='--' if i==0 else '-')
        a.text(323 if i else 231,3.72 if i else .54,
               f'{duration:.1f} ns',color=color,ha='center',fontsize=9)
        sources={r['source']:float(r['error_ppm']) for r in budget if r['name']==name}
        keys=['control','axial','ir_static','rydberg','intermediate','doppler','xy','phase']
        sources['phase']=sources['phase420']+sources['phase1013']
        errs=[sources[k] for k in keys]
        types=[float(row[k]) for k in ['loss_ppm','leakage_ppm','Pauli_Haar_ppm']]
        for ax,values,labels in [(c,errs,['标称波形残差','轴向位置','1013 nm 强度','里德堡衰减','门内 6P 散射','径向多普勒','径向位置','双束相噪']),
                                  (d,types,['原子丢失','泄漏','Pauli'])]:
            y=np.arange(len(values))+(2*i-1)*.175
            ax.barh(y,values,height=.31,color=color)
            ax.set_yticks(range(len(values)),labels)
            for j,v in zip(y,values):
                ax.text(v+(50 if ax==c else 84),j, f'{v:.0f}' if v>=1 else f'{v:.1f}',
                        color=color,va='center',fontsize=8.8 if ax==c else 10)
    for ax,limit in [(c,3500),(d,6100)]:
        ax.invert_yaxis()
        ax.set_xlim(0,limit)
        ax.set_xlabel('平均门误差（ppm）')
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.958,.974),ncol=2,handlelength=1.1,fontsize=11)
    fig.text(.045,.041,'图 B 未叠加光移补偿。图 C 省略小于 0.3 ppm 的磁噪和重捕获项。图 D 的 Pauli 贡献为非恒等 Pauli 概率的 4/5。',color=gray,fontsize=10.5)
    fig.savefig(OUT/'comparison.png',dpi=148,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    draw()
    if OUT.name=='cz108':
        from cz53_budget_plot import plot_budget
        plot_budget(OUT,'error_budget.png')
