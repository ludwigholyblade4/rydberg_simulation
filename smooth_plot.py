"""Compare the 53S smooth CZ controls with the calibrated 60 ns cosine control."""
from smooth_results import c,OUT,np,distribution,duration,data
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import CubicSpline

COLORS=['#657283','#007e78','#3765a8','#cb5c26']
LABELS=['60 ns 边沿 · 237 MHz','平滑幅度 · 237 MHz','平滑幅度 · 379 MHz','平滑幅度 · 485 MHz']
TOP=['edge60','cap25','ref25','high25']
BOT=['edge20um','cap20','ref20','high20']
DARK='#152e44'

def style():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
        'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.left':False,'axes.spines.bottom':False,
        'text.color':DARK,'axes.labelcolor':DARK,'xtick.color':'#485e71','ytick.color':'#485e71',
        'axes.unicode_minus':False,'axes.titlecolor':DARK,'axes.titleweight':'bold',
        'axes.titlelocation':'left','axes.titlepad':11,'axes.titlesize':13,'axes.axisbelow':True,
        'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'savefig.dpi':165})
def series(rows,col):
    return np.array([float(k[col]) for k in rows])
def trajectories():
    fig,axes=plt.subplots(2,2,figsize=(13,8.4))
    fig.subplots_adjust(left=.075,right=.97,top=.793,bottom=.107,hspace=.55,wspace=.18)
    fig.text(.048,.935,'53S  双比特 CZ 门  /  驱动与含时演化',fontsize=19,weight='bold')
    fig.text(.049,.886,'标称间距 2.5 μm    ·    10.8 G    ·    图例标出 420 nm 单光子峰值    ·    1013 nm 固定为 303 MHz',fontsize=11,color='#526678')
    for name,color,label in zip(TOP,COLORS,LABELS):
        base=c.OUT if name=='edge60' else OUT
        w=c.read(base/f'{name}_waveform.csv')
        p=c.read(base/f'{name}_path.csv')
        t=series(w,'t_mid_ns')
        tp=series(p,'t_ns')
        rate=series(w,'phase_rate_MHz' if name=='edge60' else 'total_rate_MHz')
        freq=series(w,'Omega_over_2pi_MHz' if name=='edge60' else 'two_photon_MHz')
        kw=dict(c=color,lw=2.05,ls='--' if name=='edge60' else '-')
        axes[0,0].plot(t,freq,label=label,**kw)
        axes[0,1].plot(t,rate,**kw)
        axes[1,0].plot(tp,series(p,'N_R'),**kw)
        axes[1,1].plot(tp,series(p,'N_6P')*1e4,**kw)
    for ax,title in zip(axes.ravel(),['双光子拉比频率  Ω / 2π  (MHz)','含载频修正的相位变化率  (MHz)',
            '每对原子的平均 53S 激发数','每对原子的平均 6P 激发数  (×10⁻⁴)']):
        ax.set_title(title)
        ax.grid(axis='y',color='#dfe8ed')
        ax.set_xlim(0,430)
        ax.set_xlabel('时间  (ns)')
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if ax!=axes[0,1]: ax.set_ylim(bottom=0.)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.847),ncol=4)
    fig.text(.05,.021,'下排为四个计算基输入等权平均的相干演化。每条曲线止于对应门时长，门误差另计耗散与噪声。',color='#536b7c',fontsize=10)
    fig.savefig(OUT/'trajectories.png')
    plt.close(fig)

def budget():
    fig=plt.figure(figsize=(13.6,8.3))
    fig.text(.044,.933,'53S  双比特 CZ 门  /  功率与间距的影响',fontsize=19,weight='bold')
    fig.text(.046,.883,'各工作点独立校准，均纳入三维热运动与耗散。条末为平均门保真度，数值包含原子丢失。',color='#526678')
    a=fig.add_axes([.164,.15,.44,.615])
    rows={k:{} for k in TOP+BOT}
    for base in (c.OUT,OUT):
        for q in c.read(base/'budget.csv'):
            name=q['name']
            if name in rows: rows[name][q['source']]=float(q['error_ppm'])
    groups=[('门残差与 6P',['control','intermediate'],'#6889b3'),
            ('53S 衰减',['rydberg'],'#345576'),
            ('径向位置',['xy'],'#efb06c'),('轴向位置',['axial'],'#d87034'),
            ('多普勒',['doppler'],'#62bcbc'),('红外强度',['ir_static'],'#137976'),
            ('磁场、相噪及其他',['field','phase420','phase1013','recapture'],'#9d90b0')]
    y=np.r_[np.arange(4),np.arange(5.1,9.1,1)]
    for k,h in zip(TOP+BOT,y):
        left=0.
        for _,keys,color in groups:
            v=sum(rows[k][key] for key in keys)
            a.barh(h,v,left=left,color=color,height=.65)
            left+=v
        a.text(left+100,h,f'{100-left/1e4:.3f}%',va='center',fontsize=10,weight='bold')
    a.set_ylim(8.7,-1.02)
    a.set_xlim(0,10500)
    a.set_yticks(y,['60 ns 边沿','平滑 237 MHz','平滑 379 MHz','平滑 485 MHz']*2)
    a.grid(axis='x',color='#e1e9ed')
    a.set_xlabel('每次 CZ 门的不保真度  (ppm)',labelpad=9)
    for h,d in [(-.79,'2.5 μm'),(4.31,'2.0 μm')]:
        a.text(-.20,h,d,transform=a.get_yaxis_transform(),weight='bold',fontsize=13)
    fig.legend(handles=[Patch(facecolor=clr,label=lab) for lab,_,clr in groups],loc='center',
               bbox_to_anchor=(.493,.823),ncol=7,fontsize=10,columnspacing=1.55,handlelength=1.3)
    for i,keys in enumerate([TOP,BOT]):
        d=2.5-.5*i
        ax=fig.add_axes([.69,.53-i*.38,.273,.228])
        for name,color in zip(keys,COLORS):
            if name=='edge60':
                raw=c.read(c.OUT/'edge60_quiet.csv')
                x,v=series(raw,'r_um'),series(raw,'infidelity')
            else:
                x,q=data(name,'quiet')
                v=q[:,0]
            xx=np.linspace(1.7,3.58,1100)
            ax.semilogy(xx,CubicSpline(x,v)(xx)*1e-4,color=color,lw=1.7,ls='--' if name=='edge60' else '-')
        ax.set_title(f'{d:.1f} μm 校准  ·  固定距离下的误差 (%)',fontsize=11)
        ax.set_xlim(1.7,3.58)
        ax.set_ylim(.09,64)
        ax.set_xticks([1.8,2.2,2.6,3.,3.4])
        ax.set_yticks([.1,1,10],['0.1','1','10'])
        ax.minorticks_off()
        ax.grid(axis='y',color='#e1e9ed')
        r,_,pdf=distribution(d,duration(keys[1]))
        shade=ax.twinx()
        shade.fill_between(r,0,pdf,color='#7d8b96',alpha=.15,linewidth=0)
        shade.set_ylim(0,3.2)
        shade.set_yticks([])
        ax.axvline(d,ls=':',lw=1,c='#718095')
        if i: ax.set_xlabel('实际间距  R  (μm)',labelpad=9)
        else: ax.legend(['60 ns','237','379','485'],loc='center',bbox_to_anchor=(.47,-.30),ncol=4,
                      fontsize=9,handlelength=1.35,columnspacing=1.25)
    fig.text(.046,.025,'右图包含固定间距下的波形残差和耗散。灰色阴影为热运动造成的距离分布，虚线标出标称间距。图例中的数字为蓝光峰值 (MHz)。',
        fontsize=10,color='#536b7c')
    fig.savefig(OUT/'comparison.png')
    plt.close(fig)

def plot():
    style()
    trajectories()
    budget()
