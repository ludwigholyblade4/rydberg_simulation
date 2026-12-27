"""Shared CZ working point, error budget and Pauli composition for 53S."""
import json
import cz108 as c
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D

INK='#16314a'
MUTED='#506578'
WAVES=['original','edge60']
LABELS=['Time-optimal','优化 60 ns']
COLORS=['#395e8f','#078378']
TYPES=['原子丢失','基态泄漏','Pauli 贡献']
PAL=['#335b7e','#d88748','#16877e']

def parameter_header(fig,cfg,calibration=None):
    # The single-photon Rabi frequencies live in the Hamiltonian setup.
    s=c.setting(r=cfg['site_um'])
    if not np.allclose([s.delta,s.f],[cfg['delta_MHz'],cfg['rabi_MHz']]):
        raise ValueError('Drive settings disagree with the simulated CZ parameters')
    ref=json.loads((c.OUT/'config.json').read_text(encoding='utf-8-sig'))
    trap=cfg['trap']
    blue,ir=cfg['drive_wavelength_nm']
    direction='径向' if cfg['excitation_axis']!=cfg['axis_tweezer'] else '轴向'
    groups=[
        ('原子与光镊',[
            f"径向 / 轴向温度   {cfg['T_radial_uK']:g} / {cfg['T_axial_uK']:g} μK",
            f"光镊波长   {trap['wavelength']*1e3:g} nm",
            f"束腰   {trap['waist']:g} μm",
            f"阱深  U₀/h = {trap['depth']:g} MHz"]),
        ('间距与磁场',[
            f"原子间距   {cfg['site_um']:g} μm",
            f"阻塞  V/h = {cfg['blockade_MHz']:.2f} MHz",
            f"磁场   {cfg['B_G']:g} G，平行原子连线",
            f"磁场抖动   {cfg['B_RMS_mG']:g} mG RMS"]),
        (f'里德堡激发 · {direction}对打',[
            f"双光子峰值  Ω/2π = {cfg['rabi_MHz']:.3f} MHz",
            f"6P 失谐  |Δ|/2π = {abs(cfg['delta_MHz'])/1e3:g} GHz",
            f"{blue:g} nm  Ω/2π = {s.blue:g} MHz",
            f"{ir:g} nm  Ω/2π = {s.ir:g} MHz"]),
        ('噪声与寿命',[
            f"红外功率抖动   {cfg['IR_power_rms']:.1%} RMS",
            f"多普勒展宽  σ = {cfg['sigmaD_kHz']:.2f} kHz",
            f"每束光相噪   {cfg['phase_rms_mrad']:.2f} mrad RMS",
            f"53S 寿命   {cfg['tau_room_us']:.2f} μs ({cfg['room_K']:g} K)"])]
    fig.text(.048,.946,rf"$^{{87}}\mathrm{{Rb}}\;53S_{{1/2}}$  双比特 CZ 门误差预算   /   {cfg['site_um']:g} μm",
             fontsize=19,weight='bold',va='center')
    note=("两种波形分别校准局域 Z 补偿" if cfg['site_um']==ref['site_um']
          else f"沿用 {ref['site_um']:g} μm 时的驱动和局域 Z 补偿")
    fig.text(.955,.946,calibration or note,color=MUTED,va='center',ha='right')
    fig.add_artist(Rectangle((.044,.693),.914,.207,transform=fig.transFigure,
                             facecolor='#f0f5f8',edgecolor='none',zorder=-1))
    for i,((title,lines),x) in enumerate(zip(groups,[.058,.280,.506,.744])):
        if i:
            fig.add_artist(Line2D([x-.016]*2,[.711,.882],transform=fig.transFigure,
                                  lw=.85,color='#cedce5'))
        fig.text(x,.866,title,fontsize=11.5,color='#096e69',weight='bold',va='center')
        for j,line in enumerate(lines):
            fig.text(x,.826-.034*j,line,fontsize=10.4,va='center')

@matplotlib.rc_context()
def plot_budget(directory,filename,*,waves=WAVES,calibration=None):
    if c.LEVEL!=53:
        raise ValueError('53S plots require CZ108_LEVEL=53')
    plt.rcdefaults()
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,
       'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
       'text.color':INK,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
       'axes.unicode_minus':False,'axes.titlecolor':INK,'axes.titleweight':'bold','axes.titlelocation':'left',
       'axes.titlepad':14,'axes.titlesize':13,'axes.axisbelow':True,
       'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False})
    summ={r['name']:r for r in c.read(directory/'summary.csv')}
    src={(r['name'],r['source']):float(r['error_ppm']) for r in c.read(directory/'budget.csv')}
    pauli={r['name']:r for r in c.read(directory/'pauli_ppm.csv')}
    cfg=json.loads((directory/'config.json').read_text(encoding='utf-8-sig'))
    if 'duration_ns' not in summ[waves[0]]:
        for row in c.read(directory/'design.csv'):
            if row['name'] in waves:
                summ[row['name']]['duration_ns']=row['duration_ns']
    types={}
    for name in waves:
        row=summ[name]
        if not np.isclose(float(row.get('D_um',c.D)),cfg['site_um']):
            raise ValueError('Summary and configuration refer to different atom separations')
        total=float(row['error_ppm'])
        # Normalize the infidelity contributions, including the 4/5 Pauli factor.
        for key,col in zip(['loss','leakage','Pauli'],['loss_ppm','leakage_ppm','Pauli_Haar_ppm']):
            types[name,key]=100*float(row[col])/total
        if not np.isclose(sum(types[name,k] for k in ('loss','leakage','Pauli')),100):
            raise ValueError(f'{name}: inconsistent infidelity contributions')
    fig=plt.figure(figsize=(13.5,10))
    parameter_header(fig,cfg,calibration)
    handles=[]
    for key,lab,co in zip(waves,LABELS,COLORS):
        row=summ[key]
        phase=f"    Z 补偿 {-float(row['z_rad']):+.5f} rad" if calibration else ''
        label=f"{lab}    门长 {float(row['duration_ns']):.2f} ns{phase}    保真度 {float(row['F_pct']):.4f}%"
        handles.append(Patch(facecolor=co,label=label))
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.648),ncol=2,
               fontsize=10.7 if calibration else 11.5,columnspacing=3)
    a=fig.add_axes([.138,.131,.355,.437])
    b=fig.add_axes([.627,.438,.33,.132])
    g=fig.add_axes([.627,.131,.33,.191])
    a.set_title('各物理来源对不保真度的贡献')
    keys=[('波形残差¹',['control']),('红外光强',['ir_static']),('53S 衰减',['rydberg']),
          ('6P 散射',['intermediate']),('轴向位置',['axial']),('径向多普勒',['doppler']),
          ('两束光相噪',['phase420','phase1013']),('径向位置',['xy']),('磁场抖动',['field'])]
    for n,(name,co) in enumerate(zip(waves,COLORS)):
        y=np.arange(len(keys))+(n-.5)*.338
        v=[sum(src[name,k] for k in kk) for _,kk in keys]
        a.barh(y,v,height=.29,color=co)
        for pos,x in zip(y,v):
            a.text(max(x,0)+35,pos,f'{x:,.1f}' if abs(x)>=1 else f'{x:.2f}',va='center',c=co,fontsize=9.2)
    a.set_yticks(range(len(keys)),[label for label,_ in keys])
    a.set_xlim(-40,3550)
    a.set_xticks(np.arange(0,3501,1000))
    a.set_ylim(len(keys)-.45,-.59)
    a.grid(axis='x',color='#e1e8ee')
    a.set_xlabel('平均不保真度  (ppm)',labelpad=6)
    b.set_title('错误类型占平均不保真度的比例')
    b.set_xlim(0,100)
    b.set_ylim(1.5,-.5)
    b.set_yticks([0,1],LABELS)
    b.set_xticks([])
    left=np.zeros(2)
    for key,color in zip(['loss','leakage','Pauli'],PAL):
        v=np.array([types[name,key] for name in waves])
        b.barh([0,1],v,left=left,color=color,height=.68)
        for i in (0,1):
            b.text(left[i]+.5*v[i],i,f'{v[i]:.1f}%',color='white',va='center',ha='center',weight='bold',fontsize=10)
        left+=v
    b.legend(handles=[Patch(facecolor=col,label=key) for col,key in zip(PAL,TYPES)],loc='center',
             bbox_to_anchor=(.5,-.16),ncol=3,handlelength=1.25,columnspacing=1.3,fontsize=10)
    g.set_title('非恒等 Pauli 的每门概率')
    for n,(name,co) in enumerate(zip(waves,COLORS)):
        v=[float(pauli[name][k]) for k in ['ZI','IZ','ZZ']]+[float(summ[name]['contains_XY_ppm'])]
        xx=np.arange(4)+(n-.5)*.385
        g.bar(xx,v,width=.35,color=co)
        for i,x in zip(xx,v): g.text(i,x+25,f'{x:.0f}',ha='center',color=co,fontsize=9.8)
    g.set_xticks(np.arange(4),['ZI','IZ','ZZ','含 X 或 Y'])
    g.set_ylim(0,1.23*max(bar.get_height() for bar in g.patches))
    g.grid(axis='y',color='#e1e8ee')
    g.set_ylabel('概率  (ppm)')
    fig.text(.05,.053,'¹ 波形残差包含门末 6P 弛豫。误差来源按顺序取增量，重捕获修正小于 0.01 ppm。',color=MUTED,fontsize=10)
    fig.text(.05,.026,'右上图的 Pauli 贡献为非恒等 Pauli 总概率乘以 4/5，右下图为未乘系数的概率。',color=MUTED,fontsize=10)
    fig.savefig(directory/filename,dpi=150)
    plt.close(fig)

if __name__=='__main__':
    plot_budget(c.OUT,'error_budget.png')
