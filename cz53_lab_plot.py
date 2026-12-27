"""Render the lab-parameter CZ channel and time-dependent drive diagnostics."""
from cz53_lab_results import OUT,c,np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from matplotlib.ticker import MaxNLocator,StrMethodFormatter
INK='#182e41'
MUTED='#4c6478'
RULE='#d6e2e7'
BLUE='#2d558a'
GREEN='#008276'
ORANGE='#b35d26'
COLORS=[BLUE,ORANGE,GREEN]
NAMES=['TO','edge60','thermal60']
LABELS=['TO 拟合','60 ns 标称','60 ns 热分布']
TITLES=['一级 TO  ·  实光边沿 20 ns','60 ns  ·  标称间距优化','60 ns  ·  搬运后热分布优化']
CHANS=['原子丢失','基态泄漏','Pauli 贡献']
PALETTE=['#38597c','#e4a358','#158578']
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,
      'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
      'text.color':INK,'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':MUTED,
      'axes.unicode_minus':False,'axes.titlecolor':INK,'axes.titleweight':'bold','axes.titlelocation':'left',
      'axes.titlepad':13,'axes.titlesize':13,'axes.axisbelow':True,
      'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False})
def read(name):
    return c.read(OUT/(name+'.csv'))
def get(name,key='name',stage=None):
    return {r[key]:r for r in read(name) if stage is None or r['stage']==stage}
def background(f,x,y,w,h,color):
    f.add_artist(Rectangle((x,y),w,h,transform=f.transFigure,facecolor=color,edgecolor='none',zorder=-2))
def line(f,x1,y1,x2,y2):
    f.add_artist(Line2D([x1,x2],[y1,y2],transform=f.transFigure,lw=.9,color=RULE))
def txt(f,x,y,label,size=11,color=INK,bold=False,ha='left'):
    f.text(x,y,label,fontsize=size,ha=ha,va='center',weight='bold' if bold else 'normal',color=color)
def header(f,stage,geo):
    cfg=json.loads((OUT/'config.json').read_text())
    t1,t2=cfg['T_radial_uK'][stage]
    state='搬运后  ·  两颗原子分别测温' if stage=='transfer' else '完整制备后  ·  假设两颗原子同温'
    txt(f,.043,.96,r'$^{87}\mathrm{Rb}\;\;53S_{1/2}$   双比特 CZ 门误差预算     /     2.20 μm',20,INK,True)
    txt(f,.96,.96,state,14,GREEN,True,'right')
    background(f,.04,.756,.92,.167,'#eff5f7')
    sections=[
        ('双光镊    SLM  /  AOD',[f'径向温度    {t1:.1f} / {t2:.1f} μK',
        '轴向均为 10 μK，束腰均为 1 μm','波长    850 / 852 nm','阱深 U₀/h    4.66 / 2.30 MHz']),
        ('间距与磁场',['标称间距    2.20 μm','有效阻塞 V/h    269.50 MHz',
        '磁场    10.8 G，平行原子连线',f'磁场抖动    {cfg["rms_mG"]:g} mG RMS']),
        ('双光子激发    径向对打',['峰值 Ω/2π    4.194 MHz','420.3056 / 1014.7770 nm',
        '6P 红失谐 Δ/2π    (MHz)','−8745.5 / −8804.0 / −8890.2']),
        ('噪声与寿命',['共模频噪    149.33 kHz RMS',f'多普勒 σ    {float(geo["sd1_kHz"]):.1f} / {float(geo["sd2_kHz"]):.1f} kHz',
        '红外 RIN    0.175% RMS','53S 寿命    73.0 μs  (295 K)'])]
    for i,(title,lines) in enumerate(sections):
        x=[.054,.285,.506,.751][i]
        if i: line(f,x-.015,.771,x-.015,.907)
        txt(f,x,.898,title,11.3,GREEN,True)
        for j,s in enumerate(lines): txt(f,x,.864-.029*j,s,10.5)
def budget(stage):
    s=get('summary',stage=stage)
    controls=get('calibrated_controls')
    source={(r['name'],r['source']):float(r['error_ppm']) for r in read('budget') if r['stage']==stage}
    pp=get('pauli_ppm',stage=stage)
    geom=get('geometry',stage=stage)
    limits={(r['name'],r['setting']):float(r['F_pct']) for r in read('sensitivity') if r['stage']==stage}
    f=plt.figure(figsize=(14.8,12.4))
    header(f,stage,geom['TO'])
    for x,label in zip([.054,.314,.421,.538,.652,.751,.907],['控制波形','门长','每比特 Z 补偿','门内保真度','重捕获失败','总保真度','按实测 T₂* 换算的总保真度']):
        txt(f,x,.731,label,10,MUTED,True,'left' if x==.054 else 'center')
    line(f,.04,.714,.96,.714)
    for i,(key,co) in enumerate(zip(NAMES,COLORS)):
        y=.694-.034*i
        if i==1:background(f,.04,y-.016,.92,.032,'#f5f8fa')
        background(f,.054,y-.005,.011,.011,co)
        txt(f,.074,y,TITLES[i],11,co,True)
        row=s[key]
        st=controls[key]
        data=[f"{float(st['duration_ns']):.1f} ns",f"{float(st['virtual_z_rad']):+.4f} rad",
              f"{float(row['F_internal_pct']):.3f}%",f"{float(row['recapture_ppm'])*1e-4:.3f}%",
              f"{float(row['F_pct']):.3f}%",f"{limits[key,'Ramsey_1.03']:.3f}% – {limits[key,'Ramsey_1.39']:.3f}%"]
        for j,(x,v) in enumerate(zip([.314,.421,.538,.652,.751,.907],data)):
            txt(f,x,y,v,11 if j!=5 else 10.2,co if j==4 else INK,j==4,'center')
    line(f,.04,.605,.96,.605)
    a=f.add_axes([.132,.117,.363,.427])
    b=f.add_axes([.627,.414,.333,.125])
    g=f.add_axes([.627,.117,.333,.186])
    a.set_title('各物理来源对平均不保真度的贡献   (ppm)')
    keys=[('共模频噪',['common']),('轴向位置',['axial']),('重捕获修正',['recapture']),
          ('53S 衰减',['rydberg']),('6P 散射',['intermediate']),('径向多普勒',['doppler']),
          ('红外功率',['ir_static']),('径向位置',['xy']),('波形残差',['control']),
          ('双束相噪',['phase420','phase1013']),('磁场抖动',['field'])]
    keys.sort(key=lambda t:-sum(source['TO',k] for k in t[1]))
    vals=np.array([[sum(source[name,k] for k in group) for label,group in keys] for name in NAMES])
    peak=vals.max()
    for i,co in enumerate(COLORS):
        y=np.arange(len(keys))+(i-1)*.255
        a.barh(y,vals[i],height=.215,color=co)
        for yy,v in zip(y,vals[i]):
            label=f'{v:,.0f}' if abs(v)>=100 else f'{v:.1f}' if abs(v)>1 else f'{v:.2f}'
            a.text(max(v,0)+.015*peak,yy,label,va='center',c=co,fontsize=8.3)
    a.set_yticks(range(len(keys)),[label for label,kk in keys])
    a.set_xlim(min(-.004*peak,vals.min()*1.03),peak*1.18)
    a.xaxis.set_major_locator(MaxNLocator(5))
    a.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.set_ylim(len(keys)-.5,-.55)
    a.grid(axis='x',color=RULE)
    b.set_title('错误类型占平均不保真度的比例')
    b.set_xlim(0,100)
    b.set_ylim(2.48,-.48)
    b.set_yticks(range(3),LABELS)
    b.set_xticks([])
    left=np.zeros(3)
    for k,co in zip(['loss_ppm','leakage_ppm','Pauli_Haar_ppm'],PALETTE):
        v=np.array([float(s[name][k])/float(s[name]['error_ppm'])*100 for name in NAMES])
        b.barh(range(3),v,left=left,color=co,height=.66)
        for j,n in enumerate(v):
            b.text(left[j]+n/2,j,f'{n:.1f}%',ha='center',va='center',
                   color=INK if co==PALETTE[1] else 'white',fontsize=9.7 if n>12 else 8.0 if n>7 else 6.2)
        left+=v
    assert np.allclose(left,100)
    b.legend(handles=[Patch(facecolor=co,label=lab) for co,lab in zip(PALETTE,CHANS)],loc='upper center',
             bbox_to_anchor=(.5,.03),ncol=3,handlelength=1.2,fontsize=10)
    g.set_title('非恒等 Pauli 的每门概率   (ppm)')
    vals=np.array([[float(pp[name][k]) for k in ['ZI','IZ','ZZ']]+[float(s[name]['contains_XY_ppm'])] for name in NAMES])
    cap=vals.max()
    for i,co in enumerate(COLORS):
        x=np.arange(4)+(i-1)*.275
        g.bar(x,vals[i],width=.249,color=co)
        for xx,y in zip(x,vals[i]):g.text(xx,y+cap*.035,f'{y:.0f}',fontsize=8.2,c=co,ha='center')
    g.set_ylim(0,cap*1.19)
    g.set_yticks([])
    g.set_xticks(range(4),['ZI','IZ','ZZ','含 X 或 Y'])
    g.axhline(0,color=RULE)
    line(f,.04,.081,.96,.081)
    txt(f,.044,.060,'门内保真度按能重捕获的运动样本统计，含黑体跃迁和门末里德堡损失。总保真度再计入弹道逃逸。Pauli 对平均不保真度的贡献为非恒等概率的 4/5。',10,MUTED)
    txt(f,.044,.035,'TO 按 310.4 ns 门长重新拟合，60 ns 为模拟方案。主列用文件的共模频噪，最右列用 T₂* = 1.03–1.39 μs 反推。每束光相噪沿用 11.67 mrad RMS。',10,MUTED)
    f.savefig(OUT/('comparison.png' if stage=='transfer' else 'prepared.png'),dpi=150)
    plt.close(f)

def evolution():
    f=plt.figure(figsize=(13.6,8))
    txt(f,.055,.945,r'$^{87}\mathrm{Rb}\;\;53S_{1/2}$   CZ 门驱动与含时演化',19,INK,True)
    txt(f,.94,.945,'2.20 μm     /     10.8 G     /     峰值 Ω/2π = 4.194 MHz',12,GREEN,True,'right')
    labels=['蓝光相对功率','双光子驱动相位变化率   (MHz)','平均 53S 激发原子数','平均 6P 激发原子数   (×10⁻³)']
    axes=[]
    for i,title in enumerate(labels):
        a=f.add_axes([.075+.48*(i%2),.54-.398*(i//2),.388,.245])
        a.set_title(title)
        a.set_xlim(0,360)
        a.set_xticks(np.arange(0,361,60))
        if i>1:a.set_xlabel('时间   (ns)')
        a.grid(color='#dfebed')
        axes.append(a)
    for j,(key,co) in enumerate(zip(NAMES,COLORS)):
        for i,(ax,k) in enumerate(zip(axes,['power','phase_rate_MHz','N_R','N_6P'])):
            r=read(key+('_waveform' if i<2 else '_path'))
            t=np.array([float(x['t_mid_ns' if i<2 else 't_ns']) for x in r])
            v=np.array([float(x[k]) for x in r])*(1000 if i==3 else 1)
            if i==3:
                v=np.convolve(v,np.ones(7)/7,mode='same')
            ax.plot(t,v,color=co,lw=2,ls=['-','-','--'][j],label=TITLES[j])
            if i!=1:ax.set_ylim(bottom=-max(v)*.035)
    f.legend(*axes[0].get_legend_handles_labels(),bbox_to_anchor=(.5,.876),loc='center',ncol=3)
    txt(f,.055,.036,'标称间距下的相干演化，对四个计算基输入等权平均。相位变化率含动态光移补偿。6P 曲线采用 7 点滑动平均，原始数据保存在各波形的 path.csv 中。',10,MUTED)
    f.savefig(OUT/'evolution.png',dpi=150)
    plt.close(f)
if __name__=='__main__':
    for stage in ['transfer','prepared']:budget(stage)
    evolution()
