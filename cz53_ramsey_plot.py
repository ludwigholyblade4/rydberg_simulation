"""Compare the two measured Ramsey endpoints at a fixed temperature."""
from cz53_ramsey import DEST, TEMPS, RAMSEY, NAMES, infer, c, np
from cz53_lab_plot import (plt,txt,line,background,Patch,INK,GREEN,MUTED,
                           COLORS,PALETTE,CHANS,RULE)
TITLES=['一级 TO 拟合  ·  20 ns 边沿','60 ns  ·  标称间距优化','60 ns  ·  沿用热分布优化']
SHORT=['TO 拟合','60 ns 标称','60 ns 热分布']
SOURCES={'ramsey':'Ramsey 共模','axial':'轴向位置','recapture':'重捕获修正','rydberg':'53S 衰减',
         'intermediate':'6P 散射','doppler':'径向多普勒','xy':'径向位置','control':'波形残差'}
def rows(tab,temp):
    return [row for row in c.read(DEST/(tab+'.csv')) if int(row['T_uK'])==temp]
def key(r):
    return r['name'],float(r['T2_reference_us'])
def val_range(vals,decimals=0,comma=True):
    fmt=(',' if comma else '')+'.'+str(decimals)+'f'
    lo,hi=[format(x,fmt) for x in (min(vals),max(vals))]
    return lo if lo==hi else lo+'–'+hi
def header(f,T,geo):
    txt(f,.043,.958,r'$^{87}\mathrm{Rb}\;\;53S_{1/2}$   双比特 CZ 门误差预算    /    2.20 μm',20,INK,True)
    txt(f,.956,.958,f'两颗原子径向、轴向同温     {T} μK',16,GREEN,True,'right')
    background(f,.04,.750,.92,.168,'#eff5f7')
    sections=[
        ('光镊    SLM  /  AOD',[f'径向、轴向温度均为 {T} μK','波长   850 / 852 nm，束腰 1 μm',
        '阱深 U₀/h    4.66 / 2.30 MHz',
        f'轴向 σ   {float(geo["sz_SLM_um"]):.3f} / {float(geo["sz_AOD_um"]):.3f} μm']),
        ('间距与磁场',['磁场    10.8 G，平行原子连线','有效阻塞 V/h    269.50 MHz',
         f'门中点平均间距    {float(geo["mean_um"]):.3f} μm',f'间距 ≥ 3 μm    {100*float(geo["Pr_over_3"]):.2f}%  (TO)']),
        ('双光子激发    径向对打',['峰值 Ω/2π    4.194 MHz','420.3056 / 1014.7770 nm',
         '6P 红失谐 Δ/2π    (MHz)','−8745.5 / −8804.0 / −8890.2']),
        ('Ramsey 与寿命',['实测 T₂*    1.03 / 1.39 μs',
         f'共模 σ    {infer(1.03)*1e3:.1f} / {infer(1.39)*1e3:.1f} kHz',
         f'多普勒 σ    {float(geo["Doppler_SLM_kHz"]):.1f} / {float(geo["Doppler_AOD_kHz"]):.1f} kHz',
         '53S 寿命    73 μs  (295 K)'])]
    for i,(title,lines) in enumerate(sections):
        x=[.054,.286,.507,.748][i]
        if i:line(f,x-.014,.766,x-.014,.902)
        txt(f,x,.893,title,11.4,GREEN,True)
        for j,s in enumerate(lines):txt(f,x,.859-.029*j,s,10.4)

def summary(f,b):
    xs=[.054,.333,.447,.595,.75,.886]
    for i,(x,lab) in enumerate(zip(xs,['控制波形','门长','每比特 Z 补偿','门内保真度','重捕获失败','总保真度'])):
        txt(f,x,.724,lab,10.4,MUTED,True,'center' if i else 'left')
    line(f,.04,.707,.96,.707)
    for i,(n,color) in enumerate(zip(NAMES,COLORS)):
        y=.686-.034*i
        if i==1:background(f,.04,y-.016,.92,.032,'#f5f8fa')
        background(f,.054,y-.005,.011,.011,color)
        txt(f,.074,y,TITLES[i],10.9,color,True)
        a=b[n,RAMSEY[0]]
        def pct(k):
            return val_range([float(b[n,t][k]) for t in RAMSEY],3)+'%'
        loss=float(a['recapture_ppm'])
        values=[f"{float(a['duration_ns']):.1f} ns",f"{float(a['virtual_z_rad']):+.4f} rad",
                pct('F_internal_pct'),f'{loss*.0001:.4f}%' if loss>=1 else f'{loss:.3f} ppm',pct('F_pct')]
        for j,(x,v) in enumerate(zip(xs[1:],values)):
            txt(f,x,y,v,11,color if j==4 else INK,j==4,'center')
    line(f,.04,.597,.96,.597)

def physical(f,T):
    src={(*key(r),r['source']):float(r['error_ppm']) for r in rows('budget',T)}
    keys=sorted(SOURCES,key=lambda k:-np.mean([src['TO',t,k] for t in RAMSEY]))
    vals=np.array([[[src[n,t,k] for t in RAMSEY] for k in keys] for n in NAMES])
    lo,hi=vals.min(axis=2),vals.max(axis=2)
    txt(f,.044,.560,'各物理来源对平均不保真度的贡献   (ppm)',13,INK,True)
    a=f.add_axes([.138,.138,.356,.394])
    peak=hi.max()
    for i,color in enumerate(COLORS):
        y=np.arange(len(keys))+(i-1)*.254
        a.barh(y,lo[i],height=.214,color=color)
        a.barh(y,hi[i]-lo[i],left=lo[i],height=.214,color=color,alpha=.30)
        for k,yy in enumerate(y):
            v=hi[i,k]
            a.text(max(0,v)+.013*peak,yy,val_range(vals[i,k],0 if abs(v)>100 else 1 if abs(v)>1 else 2),
                   va='center',fontsize=9,c=color)
    a.set_yticks(range(len(keys)),[SOURCES[k] for k in keys],fontsize=10.6)
    a.set_ylim(len(keys)-.51,-.54)
    step=3000 if peak>10000 else 2000
    a.set_xlim(-.004*peak,1.32*peak)
    ticks=np.arange(0,1.23*peak,step)
    a.set_xticks(ticks,[f'{x:,.0f}' for x in ticks],fontsize=10)
    a.grid(axis='x',color=RULE)
    txt(f,.044,.096,'深色为两端点中的较小值，浅色延伸到较大值。',9.7,MUTED)

def types(f,b):
    txt(f,.554,.560,'错误类型占平均不保真度的比例   (%)',13,INK,True)
    ax=f.add_axes([.663,.348,.294,.184])
    order=[(n,t) for n in NAMES for t in RAMSEY]
    y=np.array([0,1,2.6,3.6,5.2,6.2])
    ax.set_xlim(0,100)
    ax.set_ylim(6.8,-.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for i,(n,t) in enumerate(order):
        ax.text(-1.6,y[i],f'{t:.2f} μs',fontsize=8.6,c=MUTED,va='center',ha='right',clip_on=False)
    for j,label in enumerate(SHORT):
        ax.text(-16.1,2.6*j+.5,label,fontsize=9.1,c=COLORS[j],va='center',ha='right',weight='bold',clip_on=False)
    left=np.zeros(6)
    for k,co in zip(['loss_ppm','leakage_ppm','Pauli_Haar_ppm'],PALETTE):
        vals=np.array([100*float(b[i][k])/float(b[i]['error_ppm']) for i in order])
        ax.barh(y,vals,left=left,color=co,height=.83)
        for j,v in enumerate(vals):
            ax.text(left[j]+v/2,y[j],f'{v:.1f}',ha='center',va='center',
                fontsize=9.6 if v>8 else 6.5,color=INK if co==PALETTE[1] else 'white')
        left+=vals
    assert np.allclose(left,100)
    ax.legend(handles=[Patch(facecolor=co,label=l) for co,l in zip(PALETTE,CHANS)],
              loc='upper center',bbox_to_anchor=(.40,.04),ncol=3,fontsize=9.5,handlelength=1.25)

def pauli(f,T,b):
    pp={key(r):r for r in rows('pauli_ppm',T)}
    txt(f,.554,.279,'非恒等 Pauli 的每门概率   (ppm)',13,INK,True)
    xs=[.673,.786,.901]
    for x,color,lab in zip(xs,COLORS,SHORT):txt(f,x,.242,lab,10,color,True,'center')
    line(f,.553,.227,.957,.227)
    for j,(k,lab) in enumerate(zip(['ZI','IZ','ZZ','contains_XY_ppm'],['ZI','IZ','ZZ','含 X 或 Y'])):
        y=.209-.0318*j
        if j%2:background(f,.553,y-.015,.404,.030,'#f3f7fa')
        txt(f,.558,y,lab,10,MUTED)
        for x,n in zip(xs,NAMES):
            vals=[float((b if j==3 else pp)[n,t][k]) for t in RAMSEY]
            txt(f,x,y,val_range(vals,1) if j==3 else val_range(vals),10,INK,False,'center')
def draw(T):
    geo=next(r for r in rows('geometry',T) if r['name']=='TO')
    b={key(r):r for r in rows('summary',T)}
    f=plt.figure(figsize=(15,12.4))
    header(f,T,geo)
    summary(f,b)
    physical(f,T)
    types(f,b)
    pauli(f,T,b)
    line(f,.04,.077,.96,.077)
    txt(f,.044,.054,'区间对应实测 Ramsey 的两个端点。用搬运后 11.2 / 14.3 μK 估计并扣除参考多普勒方差，再单独计算当前温度的多普勒效应。红外 RIN、磁场抖动与相噪已合并。',9.8,MUTED)
    txt(f,.044,.030,'各温度沿用相同驱动和局域 Z。门内保真度统计能重捕获的运动样本，总保真度另计弹道逃逸。Pauli 对不保真度的贡献为其每门概率的 4/5。',9.8,MUTED)
    f.savefig(DEST/f'CZ_{T}uK.png',dpi=150)
    plt.close(f)
if __name__=='__main__':
    for T in TEMPS:draw(T)
