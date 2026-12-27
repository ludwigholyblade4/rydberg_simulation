"""Single-atom Ramsey predictions from specified noise sources and thermal motion."""
from ramsey53 import c, np, json, DEST, TIME, TP, sequence, TEMPS, SITES
from cz53_lab_plot import plt,txt,line,background,INK,MUTED,RULE,BLUE,GREEN,ORANGE

def read(T):
    d={r['site']:r for r in c.read(DEST/'summary.csv') if int(r['T_uK'])==T}
    cases=c.read(DEST/'curves.csv')
    ys={}
    for site in SITES:
        rows=[x for x in cases if x['key']==f'{site}_{T}']
        assert np.allclose([float(x['tau_us']) for x in rows],TIME)
        ys[site]={k:np.array([float(x[k]) for x in rows]) for k in rows[0] if k!='key'}
    return d,ys

def timing(f,T,cfg):
    txt(f,.047,.955,r'$^{87}\mathrm{Rb}\;\;53S_{1/2}$    单原子 Ramsey 相干时间',20,INK,True)
    txt(f,.954,.955,f'径向与轴向同温    {T} μK',16,GREEN,True,'right')
    background(f,.044,.738,.912,.169,'#f0f5f7')
    ax=f.add_axes([.139,.751,.40,.148])
    t,b,trap=sequence(1.,np.linspace(-.12,1.2768,4001))
    for label,y,col,arr in [('420 nm',2.,BLUE,b),('1014 nm',1.,ORANGE,np.ones_like(t)),('光镊',0.,GREEN,trap)]:
        ax.text(-.16,y+.255,label,color=col,ha='right',va='center',fontsize=10.7,weight='bold')
        ax.plot(t,y+arr*.50,color=col,lw=2.1)
    for x in [0,TP,TP+1,2*TP+1]:
        ax.axvline(x,color='#bbced7',lw=.9,ls='--',zorder=-5)
    ax.text(TP/2,2.72,'π/2',ha='center',fontsize=10.5)
    ax.text(1+1.5*TP,2.72,'π/2',ha='center',fontsize=10.5)
    ax.annotate('',(1+TP,2.33),(TP,2.33),arrowprops={'arrowstyle':'<->','lw':1.15,'color':INK})
    ax.text(.5+TP,2.60,'自由演化 τ   (示例 1 μs)',ha='center',fontsize=10.2)
    ax.text(.5+TP,1.13,f'全程常开    {cfg["IR_RIN"]*100:g}% RMS',ha='center',fontsize=9.7,color=ORANGE)
    ax.text(.5+TP,.23,f'关镊时间    τ + {2*TP*1000:g} ns',ha='center',fontsize=10,color=GREEN)
    ax.set(xlim=(t[0],t[-1]),ylim=(-.22,3.12))
    ax.set_axis_off()
    line(f,.569,.753,.569,.890)
    depth=cfg['depth_mK']
    wl=[round(u['wavelength']*1000) for u in cfg['tweezers'].values()]
    det=' / '.join(f'{v:.1f}' for v in cfg['detunings_MHz'])
    entries=[f'SLM / AOD    {wl[0]} / {wl[1]} nm    ·    均为 {depth:g} mK，束腰 1 μm',
        f'径向对打    420.3056 / 1014.777 nm    ·    {cfg["field_G"]:g} G',
        f'Ω/2π = {cfg["peak_MHz"]:.3f} MHz    ·    π/2 脉冲 {cfg["pulse_ns"]:.1f} ns，边沿 20 ns',
        f'Δ/2π = {det} MHz',
        f'磁场抖动 {cfg["B_rms_mG"]:g} mG    ·    每束相噪 {cfg["phase_mrad_per_beam"]:.2f} mrad RMS',
        f'420 / 1014 nm 强度噪声    {100*cfg["blue_RIN"]:.2f}% / {100*cfg["IR_RIN"]:.2f}% RMS']
    for i,v in enumerate(entries):txt(f,.59,.885-.0246*i,v,10.2)

def graphs(f,T,d,y):
    a=f.add_axes([.088,.403,.407,.239])
    b=f.add_axes([.59,.403,.357,.239])
    txt(f,.047,.696,'归一化 Ramsey 对比度',13,INK,True)
    txt(f,.55,.696,'关镊后重捕获失败概率',13,INK,True)
    row=d['SLM']
    t=float(row['raw_us'])
    tc=float(row['conditional_us'])
    txt(f,.495,.695,f'扣除丢失后 T₂* = {tc:.3f} μs',11.9,ORANGE,True,'right')
    txt(f,.949,.695,'两种光镊曲线近乎重合',10,MUTED,False,'right')
    a.plot(TIME,y['SLM']['raw'],color=BLUE,lw=3.1,label=f'含丢失    {t:.3f} μs')
    a.plot(TIME,y['SLM']['conditional'],color=ORANGE,lw=1.8,ls=(0,(4,3)),label=f'扣除丢失    {tc:.3f} μs')
    a.plot(TIME,y['SLM']['thermal_only'],color=GREEN,lw=1.8,ls=(0,(4,2)),label='仅多普勒')
    a.axhline(1/np.e,lw=1,ls=':',color=MUTED)
    a.plot([t,t],[0,1/np.e],color=BLUE,lw=1,ls=':')
    a.plot(t,1/np.e,'o',ms=6,color=BLUE,zorder=6)
    a.plot(tc,1/np.e,'o',ms=9,mew=1.3,mfc='none',color=ORANGE,zorder=7)
    a.text(.15,1/np.e+.033,'1/e',fontsize=10,color=MUTED)
    a.set(ylim=(-.01,1.04))
    a.set_yticks(np.linspace(0,1,6))
    a.legend(fontsize=9.4,loc='lower left',bbox_to_anchor=(0.,0.),labelspacing=.35,borderpad=.1)
    for j,(site,col) in enumerate(zip(SITES,[BLUE,ORANGE])):
        p=100*(1-y[site]['survival'])
        b.plot(TIME,p,lw=3 if j==0 else 1.75,label=site,color=col,
               ls='-' if j==0 else (0,(4,3)))
    b.set_ylim(0,1.10*max(1.e-6,max(p)))
    b.set_ylabel('失败概率  (%)')
    b.legend(loc='upper left',ncol=2,fontsize=10.1)
    loss=float(row['loss_at_raw_T2_pct'])
    b.axvline(t,ymax=.66,lw=1,ls=':',color=MUTED)
    b.scatter([t],[loss],s=28,color=INK,zorder=5)
    b.text(.044,.76,f'τ = {t:.3f} μs 时约 {loss:.3g}%',transform=b.transAxes,fontsize=10,color=MUTED,
           bbox=dict(fc='white',ec='none',pad=1.))
    for ax in (a,b):
        ax.set(xlim=(0,TIME[-1]),xlabel='两脉冲之间的间隔 τ   (μs)')
        ax.grid(color=RULE,axis='y')
        ax.tick_params(labelsize=10)

def table(f,T,d,cfg):
    txt(f,.047,.311,'对比度降至 1/e 的时间    (μs)',13,INK,True)
    row=d['SLM']
    txt(f,.949,.310,f'多普勒 σ = {float(row["doppler_kHz"]):.2f} kHz    ·    有效寿命 {cfg["effective_T1_us"]:.2f} μs',10.5,MUTED,False,'right')
    cols=[.081,.184,.318,.453,.584,.717,.867]
    background(f,.253,.252,.13,.036,'#fff2e8')
    for x,s in zip(cols,['光镊','含丢失','扣除丢失','关闭逃逸','全部无损','仅多普勒','含损 T₂* 时重捕率']):
        txt(f,x,.271,s,10.25,ORANGE if s=='扣除丢失' else MUTED,True,'center')
    line(f,.044,.253,.956,.253)
    for i,s in enumerate(SITES):
        y=.231-i*.039
        if i:background(f,.044,y-.018,.912,.036,'#f1f6f8')
        row=d[s]
        vals=[s]+[f'{float(row[k]):.3f}' for k in ('raw_us','conditional_us','no_escape_us','no_loss_us','thermal_only_us')]
        vals.append(f'{100-float(row["loss_at_raw_T2_pct"]):.4f}%')
        for j,(x,z) in enumerate(zip(cols,vals)):
            txt(f,x,y,z,11,{1:BLUE,2:ORANGE}.get(j,INK),j<3,'center')
    line(f,.044,.171,.956,.171)
    shifts={r['scenario']:float(r['change_from_full_ns']) for r in c.read(DEST/'sensitivity.csv') if r['key']==f'SLM_{T}'}
    txt(f,.047,.141,'逐项关闭噪声对含损 T₂* 的影响',11.2,INK,True)
    for x,k,lab in zip([.288,.483,.65,.803],['without_1014_RIN','without_B','without_phase','without_420_RIN'],
                        ['红外强度','磁场抖动','相噪','蓝光强度']):
        val=shifts[k]
        diff=f'{val:+.2f} ns' if abs(val)>=.01 else '< 0.01 ns'
        txt(f,x,.141,lab+'   '+diff,10.2,GREEN,True)
    txt(f,.047,.104,'扣除丢失时，将每个等待时间的对比度除以对应的重捕率，再用 τ = 0 的值归一化。此时只统计重捕到的原子。',10,MUTED)
    txt(f,.047,.075,'关闭逃逸时，保留全部初始束缚原子。重捕获会筛选原子速度，因此两种处理的结果可以不同。全部无损还去掉衰变与散射。',10,MUTED)
    txt(f,.047,.046,'未加入从实测 T₂* 反推的共模频噪。磁场抖动和每束光的相噪谱（1 Hz 至 20 MHz）采用参考值，蓝光强度抖动采用环内读数。',10,MUTED)

def draw(T):
    cfg=json.loads((DEST/'parameters.json').read_text(encoding='utf8'))
    d,y=read(T)
    f=plt.figure(figsize=(14,11.1))
    timing(f,T,cfg)
    graphs(f,T,d,y)
    table(f,T,d,cfg)
    f.savefig(DEST/f'Ramsey_{T}uK.png',dpi=155)
    plt.close(f)

def comparison():
    cfg=json.loads((DEST/'parameters.json').read_text(encoding='utf8'))
    f=plt.figure(figsize=(12.8,7.65))
    txt(f,.051,.938,r'$^{87}\mathrm{Rb}\;53S_{1/2}$    单原子 Ramsey 温度扫描',19,INK,True)
    txt(f,.949,.938,'SLM 与 AOD 均为 0.22 mK',13,GREEN,True,'right')
    txt(f,.052,.875,'径向与轴向同温    ·    420 / 1014 nm 径向对打    ·    1014 nm 常开    ·    磁场 10.8 G    ·    Ω/2π = 4.194 MHz    ·    两次 π/2 脉冲各 78.4 ns',10.5,MUTED)
    line(f,.05,.837,.95,.837)
    a=f.add_axes([.084,.264,.362,.49])
    txt(f,.051,.794,'含丢失的归一化 Ramsey 对比度',12.3,INK,True)
    txt(f,.491,.794,'不同丢失处理下的 T₂*    (μs)',12.3,INK,True)
    txt(f,.95,.793,'SLM 与 AOD 结果近乎重合',9.8,MUTED,False,'right')
    cols=[.526,.612,.709,.807,.904]
    background(f,.661,.463,.096,.287,'#fff2e8')
    for x,name in zip(cols,['温度','含丢失','扣除丢失','关闭逃逸','全部无损']):
        txt(f,x,.719,name,10.6,ORANGE if name=='扣除丢失' else MUTED,True,'center')
    line(f,.49,.688,.95,.688)
    a.axhline(1/np.e,color=MUTED,ls=':',lw=1.05)
    a.text(.1,1/np.e+.026,'1/e',fontsize=10,color=MUTED)
    for j,(T,col) in enumerate(zip(TEMPS,[ORANGE,BLUE,GREEN])):
        d,y=read(T)
        r=d['SLM']
        t=float(r['raw_us'])
        a.plot(TIME,y['SLM']['raw'],lw=2.7,color=col,label=f'{T} μK   ·   σ = {float(r["doppler_kHz"]):.2f} kHz')
        a.plot([t,t],[0,1/np.e],lw=1.2,ls=':',color=col)
        a.plot(t,1/np.e,'o',color=col,ms=6.2)
        labels=[f'{T} μK']+[f'{float(r[k]):.3f}' for k in ('raw_us','conditional_us','no_escape_us','no_loss_us')]
        for i,(x,label) in enumerate(zip(cols,labels)):
            txt(f,x,.643-.075*j,label,11.9,col if i==0 else (ORANGE if i==2 else INK),i in (0,2),'center')
    a.set(xlim=(0,10),ylim=(-.008,1.025),xlabel='两脉冲之间的间隔 τ   (μs)')
    a.legend(loc='upper right',fontsize=9.6,labelspacing=.40,borderpad=.26)
    a.grid(color=RULE,axis='y')
    line(f,.49,.46,.95,.46)
    for j,(label,info) in enumerate([
        ('扣除丢失','按重捕率校正对比度，只统计重捕到的原子。'),
        ('关闭逃逸','保留所有初始束缚原子，仍计入衰变和散射。'),
        ('全部无损','在关闭逃逸的基础上，再去掉衰变和散射。')]):
        txt(f,.495,.408-j*.058,label,10.5,ORANGE if j==0 else INK,True)
        txt(f,.58,.408-j*.058,info,10.2,MUTED)
    txt(f,.494,.224,'T₂* 取归一化对比度首次降至 1/e 的时间。σ 为多普勒展宽。',10.,MUTED)
    background(f,.05,.039,.9,.115,'#f1f6f8')
    txt(f,.068,.115,f'强度抖动    420 nm 取 {cfg["blue_RIN"]*100:.2f}%    ·    1014 nm 取 {cfg["IR_RIN"]*100:.2f}%    ·    磁场抖动 {cfg["B_rms_mG"]:g} mG    ·    相噪 {cfg["phase_mrad_per_beam"]:.2f} mrad / 束    ·    有效寿命 {cfg["effective_T1_us"]:.2f} μs',10.3,INK,True)
    txt(f,.068,.072,'未加入从实测 T₂* 反推的频噪背景。蓝光强度抖动采用环内轮次间读数，磁场抖动和相噪采用参考值。',10.3,MUTED)
    f.savefig(DEST/'Ramsey_temperature.png',dpi=170)
    plt.close(f)

if __name__=='__main__':
    for T in TEMPS:draw(T)
    comparison()
