"""Plot the single-atom Ramsey timing, two endpoint decays and recapture."""
from ramsey53 import c, np, json, DEST, TIME, TP, sequence, TEMPS, RAMSEY
from cz53_lab_plot import (plt,txt,line,background,INK,MUTED,RULE,BLUE,GREEN,ORANGE,Line2D)
SITES=('SLM','AOD')
FIX='fixed_previous_width'
def read(T):
    d={}
    for row in c.read(DEST/'summary.csv'):
        if int(row['T_uK'])==T:
            d[row['site'],row['reference_T2_us'],row['scenario']]=row
    full=c.read(DEST/'curves.csv')
    ys={}
    for s in SITES:
        for v in RAMSEY:
            r=[x for x in full if x['key']==f'{s}_{T}' and x['reference_T2_us']==str(v) and x['scenario']==FIX]
            assert np.allclose([float(x['tau_us']) for x in r],TIME)
            ys[s,v]={k:np.array([float(x[k]) for x in r])
                     for k in ('raw','no_loss','common_only','survival')}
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
    ax.text(.5+TP,1.13,'全程常开    0.5% RMS',ha='center',fontsize=9.7,color=ORANGE)
    ax.text(.5+TP,.23,'关镊时间    τ + 156.8 ns',ha='center',fontsize=10,color=GREEN)
    ax.set(xlim=(t[0],t[-1]),ylim=(-.22,3.12))
    ax.set_axis_off()
    line(f,.569,.753,.569,.890)
    geo=[r for r in c.read(DEST/'geometry.csv') if float(r['temperature'])==T]
    sd=[float(next(r for r in geo if r['site']==s)['Doppler_free_kHz']) for s in SITES]
    entries=['420.3056 / 1014.7770 nm 径向对打    ·    10.8 G',
        'Ω/2π = 4.194 MHz    ·    π/2 脉冲 78.4 ns，边沿 20 ns',
        'SLM / AOD 阱深 4.66 / 2.30 MHz，束腰均为 1 μm',
        f'多普勒 σ = {sd[0]:.1f} / {sd[1]:.1f} kHz    ·    红外光移 σ = {cfg["IR_kHz"]:.2f} kHz',
        f'有效寿命 {cfg["effective_T1_us"]:.2f} μs    ·    共模 σ = 154–212 kHz']
    for i,v in enumerate(entries):txt(f,.59,.878-.028*i,v,10.5)
def graphs(f,T,d,y):
    a=f.add_axes([.089,.395,.408,.248])
    b=f.add_axes([.590,.395,.354,.248])
    txt(f,.047,.699,'沿用原共模背景的 Ramsey 对比度',13,INK,True)
    txt(f,.55,.699,'关镊引起的重捕获失败概率',13,INK,True)
    for i,v in enumerate(RAMSEY):
        color=[BLUE,GREEN][i]
        a.plot(TIME,y['SLM',v]['raw'],color=color,lw=2.35)
        a.plot(TIME,y['SLM',v]['common_only'],color=color,lw=1.8,ls=(0,(4,2)))
        for k,fill in [('raw_us',color),('common_only_us','white')]:
            a.plot(float(d['SLM',str(v),FIX][k]),1/np.e,'o',ms=5.2,color=color,mfc=fill,zorder=6)
    a.axhline(1/np.e,lw=1,ls=':',color=MUTED)
    a.text(3.18,1/np.e+.035,'1/e',fontsize=10,color=MUTED)
    a.set(xlim=(0,3.5),ylim=(-.01,1.04),xlabel='两脉冲之间的间隔 τ   (μs)')
    a.set_yticks(np.linspace(0,1,6))
    a.legend(handles=[Line2D([],[],color=co,lw=2.4,label=f'参考 {v} μs') for co,v in zip([BLUE,GREEN],RAMSEY)]
             +[Line2D([],[],color=MUTED,lw=1.8,ls=ls,label=lab)
             for ls,lab in [('-','SLM 含丢失'),('--','仅共模频噪')]],fontsize=9.6,loc='upper right')
    for site,color in zip(SITES,[BLUE,ORANGE]):
        p=100*(1-y[site,1.03]['survival'])
        b.plot(TIME,p,lw=2.25,label=site,color=color)
    b.set(xlim=(0,8),xlabel='两脉冲之间的间隔 τ   (μs)',ylabel='重捕获失败概率  (%)')
    b.set_ylim(0,{20:21,10:4,5:.12}[T])
    b.legend(loc='upper left',ncol=2,fontsize=10.2)
    b.axvspan(1.03,1.39,alpha=.08,color=BLUE)
    b.text(.055,.78,'浅色带为参考 T₂* 范围',transform=b.transAxes,fontsize=9.6,color=MUTED)
    for ax in (a,b):
        ax.grid(color=RULE,axis='y')
        ax.tick_params(labelsize=10)
def table(f,d):
    txt(f,.047,.302,'对比度降至 1/e 的时间    (μs)',13,INK,True)
    txt(f,.95,.300,'区间两端对应参考 T₂* = 1.03 / 1.39 μs',10.2,MUTED,False,'right')
    cols=[.116,.222,.329,.470,.610,.752,.895]
    for x,s in zip(cols,['共模背景','光镊','含丢失','不计重捕获损失','无损含多普勒','纯共模 · 双脉冲','纯共模 · 自由演化']):
        txt(f,x,.266,s,10.1,MUTED,True,'center')
    line(f,.044,.25,.956,.25)
    for i,(s,scenario) in enumerate([(s,sc) for sc in (FIX,'calibrated') for s in SITES]):
        y=.232-i*.032
        label='沿用上次' if scenario==FIX else '重新反推'
        if i%2:background(f,.044,y-.015,.912,.030,'#f3f7fa')
        def span(k):
            return '–'.join(f'{float(d[s,str(v),scenario][k]):.3f}' for v in RAMSEY)
        for j,(x,z) in enumerate(zip(cols,[label,s]+[span(k) for k in
                ('raw_us','no_escape_us','no_loss_us','common_only_us','common_ideal_us')])):
            color=BLUE if j==2 else GREEN if j in [5,6] else INK
            txt(f,x,y,z,10.6,color,j in [0,2,5,6],'center')
    line(f,.044,.117,.956,.117)
    v=[float(d[s,'','RIN_and_thermal_only']['raw_us']) for s in SITES]
    txt(f,.047,.093,f'对照计算    关闭额外共模背景，仅计红外抖动、运动与损失时，SLM / AOD 的 T₂* 为 {v[0]:.3f} / {v[1]:.3f} μs。仅红外频移对应约 53.4 μs。',10.2,INK,True)
    txt(f,.047,.065,'前两行保留上次共模背景，仅替换红外抖动。后两行在参考温度 11.2 / 14.3 μK 下，计入有限脉冲和丢失后重新反推。单原子测量无法确认噪声空间相关性。',9.9,MUTED)
    txt(f,.047,.040,'无损列去除弹道逃逸、辐射与散射。纯共模列还去除多普勒，分别给出实际脉冲间隔和理想瞬时脉冲下的结果。',9.9,MUTED)
def draw(T):
    cfg=json.loads((DEST/'parameters.json').read_text())
    d,y=read(T)
    f=plt.figure(figsize=(14,11.1))
    timing(f,T,cfg)
    graphs(f,T,d,y)
    table(f,d)
    f.savefig(DEST/f'Ramsey_{T}uK.png',dpi=155)
    plt.close(f)
if __name__=='__main__':
    for T in TEMPS:draw(T)
