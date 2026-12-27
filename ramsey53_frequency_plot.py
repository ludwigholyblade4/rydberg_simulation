"""Plot the uploaded phase trace, converted frequency noise and Ramsey comparison."""
from ramsey53_frequency import c, np, OUT, LOW_HZ, TEMPS, json, DEST
from cz53_lab_plot import plt,txt,line,background,INK,MUTED,RULE,BLUE,GREEN,ORANGE
from matplotlib.ticker import FixedLocator,NullLocator

def draw():
    spec=c.read(OUT/'spectrum.csv')
    bands=c.read(OUT/'bands.csv')
    rows={int(r['T_uK']):r for r in c.read(OUT/'summary.csv') if r['site']=='SLM'}
    cfg=json.loads((DEST/'parameters.json').read_text(encoding='utf8'))
    low=next(b for b in bands if float(b['to_Hz'])==LOW_HZ)
    freq,phase,rms=(np.array([float(r[k]) for r in spec]) for k in
                   ('f_Hz','phase_dB_per_Hz','cumulative_single_Hz'))
    f=plt.figure(figsize=(14,9.4))
    txt(f,.05,.945,r'$^{87}\mathrm{Rb}\;53S_{1/2}$    低频频率噪声与 Ramsey 相干时间',19.5,INK,True)
    txt(f,.95,.946,'SLM / AOD    0.22 mK',13,GREEN,True,'right')
    txt(f,.051,.887,f'原图 611154680.jpg    ·    1 Hz 至 20 MHz    ·    420 / 1014 nm 径向对打    ·    1014 nm 常开    ·    π/2 脉冲 {cfg["pulse_ns"]:.1f} ns    ·    每个温度下径向与轴向同温',10.7,MUTED)
    line(f,.05,.852,.95,.852)
    txt(f,.05,.81,'420 nm 相位噪声谱',13,INK,True)
    txt(f,.535,.81,'单束光从 1 Hz 积分至上限的频率抖动',13,INK,True)
    a=f.add_axes([.10,.545,.36,.218])
    b=f.add_axes([.585,.545,.36,.218])
    a.semilogx(freq,phase,color=BLUE,lw=1.4)
    a.set(ylim=(-130,-26),ylabel='相位噪声  (dB/Hz)',xlabel='偏移频率  (Hz)')
    a.text(.034,.08,'低频段   1 Hz 至 100 kHz',transform=a.transAxes,color=GREEN,fontsize=10,weight='bold')
    b.loglog(freq[1:],rms[1:],color=BLUE,lw=2.2)
    b.set(ylim=(.009,1.2e5),ylabel='频率抖动 RMS  (Hz)',xlabel='积分上限  (Hz)')
    for val in (1e3,1.e4,1.e5):
        v=float(next(r['cumulative_single_Hz'] for r in bands if float(r['to_Hz'])==val))
        b.plot(val,v,'o',color=ORANGE if val==LOW_HZ else GREEN,ms=5)
        b.annotate(f'{v:.3g} Hz',(val,v),(-6,10),textcoords='offset points',ha='right',
                   color=ORANGE if val==LOW_HZ else GREEN,weight='bold',fontsize=9.6)
    for ax in (a,b):
        ax.set_xlim(freq[0],freq[-1])
        ax.xaxis.set_major_locator(FixedLocator(10.**np.arange(8)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=9.6)
        ax.axvspan(1.,LOW_HZ,color='#e9f5f3',zorder=-4)
        ax.axvline(LOW_HZ,color=GREEN,lw=.95,ls='--')
        ax.grid(color=RULE,axis='y')
    txt(f,.051,.426,'对比度降至 1/e 的时间',13,INK,True)
    txt(f,.947,.426,'低频段单束 %.1f Hz    ·    两束独立同谱 %.1f Hz RMS'%(
        float(low['cumulative_single_Hz']),float(low['cumulative_both_Hz'])),11,GREEN,True,'right')
    background(f,.421,.226,.173,.168,'#fff3e8')
    cols=[.093,.215,.345,.507,.687,.866]
    names=['温度','含丢失 T₂*','扣除丢失 T₂*','去掉低频后的延长量','去掉全谱后的延长量','只去掉蓝光低频']
    for x,label in zip(cols,names):
        txt(f,x,.373,label,10.4,ORANGE if x==cols[3] else MUTED,True,'center')
    line(f,.05,.351,.95,.351)
    for i,T in enumerate(TEMPS):
        r=rows[T]
        labels=[f'{T} μK']+[f'{float(r[k]):.3f} μs' for k in ['full_us','conditional_us']]+[
                 f'+{float(r[k+"_minus_full_ps"]):.2f} ps' for k in ['without_low','no_spectrum','without_420_low']]
        for j,(x,label) in enumerate(zip(cols,labels)):
            txt(f,x,.327-i*.041,label,11.6,ORANGE if j==3 else BLUE if j==1 else INK,j in (0,1,3),'center')
    line(f,.05,.223,.95,.223)
    loss=float(low['cumulative_loss_1p2us_ppm'])
    txt(f,.051,.186,f'等待 1.2 μs 时，低频段使归一化对比度相对下降约 {loss:.3f} ppm。两种光镊在表中精度下结果一致。',10.9,INK,True)
    txt(f,.051,.144,'按单边相位功率谱换算 Sν(f) = f² Sφ(f)。1014 nm 暂用同形独立参考谱。频率噪声通过有限脉冲响应计入一次，未另加静态频噪。',10.1,MUTED)
    txt(f,.051,.106,'表中变化量相对于全谱结果。前两项同时移除两束光的相应频段，末项只移除 420 nm 的低频段。100 kHz 用于分段，未截断原谱。',10.1,MUTED)
    txt(f,.051,.068,'1 ps = 0.000001 μs。皮秒级差值为模型内的数值比较，精度受原图分辨率、谱定义和未测频段限制。',10.1,MUTED)
    f.savefig(OUT/'Ramsey_frequency.png',dpi=170)
    plt.close(f)
if __name__=='__main__':draw()
