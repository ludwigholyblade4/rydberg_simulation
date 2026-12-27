"""Ramsey visibility vs residual longitudinal noise at the current 8.5 G CZ point.

Times in us. Fields in mG. The laser inputs follow bias_field.t2 (graph 2).
"""
from bias_field import (B0,S,ROOT,save,np,slope,transition,clock,weights,FREQ,SPEC,WR,
                        FB,BLUES,brentq,t2)
import argparse

OUT=ROOT/'stability'
K_ON=slope(B0)*1e-3                    # MHz per mG
K_OFF=(transition(B0+.001)-transition(B0-.001))/2
K_CLOCK=(clock(B0+.001)-clock(B0-.001))/2
W_IR=weights(FREQ,SPEC[3])
W_BLUE=weights(FB,BLUES[1])


def magnetic_time(sigma,k=K_ON):
    if sigma<0:
        raise ValueError('RMS must be nonnegative')
    return np.sqrt(2)/(2*np.pi*abs(k)*sigma) if sigma else np.inf


def background(t,light=True):
    """Negative log contrast with no additional magnetic noise."""
    a=np.pi*t*1e-6
    return ((t/S.t2)**2+t/(2*S.tau_r)+2*np.sin(a*FREQ)**2@(W_IR+WR if light else W_IR)
            +2*np.sin(a*FB)**2@W_BLUE)


def chi(t,sigma=0.,light=True,noise=None):
    # Stationary Gaussian magnetic PSD, optionally plus independent slow offsets.
    variance=sigma**2
    if noise is not None:
        freq,variance_bins=noise
        variance+=np.sinc(t*1e-6*freq)**2@variance_bins
    k=K_ON if light else K_OFF
    return background(t,light)+2*(np.pi*k*t)**2*variance


def first_crossing(sigma=0.,light=True,noise=None):
    if sigma<0:
        raise ValueError('RMS must be nonnegative')
    fn=lambda t:chi(t,sigma,light,noise)-1
    if noise is None:
        return brentq(fn,0,10)
    # Nonmonotonic visibility is possible for concentrated magnetic spectra.
    hi=first_crossing(sigma,light)+.005
    dt=.005
    for t in np.arange(dt,hi+dt,dt):
        if fn(t)>=0:
            return brentq(fn,t-dt,t)
    raise RuntimeError('No 1/e crossing found')


def read_psd(path):
    d=np.genfromtxt(path,delimiter=',',names=True,encoding='utf-8-sig',ndmin=1)
    hz,spec=d['Hz'],d['SB_mG2_per_Hz']
    if (len(hz)<2 or np.any(~np.isfinite(hz+spec)) or np.any(np.diff(hz)<=0)
        or np.any(spec<0) or hz[0]<0 or hz[-1]>30e6):
        raise ValueError('Require monotone frequency grid in 0-30 MHz and a nonnegative PSD')
    f=np.unique(np.r_[hz,np.linspace(hz[0],hz[-1],int(np.ceil((hz[-1]-hz[0])/1000))+1)])
    return f,weights(f,np.interp(f,hz,spec))


def threshold(target_us,light=True):
    if target_us<=0 or target_us>first_crossing(0,light)+1e-10:
        raise ValueError('Time outside achievable range')
    k=K_ON if light else K_OFF
    return np.sqrt(max(0,1-background(target_us,light))/2)/(np.pi*k*target_us)


def scan():
    OUT.mkdir(exist_ok=True)
    base=first_crossing()
    rows=[]
    for s in [0,1,2,3,3.665,5,5.76,8.5,10,15,20,25,30,40,50,75,100]:
        on,off=first_crossing(s),first_crossing(s,False)
        rows.append(dict(RMS_mG=s,sigma_kHz=K_ON*1000*s,magnetic_only_us=magnetic_time(s),
                        clock_magnetic_only_ms=magnetic_time(s,K_CLOCK)/1000,
                        IR_on_us=on,IR_off_us=off,shortening_pct=100*(1-on/base)))
    save(OUT/'ramsey.csv',rows)
    limits=[]
    for light in (True,False):
        v=first_crossing(0,light)
        for x in [.01,.05,.10,.25,.5]:
            limits.append(dict(IR_on=light,shortening_pct=100*x,T2star_us=v*(1-x),
                               RMS_mG=threshold(v*(1-x),light)))
    save(OUT/'ramsey_limits.csv',limits)
    data=[]
    for f in [0,50,1e3,1e4,5e4,1e5,2e5,5e5,1e6,5e6]:
        noise=np.array([f]),np.array([100.])
        data.append(dict(Hz=f,RMS_mG=10.,IR_on_us=first_crossing(noise=noise),
                         IR_off_us=first_crossing(light=False,noise=noise)))
    save(OUT/'ramsey_band.csv',data)
    print('5 us RMS limit (mG), IR on/off:',threshold(5),threshold(5,False))
    plot()


def plot():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    ink,blue,teal,orange,gray='#17344a','#2a57af','#00786a','#bd4c22','#516878'
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
       'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
       'axes.edgecolor':'#b7c8d3','axes.spines.top':False,'axes.spines.right':False})
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.85))
    fig.subplots_adjust(left=.072,right=.97,top=.755,bottom=.222,wspace=.245)
    fig.text(.035,.91,'8.5 G 偏置场下，慢磁噪对里德堡 Ramsey 相干时间的影响',fontsize=16,weight='bold')
    fig.text(.036,.845,'⁸⁷Rb    /    |1⟩ 与 53S 上支    /    5 μK    /    420 nm 图 2    /    T₂* 取对比度首次降到 1/e 的时间',color=gray)
    x=np.linspace(0,50,251)
    for light,col,lab in [(False,teal,'1013 nm 关'),(True,blue,'1013 nm 开')]:
        a.plot(x,[first_crossing(s,light) for s in x],color=col,lw=2.3,label=lab)
    a.set(xlim=(0,50),ylim=(2.25,7.3),xlabel='剩余纵向磁噪 RMS (mG)',ylabel='总 T₂* (μs)')
    a.axhline(5,ls=':',color=gray,lw=1.1)
    a.plot(threshold(5),5,'o',color=orange)
    a.annotate('16.1 mG',(threshold(5),5),xytext=(-5,-18),textcoords='offset points',ha='right',color=orange)
    a.legend(frameon=False,loc='upper right')
    t=np.linspace(0,12,601)
    for s,col in [(0,teal),(10,blue),(30,orange),(100,gray)]:
        t0=first_crossing(s)
        b.plot(t,np.exp([-chi(z,s) for z in t]),c=col,lw=2,label=f'{s} mG')
        b.plot(t0,1/np.e,'o',ms=5,color=col)
    b.axhline(1/np.e,color=gray,ls=':',lw=1.1)
    b.text(10.8,.398,'1/e',color=gray)
    b.set(xlim=(0,12),ylim=(0,1.03),xlabel='Ramsey 自由演化时间 (μs)',ylabel='归一化对比度')
    b.legend(frameon=False,loc='upper right',fontsize=9)
    for ax in (a,b):
        ax.grid(axis='y',alpha=.19)
    fig.text(.038,.053,'左图比较等待期间红外光开、关两种条件。右图保留红外光，圆点为 T₂*。两图均假设磁场在单次等待中恒定，轮次间呈高斯分布。',color=gray,fontsize=9)
    fig.savefig(OUT/'ramsey.png',dpi=145)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--psd',help='CSV with Hz,SB_mG2_per_Hz one-sided Gaussian magnetic noise')
    args=p.parse_args()
    if args.psd:
        noise=read_psd(args.psd)
        print(dict(RMS_mG=float(np.sqrt(noise[1].sum())),IR_on_us=first_crossing(noise=noise),
                   IR_off_us=first_crossing(light=False,noise=noise)))
    else:
        scan()
