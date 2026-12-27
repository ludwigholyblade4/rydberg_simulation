"""Longitudinal field fidelity response and direct time-domain tests of the 8.5 G CZ.

All spectral kernels return ppm/mG^2, numerically equal to dimensionless loss/G^2.
Noise tones have specified RMS and enter with a uniformly distributed start phase.
"""
from magnetic_static import (OUT,B0,P,N,Z,setup,save,np,ProcessPoolExecutor,transition)
from bias_field import (split,clock,levels,RHFS,ZR,DIA,ROOT,S)
from eight import wave,single,unitary,target,BLOCK,TAU
import json
CODE=np.array([0,1,7,8])
EYE=np.eye(7)
FIELDS=['common','opposite','independent','tracked','common_leak','common_code']
TONES=np.array([0.,50.,1e3,1e5,1e6,2e6,3e6,4.60326923076923e6,5e6,6e6,7e6,10e6,15e6,20e6,24e6,30e6])


def pair(a,b):
    return (np.einsum('...ij,kl->...ikjl',a,EYE)+
            np.einsum('ij,...kl->...ikjl',EYE,b)).reshape(*a.shape[:-2],49,49)


def field_h(n):
    """Keep 53S basis fixed to allow non-adiabatic coupling of both mF=0 branches.
    5S follows the field adiabatically on this band (hyperfine splitting 6.8 GHz).
    """
    s=setup(B0)
    t,_,env,chirp=wave(s,P,n)
    a=single(s,env,chirp)
    d=.001
    dh=(single(setup(B0,d),env,chirp)-single(setup(B0,-d),env,chirp))/(2*d)
    # Undo the rotating 53S eigenbasis implicit in the static Bias model.
    dh[:,2:5,5:]=0.
    dh[:,5:,2:5]=0.
    dh[:,5,6]=dh[:,6,5]=-ZR*RHFS/(2*split(B0))
    lock=np.zeros((7,7))
    lock[5,5]=lock[6,6]=(transition(B0+d)-transition(B0-d))/(2*d)
    return t,a,dh,lock


def history(n):
    t,h,dh,lock=field_h(n)
    dt=t[1]
    u=np.eye(49,dtype=complex)
    out=np.empty((3,n,49,4),complex)
    for k,v in enumerate(dh):
        val,vec=np.linalg.eigh(pair(h[k],h[k])+S.blockade*BLOCK)
        diff=(val[:,None]-val[None,:])*dt
        deriv=pair(np.array([v,v,v-lock]),np.array([v,-v,v-lock]))
        # Exact time integral within each piecewise-constant interval.
        gen=(vec.T@deriv@vec)*(TAU*dt*np.sinc(diff)*np.exp(1j*np.pi*diff))
        frame=vec.T@u
        out[:,k]=frame.conj().T@(gen@frame[:,CODE])
        u=vec@(np.exp(-1j*TAU*dt*val)[:,None]*frame)
    return t,out


def parts(x):
    code=x[:,CODE,:]
    mag=np.sum(abs(code)**2,axis=(1,2))
    leak=(np.sum(abs(x)**2,axis=(1,2))-mag)/4
    inside=(mag-abs(code.trace(axis1=1,axis2=2))**2/4)/5
    return np.column_stack([leak+inside,leak,inside])


def response(hz,n=N):
    hz=np.asarray(hz)
    t,h=history(n)
    if np.any(hz<0) or np.any(hz>30e6):
        raise ValueError("Valid band is 0-30 MHz")
    data=[]
    for f in np.array_split(hz,1+len(hz)//512):
        ang=TAU*(f*1e-6)[:,None]*(t[1:]+t[:-1])/2
        phases=np.exp(1j*ang)*np.sinc((f*1e-6*t[1])[:,None])
        m=[]
        for field in h:
            def cost(y):
                return parts((y@field.reshape(n,-1)).reshape(-1,49,4))
            m.append(.5*(cost(phases)+cost(phases.conj())))
        com,diff,track=m
        data.append(np.column_stack([com[:,0],diff[:,0],(com[:,0]+diff[:,0])/2,
                                     track[:,0],com[:,1],com[:,2]]))
    return np.vstack(data)


def propagate(db_a,db_b,n=N,tracking=False):
    """Time-domain propagation with linear B response and common diamagnetic curvature."""
    t,h,dh,lock=field_h(n)
    def shift(db):
        x=np.broadcast_to(db,(n,))[:,None,None]*1e-3
        y=h+x*(dh-lock if tracking else dh)
        if not tracking:
            y[:,[5,6],[5,6]]+=DIA*x[:,:,0]**2
        return y
    a,b=shift(db_a),shift(db_b)
    w=np.eye(49,dtype=complex)[:,CODE]
    for i in range(0,n,64):
        j=slice(i,i+64)
        for g in unitary(pair(a[j],b[j])+S.blockade*BLOCK,t[1]):
            w=g@w
    sub=w[CODE]
    return (np.linalg.norm(sub)**2+abs(target(Z).conj()@np.diag(sub))**2)/20


def tone(job):
    f,phase,sgn,rms=job
    t=wave(setup(B0),P,N)[0]
    u=f*1e-6
    db=rms*np.sqrt(2)*np.cos(np.pi*u*(t[1:]+t[:-1])+phase)*np.sinc(u*t[1])
    return propagate(db,sgn*db)


def measured(path,mode='common'):
    """CSV columns Hz,SB_mG2_per_Hz. Input already calibrated at the atoms."""
    raw=np.genfromtxt(path,delimiter=',',encoding='utf-8-sig',names=True,dtype=float,ndmin=1)
    f,s=raw['Hz'],raw['SB_mG2_per_Hz']
    if (len(f)<2 or np.any(~np.isfinite(f+s)) or np.any(s<0) or np.any(np.diff(f)<=0)
        or f[0]<0 or f[-1]>30e6):
        raise ValueError('Need increasing frequencies in [0,30 MHz] and a nonnegative one-sided PSD')
    tab=np.genfromtxt(OUT/'response.csv',delimiter=',',encoding='utf-8-sig',names=True)
    # Linear interpolation between measured PSD points, no extrapolation.
    grid=np.unique(np.r_[f,tab['Hz'][(tab['Hz']>f[0])&(tab['Hz']<f[-1])]])
    spec=np.interp(grid,f,s)
    ker=np.interp(grid,tab['Hz'],tab[mode])
    return dict(mode=mode,rms_mG=np.sqrt(np.trapezoid(spec,grid)),
                magnetic_loss_ppm=np.trapezoid(spec*ker,grid))


def compute():
    OUT.mkdir(exist_ok=True)
    f=np.unique(np.r_[np.geomspace(1,3e7,701),np.linspace(0,30e6,3001),TONES])
    k=response(f)
    np.savetxt(OUT/'response.csv',np.column_stack((f,k)),delimiter=',',
               header='Hz,'+','.join(FIELDS),comments='')
    vals=k[np.searchsorted(f,TONES)]
    rows=[dict(Hz=hz,**dict(zip(FIELDS,v)),common_10mG_ppm=100*v[0])
          for hz,v in zip(TONES,vals)]
    save(OUT/'tones.csv',rows)
    checks=[(0.,1),(1e6,1),(4.60326923076923e6,1),(6e6,1),(10e6,1),(24e6,1),(0.,-1),(6e6,-1)]
    jobs=[(freq,phase,sgn,10.) for freq,sgn in checks for phase in np.arange(8)*np.pi/4]
    with ProcessPoolExecutor(6) as pool:
        fref=propagate(0.,0.)
        samples=np.array(list(pool.map(tone,jobs))).reshape(len(checks),-1)
    results=[]
    for (freq,sgn),values in zip(checks,samples):
        pred=100*k[np.searchsorted(f,freq),int(sgn==-1)]
        results.append(dict(Hz=freq,site_sign=sgn,rms_mG=10.,predicted_ppm=pred,
                            propagated_ppm=1e6*(fref-values.mean())))
    save(OUT/'tone_checks.csv',results)
    fine=response(TONES,N*2)
    top=np.argmax(k[:,0])
    info=dict(peak_Hz=f[top],peak_ppm_mG2=k[top,0],dc_ppm_mG2=k[0,0],
              worst_difference_ppm_10mG=max(abs(x['predicted_ppm']-x['propagated_ppm']) for x in results),
              max_double_steps_ppm_10mG=np.max(abs(vals[:,:3]-fine[:,:3]))*100)
    print(info)
    (OUT/'frequency_check.json').write_text(json.dumps(info,indent=2),encoding='utf8')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--psd',help='CSV columns Hz,SB_mG2_per_Hz (one sided)')
    parser.add_argument('--mode',choices=FIELDS[:4],default='common')
    args=parser.parse_args()
    if args.psd:
        print(json.dumps(measured(args.psd,args.mode),indent=2))
    else:
        compute()
