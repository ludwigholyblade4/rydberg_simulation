"""Single-atom |1>-53S Ramsey including finite pulses, loss and technical detuning.
Units: us, MHz (not angular), um, uK. Contrast is the phase-scan peak-to-peak
return signal, normalized at tau=0. No arbitrary dark-time fringe carrier.
"""
from ramsey53_motion import *
from cz53_lab import T0,SHIFT_I,B,B_RMS
from functools import lru_cache
from scipy.interpolate import CubicSpline
from numpy.polynomial.polynomial import polyfit
from numpy.polynomial.hermite import hermgauss

def propagate_pulse(rho,E,s,det,eps,blue,n):
    # The same symmetric pulse is used for state preparation and readout.
    # Propagate the latter as an observable backwards. Ground-state decay
    # products outside the clock basis are dark, counted as recaptured.
    dt=TP/n
    t=(np.arange(n)+.5)*dt
    envelope=np.sqrt(intensity(np.minimum(t,TP-t)))
    rho=rho.copy()
    E=E.copy()
    def damp(tau):
        nonlocal rho,E
        f,tr=e.decay_map(s,tau)
        tr[:,3:]=np.array([[1.],[1.],[6.]])/8*(TR/T0)*(-np.expm1(-tau/s.tau_r))
        f=f[:7]
        jumps=rho[:,range(2,7),range(2,7)]@tr.T
        adjoint=(E[:,0,0,None]*tr[0]+E[:,1,1,None]*tr[1]+tr[2])
        rho*=np.outer(f,f)
        rho[:,0,0]+=jumps[:,0]
        rho[:,1,1]+=jumps[:,1]
        E*=np.outer(f,f)
        E[:,range(2,7),range(2,7)]+=adjoint
    damp(dt/2)
    for i,a in enumerate(envelope):
        h=e.single(s,np.full_like(det,a),np.zeros_like(det),offset=det,
                   laser=Fields(blue_field=np.sqrt(1+blue),ir_field=np.sqrt(1+eps)))
        u=e.unitary(h,dt)
        rho=u@rho@u.conj()
        E=u.conj()@E@u
        damp(dt if i<n-1 else dt/2)
    return rho,E

def dark(det,eps,s):
    # No 420 during the gap. A cross-coherence between the ground and
    # excited blocks evolves under the excited block's no-jump Hamiltonian.
    h=e.single(s,np.zeros_like(det),np.zeros_like(det),offset=det,
               laser=Fields(ir_field=np.sqrt(1+eps)))[:,2:,2:]
    hn=h-.5j*np.diag([1/s.tau_e]*3+[1/s.tau_r]*2)/TAU
    vals,r=np.linalg.eig(hn)
    k=np.argmax(abs(r[:,3,:]),axis=1)
    return vals,r,np.linalg.inv(r),k

def pulse(det,eps,n=192,decay=True,*,blue=0.,db=0.):
    s=setup(db=db,scatter=decay,decay=decay)
    det,eps,blue=np.broadcast_arrays(*[np.atleast_1d(v).astype(float) for v in (det,eps,blue)])
    batch=len(det)
    rho=np.zeros((batch,7,7),complex)
    rho[:,1,1]=1.
    E=np.zeros_like(rho)
    E[:,range(5),range(5)]=1.
    rho,E=propagate_pulse(rho,E,s,det,eps,blue,n)
    vals,r,l,k=dark(det,eps,s)
    # 4 times the first harmonic is the peak-to-peak fringe amplitude.
    z=4*(E[:,:2,2:]@r)*(l@rho[:,2:,:2]).transpose(0,2,1)
    keep=z[np.arange(batch),1,k]
    return keep,vals[np.arange(batch),k],np.abs(z).sum(axis=(1,2))-abs(keep)

def eigen(det,eps,db=0.):
    v,_,_,k=dark(np.array([float(det)]),np.array([float(eps)]),setup(db=db))
    return v[0,k[0]]
EIG=eigen(0,0)
H=.0001
K=(eigen(0,H)-eigen(0,-H)).real/(2*H)
S=(eigen(H,0)-eigen(-H,0)).real/(2*H)
T1=-1/(2*TAU*EIG.imag)
K_B=(eigen(0,0,H)-eigen(0,0,-H)).real/(2*H)
# Measured in-loop shot-to-shot scatter, used only as a proxy for the
# fluctuations during the two blue pulses. IR stays on during the wait.
BLUE_RANGE=(.0026,.0032)
BLUE_RIN=sum(BLUE_RANGE)/2
PHASE_RMS=np.sqrt(np.sum(c.weights(c.FB,c.BLUES[1])))

@lru_cache(None)
def motion(key):
    with np.load(DEST/(key+'_motion.npz')) as m:
        meta=json.loads(str(m['meta']))
        trap=SITES[meta['site']]
        if (not np.array_equal(TIME,m['time']) or not np.isclose(meta.get('depth_uK',0.),trap.u)
                or meta['waist_um']!=trap.waist or meta['wavelength_um']!=trap.wavelength):
            raise RuntimeError('Regenerate motion with ramsey53_motion.py')
        return m['moments'],np.clip(m['survival'],0,1),meta

def gaussian(sigma,order):
    if not sigma:
        return np.zeros(1),np.ones(1)
    x,w=hermgauss(order)
    return sigma*np.sqrt(2)*x,w/np.sqrt(np.pi)

@lru_cache(None)
def response(ir=RIN,blue=BLUE_RIN,field=B_RMS,decay=True,n=192,orders=(5,3,3)):
    """Average the complex fringe over power & B before taking its modulus.

    For velocity detuning d the rapid exp(-2 pi i d tau) is already in the
    sampled moments. Only the smooth correction to it needs interpolation.
    """
    d=FREQ[-1]*np.cos(np.pi*np.arange(13)/12)
    r,wr=gaussian(ir,orders[0])
    b,wb=gaussian(blue,orders[1])
    mag,wm=gaussian(field,orders[2])
    dd,ri,bi=(x.ravel() for x in np.meshgrid(d,r,b,indexing='ij'))
    w=np.outer(wr,wb).ravel()
    avg=np.zeros((len(d),len(TIME)),complex)
    for db,weight in zip(mag,wm):
        z,ev,_=pulse(dd,ri,n,decay,blue=bi,db=db)
        amp=z[:,None]*np.exp(-1j*TAU*(ev-dd)[:,None]*TIME)
        avg+=weight*np.einsum('j,ijt->it',w,amp.reshape(len(d),len(w),-1))
    return polyfit(d,avg,10)

def pulse_phase_weights(n):
    """Phase readout weights for one shaped pi/2 pulse, times in us."""
    t=(np.arange(n)+.5)*TP/n
    angle=np.r_[0.,TAU*RABI*(TP/n)*np.cumsum(np.sqrt(intensity(np.minimum(t,TP-t))))]
    dw=np.diff(np.sin(angle))/np.sin(angle[-1])
    return t,dw

@lru_cache(None)
def phase_filter(max_step_hz=2000.,n=192):
    """First-order phase sensitivity of the shaped two-photon pi/2 pulses.

    During preparation the sensitivity to frequency is sin(theta)/sin(area).
    Its derivative weights laser phase; detection is the reversed pulse.
    Power spectra are one-sided, independent for the two optical fields.
    """
    grid=np.unique(np.r_[c.FB,np.arange(max_step_hz,c.FB[-1],max_step_hz)])
    psd=np.exp(np.interp(np.log(grid),np.log(c.FB),np.log(c.BLUES[1])))
    w=c.weights(grid,psd)
    w*=PHASE_RMS**2/w.sum()
    t,dw=pulse_phase_weights(n)
    chi=np.zeros(len(TIME))
    for i in range(0,len(grid),1024):
        freq=1j*TAU*grid[i:i+1024]*1.e-6
        first=np.exp(t[:,None]*freq).T@dw
        diff=np.exp(OFF[:,None]*freq)*first.conj()-first
        # 1/2 times the variance of the phase difference, two beams.
        chi+=abs(diff)**2@w[i:i+1024]
    return np.exp(-chi)

def unit(x):
    return x/x[...,0,None]

def crossing(y):
    idx=np.flatnonzero(y<=1/np.e)
    if not len(idx):return np.inf
    i=idx[0]
    f=CubicSpline(TIME,y)
    return brentq(lambda t:f(t)-1/np.e,TIME[i-1],TIME[i])

def ideal(sigma):
    return 1/(np.sqrt(2)*np.pi*sigma) if sigma else np.inf

def contrast(m,coef,phase=True):
    x=abs(np.einsum('...it,it->...t',m,coef))
    return unit(x*phase_filter() if phase else x)

def outputs(key):
    m,p,_=motion(key)
    raw,internal=contrast(m,response())
    closed=contrast(m[1],response(decay=False))
    return dict(raw=raw,conditional=unit(raw/p),no_escape=internal,no_loss=closed,
                survival=p,thermal_only=unit(abs(m[1,0])),
                phase_only=unit(phase_filter()),technical_only=unit(abs(response(decay=False)[0])*phase_filter()))

def sequence(tau,t):
    on=(t>=0.)&(t<2*TP+tau)
    u=np.maximum(np.minimum(t,TP-t),np.minimum(t-TP-tau,2*TP+tau-t))
    return t,intensity(u),(~on).astype(float)

def sensitivity():
    # Each switch removes one physical source from the full forward prediction.
    # The last cases give controls for parameters with no atom-plane measurement.
    full=response()
    yield 'full',full,True
    yield 'without_phase',full,False
    yield 'without_B',response(field=0.),True
    yield 'without_1014_RIN',response(ir=0.),True
    yield 'without_420_RIN',response(blue=0.),True
    yield 'without_both_RIN',response(ir=0.,blue=0.),True
    yield 'thermal_and_decay',response(ir=0.,blue=0.,field=0.),False
    yield 'thermal_decay_IR_only',response(blue=0.,field=0.),False
    for blue in BLUE_RANGE:
        yield f'420_RIN_{blue*100:.2f}pct',response(blue=blue),True

def run():
    keys=[s+'_'+str(T) for T in TEMPS for s in SITES]
    rows,series,comparisons=[],[],[]
    variants=list(sensitivity())
    for key in keys:
        m,p,meta=motion(key)
        obs=outputs(key)
        info=dict(key=key,site=meta['site'],T_uK=meta['temperature'])
        row={**info,'depth_uK':DEPTH_UK,'doppler_kHz':meta['Doppler_bound_kHz']}
        row.update({k+'_us':crossing(obs[k]) for k in ('raw','no_escape','no_loss','conditional','thermal_only')})
        row['loss_at_raw_T2_pct']=100*(1-CubicSpline(TIME,p)(row['raw_us']))
        row['recapture_1p4us_pct']=100*p[np.searchsorted(TIME,1.4)]
        row['recapture_5us_pct']=100*p[np.searchsorted(TIME,5.)]
        rows.append(row)
        print(key,*(round(row[k],6) for k in ('raw_us','no_escape_us','no_loss_us',
                                              'thermal_only_us','loss_at_raw_T2_pct')),flush=True)
        for i,t in enumerate(TIME):
            series.append(dict(key=key,tau_us=t,dark_trap_us=OFF[i],**{k:v[i] for k,v in obs.items()}))
        for name,coef,phase in variants:
            raw,internal=contrast(m,coef,phase)
            t=crossing(raw)
            comparisons.append(dict(**info,scenario=name,raw_us=t,no_escape_us=crossing(internal),
                                    change_from_full_ns=1000*(t-row['raw_us'])))
    c.save(DEST/'summary.csv',rows)
    c.save(DEST/'curves.csv',series)
    c.save(DEST/'sensitivity.csv',comparisons)
    c.save(DEST/'geometry.csv',[motion(k)[2] for k in keys])
    delays=np.arange(-25,round((1.+2*TP)/SAMPLE)+25)
    seq=[dict(t_mid_ns=1e3*t,blue_power=a,
           ir_relative_power=1.,trap_relative_power=w)
           for t,a,w in zip(*sequence(1.,(delays+.5)*SAMPLE))]
    c.save(DEST/'sequence_1us.csv',seq)
    c.save(DEST/'pulse.csv',seq[25:25+round(TP/SAMPLE)])
    cfg=dict(state='87Rb |F=2,mF=0> to 53S1/2 mJ=1/2',field_G=B,laser_nm=[420.3056,1014.777],
             geometry='counterpropagating radial',site='one atom per run',
             tweezers={s:vars(t) for s,t in SITES.items()},temperatures_uK=TEMPS,
             depth_mK=DEPTH_UK/1000,depth_MHz=SITES['SLM'].depth,recapture_depth_mK=DEPTH_UK/1000,
             primary='explicit_noise_only',extra_background_kHz=0.,fit_to_measured_T2=False,
             pulse_ns=1000*TP,samples_per_pulse=round(TP/SAMPLE),pulse_area_cycles=area(TP),
             dark_trap_ns='2*pulse_ns+1000*tau_us',peak_MHz=RABI,detunings_MHz=(-DET).tolist(),
             intensity_model='quasistatic, independent across colors, held throughout each sequence',
             blue_RIN=BLUE_RIN,blue_RIN_range=BLUE_RANGE,blue_source='in-loop shot-to-shot proxy, pulse only',
             IR_RIN=RIN,IR_MHz=II.tolist(),IR_slope_MHz=K,IR_kHz=abs(K)*RIN*1e3,
             IR_only_free_us=ideal(abs(K)*RIN),nominal_t1_us=TR,
             B_rms_mG=B_RMS*1e3,B_slope_MHz_per_G=K_B,B_kHz=abs(K_B)*B_RMS*1e3,
             B_source='quasistatic reference, no measured RMS',
             phase_source='420 candidate 2 as one-sided reference for each beam, independent, finite-pulse filter',
             phase_band_Hz=[c.FB[0],c.FB[-1]],phase_mrad_per_beam=PHASE_RMS*1e3,
             scatter_per_s=1e6*(1/T1-1/TR),effective_T1_us=T1,
             thermal_phases='effective Doppler k_eff v_x, joint sampling with recapture')
    (DEST/'parameters.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':run()
