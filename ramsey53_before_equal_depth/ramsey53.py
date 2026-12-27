"""Single-atom |1>-53S Ramsey including finite pulses, loss and technical detuning.
Units: us, MHz (not angular), um, uK. Contrast is the phase-scan peak-to-peak
return signal, normalized at tau=0. No arbitrary dark-time fringe carrier.
"""
from ramsey53_motion import *
from cz53_lab import T0,SHIFT_I,SHIFT_B
from functools import lru_cache
from scipy.interpolate import CubicSpline
from math import comb
from numpy.polynomial.polynomial import polyfit,polyval,polyval2d

def propagate_pulse(rho,E,s,det,eps,n):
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
                   laser=Fields(ir_field=np.sqrt(1+eps)))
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

def pulse(det,eps,n=192,decay=True):
    s=setup(scatter=decay,decay=decay)
    det,eps=np.broadcast_arrays(np.atleast_1d(det).astype(float),np.atleast_1d(eps).astype(float))
    batch=len(det)
    rho=np.zeros((batch,7,7),complex)
    rho[:,1,1]=1.
    E=np.zeros_like(rho)
    E[:,range(5),range(5)]=1.
    rho,E=propagate_pulse(rho,E,s,det,eps,n)
    vals,r,l,k=dark(det,eps,s)
    # 4 times the first harmonic is the peak-to-peak fringe amplitude.
    z=4*(E[:,:2,2:]@r)*(l@rho[:,2:,:2]).transpose(0,2,1)
    keep=z[np.arange(batch),1,k]
    return keep,vals[np.arange(batch),k],np.abs(z).sum(axis=(1,2))-abs(keep)

def eigen(det,eps):
    v,_,_,k=dark(np.array([float(det)]),np.array([float(eps)]),setup())
    return v[0,k[0]]
EIG=eigen(0,0)
H=.0001
K=(eigen(0,H)-eigen(0,-H)).real/(2*H)
S=(eigen(H,0)-eigen(-H,0)).real/(2*H)
T1=-1/(2*TAU*EIG.imag)
# Effective detuning x=S*delta+K*epsilon (epsilon=relative intensity fluctuation).
# Resolve pulse detuning, amplitude, and their covariance before averaging.
@lru_cache(None)
def model(n=192,decay=True):
    x=np.linspace(-1.65,1.65,29)
    p=np.array([-.015,0.,.015])
    u,y=np.meshgrid(x,p)
    z,_,_=pulse(((u-K*y)/S).ravel(),y.ravel(),n=n,decay=decay)
    beta=polyfit(x,z.reshape(len(p),len(x)).T,10)
    return polyfit(p,beta.T,2).T

@lru_cache(None)
def motion(key):
    with np.load(DEST/(key+'_motion.npz')) as m:
        assert np.array_equal(TIME,m['time'])
        return m['moments'],m['survival'],json.loads(str(m['meta']))

ONE=np.zeros((11,len(TIME)),complex)
ONE[0]=1
def common_coeff(sigma,rin,coef,slope=K,times=TIME):
    # For centered Gaussian C and I, E[C^j I^k exp(-2 pi i tau C)]
    # follows from the complex-shifted Gaussian; sigma includes the RIN shift.
    a=-1j*TAU*times
    cov=slope*rin**2
    if sigma+1.e-12<abs(slope)*rin:raise ValueError('RIN variance exceeds common variance')
    mu,var=a*sigma**2,sigma**2
    u=[np.exp(.5*a**2*var)]
    for j in range(10):u.append(mu*u[j]+(j*var*u[j-1] if j else 0))
    m=[]
    for j in range(11):
        one=cov*(a*u[j]+j*u[j-1])
        two=(rin**2+cov**2*a*a)*u[j]+cov**2*(2*j*a*u[j-1]+j*(j-1)*u[j-2])
        m.append(np.array([u[j],one,two]))
    out=np.zeros((11,len(times)),complex)
    for j in range(11):
        for power in range(j+1):
            out[power]+=comb(j,power)*(coef[j]@m[j-power])
    return out

def magnitude(weights,coeff):
    return abs(np.einsum('...it,it->...t',weights,coeff))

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

def cm_time(sigma):
    def fn(t):
        u=common_coeff(sigma,0.,model(decay=False),times=np.array([0.,t]))[0]
        return abs(u[1]/u[0])-1/np.e
    return brentq(fn,0.,2*ideal(sigma))

def fit_noise(target,keys,rin=RIN0,observable='raw',slope=K):
    # Fit only reference shots and remove survival, motion and finite lifetime
    # through the same forward model used for all temperatures.
    i=np.searchsorted(TIME,target)
    assert TIME[i]==target
    m=np.mean([motion(k)[0][0 if observable=='raw' else 1] for k in keys],axis=0)
    def fn(sigma):
        coeff=common_coeff(sigma,rin,model(),slope)
        x=magnitude(m,coeff)
        return x[i]*np.exp(-target/(2*T1))/x[0]-1/np.e
    return brentq(fn,abs(slope)*rin,.45)

def outputs(key,sigma,rin=RIN,slope=K):
    m,p,meta=motion(key)
    coef=common_coeff(sigma,rin,model(),slope)
    z=magnitude(m,coef)
    zclosed=magnitude(m,common_coeff(sigma,rin,model(decay=False),slope))
    zz=unit(z)
    life=np.exp(-TIME/(2*T1))
    raw,internal=zz*life
    return dict(raw=raw,conditional=unit(raw/p),no_escape=internal,
                no_loss=unit(zclosed[1]),common_only=unit(magnitude(ONE,common_coeff(sigma,0.,model(decay=False)))),
                survival=p,thermal_only=unit(abs(m[1,0])))

def replacement(old,slope=K):
    # Remove the previous quasi-static RIN variance before introducing the new.
    return np.sqrt(old**2-(slope*RIN0)**2+(slope*RIN)**2)

def summarize(key,obs,sig,ref,scenario):
    _,_,geo=motion(key)
    row=dict(scenario=scenario,key=key,site=geo['site'],T_uK=geo['temperature'],
             reference_T2_us=ref,common_kHz=sig*1e3,common_ideal_us=ideal(sig))
    row.update({k+'_us':crossing(y) for k,y in obs.items() if k!='survival'})
    if not np.isfinite(row['common_only_us']): row['common_only_us']=cm_time(sig)
    row['loss_at_raw_T2_pct']=max(0.,100*(1-CubicSpline(TIME,obs['survival'])(row['raw_us'])))
    return row

def run():
    from cz53_ramsey import infer
    keys=[s+'_'+str(T) for T in TEMPS for s in SITES]
    refs=('SLM_ref','AOD_ref')
    allrows,series,cal,inv,comparisons=[],[],[],[],[]
    def record(key,sig,ref,method,main=False,slope=K):
        obs=outputs(key,sig,slope=slope)
        row=summarize(key,obs,sig,ref,method)
        if main:
            allrows.append(row)
            for i,t in enumerate(TIME):
                series.append(dict(key=key,scenario=method,reference_T2_us=ref,tau_us=t,
                                   dark_trap_us=OFF[i],**{k:v[i] for k,v in obs.items()}))
        else:comparisons.append(row)
        return row
    for t2 in RAMSEY:
        old=fit_noise(t2,refs)
        sig=replacement(old)
        cal.append(dict(measured_us=t2,original_total_kHz=1e3*old,
                        background_without_ir_kHz=1e3*np.sqrt(old**2-(K*RIN0)**2),
                        with_new_ir_kHz=1e3*sig,common_free_us=ideal(sig),
                        common_pulses_us=crossing(outputs(keys[0],sig)['common_only'])))
        # Possible alternative readings of the original data. Each one replaces
        # the baseline; none is superposed on the calibrated detuning.
        s20=replacement(fit_noise(t2,refs,slope=20.),20.)
        snoloss=replacement(fit_noise(t2,refs,observable='internal'))
        for key in keys:
            row=record(key,sig,t2,'calibrated',True)
            print(key,t2,*(round(row[k],6) for k in ('raw_us','no_escape_us','no_loss_us',
                           'common_only_us','common_ideal_us','loss_at_raw_T2_pct')))
            record(key,replacement(infer(t2)),t2,'fixed_previous_width',True)
            record(key,s20,t2,'alternative_IR_slope_20MHz',slope=20.)
            record(key,snoloss,t2,'if_reference_recapture_already_corrected')
            # Counterfactual: measurements acquired under *this* temperature
            # and 0.5% RIN, not an extra forward model.
            per=fit_noise(t2,[key],RIN)
            row=summarize(key,outputs(key,per),per,t2,'assume_measured_at_this_T_and_RIN')
            row['excluding_RIN_ideal_us']=ideal(np.sqrt(per**2-(K*RIN)**2))
            inv.append(row)
    for key in keys:
        row=record(key,abs(K)*RIN,'','RIN_and_thermal_only',True)
        print('only',key,row['raw_us'],row['no_loss_us'])
    c.save(DEST/'calibration.csv',cal)
    allrows.sort(key=lambda r:({'fixed_previous_width':0,'calibrated':1,'RIN_and_thermal_only':2}[r['scenario']],-r['T_uK'],r['key'],str(r['reference_T2_us'])))
    c.save(DEST/'summary.csv',allrows)
    c.save(DEST/'curves.csv',series)
    c.save(DEST/'same_temperature_inverse.csv',inv)
    c.save(DEST/'sensitivity.csv',comparisons)
    c.save(DEST/'geometry.csv',[motion(k)[2] for k in keys+list(refs)])
    # One illustrated sequence, with a variable gap in the simulation.
    delays=np.arange(-25,round((1.+2*TP)/SAMPLE)+25)
    c.save(DEST/'sequence_1us.csv',[dict(t_mid_ns=1e3*t,blue_power=a,
           ir_relative_power=1.,trap_relative_power=w)
           for t,a,w in zip(*sequence(1.,(delays+.5)*SAMPLE))])
    cfg=dict(state='87Rb |F=2,mF=0> to 53S1/2 mJ=1/2',field_G=10.8,laser_nm=[420.3056,1014.777],
             geometry='counterpropagating radial',site='one atom per run',
             tweezers={s:vars(t) for s,t in SITES.items()},temperatures_uK=TEMPS,
             reference_us=RAMSEY,reference_temperatures_uK=REF,initial_RIN=RIN0,new_RIN=RIN,
             pulse_ns=1000*TP,samples_per_pulse=round(TP/SAMPLE),pulse_area_cycles=area(TP),
             dark_trap_ns='2*pulse_ns+1000*tau_us',peak_MHz=RABI,detunings_MHz=(-DET).tolist(),
             IR_MHz=II.tolist(),IR_slope_MHz=K,IR_kHz=abs(K)*RIN*1e3,
             IR_only_free_us=ideal(abs(K)*RIN),nominal_t1_us=TR,
             scatter_per_s=1e6*(1/T1-1/TR),effective_T1_us=T1,
             pulse_sensitivity_ns=-1000*(model()[1,0]/model()[0,0]).imag/TAU,
             thermal_phases='effective Doppler k_eff v_x',calibration=cal,
             primary='fixed_previous_width',previous_common_kHz=[1000*infer(t) for t in RAMSEY],
             updated_common_kHz=[1000*replacement(infer(t)) for t in RAMSEY])
    (DEST/'parameters.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
def sequence(tau,t):
    on=(t>=0.)&(t<2*TP+tau)
    u=np.maximum(np.minimum(t,TP-t),np.minimum(t-TP-tau,2*TP+tau-t))
    return t,intensity(u),(~on).astype(float)
if __name__=='__main__':run()
