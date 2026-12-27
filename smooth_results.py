"""Loss-resolved error budgets, waveform export and numerical checks for 53S."""
from cz53_smooth import (control,solve,c,OUT,TAU,DESIGNS,S,HIGH,PEAK,Smooth,
                        HALF,single,wave,pieces,columns,symmetrical,np,json,grid,sparse)
from cz108_results import event,readv
from scipy.integrate import simpson
from scipy.special import i0e,roots_legendre
from scipy.interpolate import CubicSpline
from thermal_25 import escape
from functools import lru_cache
import sys

def duration(name):
    d,edge,p,_=control(name)
    return wave(c.setting(edge,d),p,c.N)[0][-1]

def phase_modes(t):
    f=c.FB
    basis=np.diff(np.exp(1j*TAU*1e-6*t[:,None]*f),axis=0)/(TAU*t[1])
    q=(basis*c.weights(f,c.BLUES[1]))@basis.conj().T
    e,v=np.linalg.eigh(q.real)
    mask=e>1.e-9*e.sum()
    return (v[:,mask]*np.sqrt(e[mask])).T, e[mask].sum()/e.sum()

def run_point(job):
    name,kw=job
    return solve(name,**kw)

def run_noise(pool,name):
    d=control(name)[0]
    jobs=[dict(e=False,rdec=False),dict(rdec=False),{},dict(db=-c.SIG_B),dict(db=c.SIG_B)]
    modes,fraction=phase_modes(np.linspace(0,duration(name),c.N+1))
    for k in (2,3):
        for mode in modes:
            p=np.zeros((4,c.N))
            p[k]=mode
            jobs.extend(dict(laser=c.fields(s*p,c.EXTRA)) for s in (-1,1))
    vals=np.array(list(pool.map(run_point,[(name,j) for j in jobs])))
    rows=[]
    def record(key,v,n=1,f=1.):
        rows.append(dict(source=key,modes=n,retained=f,**dict(zip(c.KEY,symmetrical(v)))))
    for key,v in zip(('coherent','e_only','both'),vals[:3]):
        record(key,v)
    record('field',.5*(vals[3]+vals[4])-vals[2])
    for key,vs in zip(('phase420','phase1013'),np.split(vals[5:],2)):
        record(key,.5*(vs-vals[2]).sum(0),len(modes),fraction)
    c.save(OUT/f'{name}_noise.csv',rows)
    print(name,'nominal & weak noise', [round(r['infidelity'],3) for r in rows],flush=True)

def run_checks(pool,name):
    d=control(name)[0]
    rs=[d,2.8,3.12,3.3]
    jobs=[(name,dict(n=n,r=r)) for r in rs for n in (c.N,2*c.N,4*c.N)]
    v=np.array(list(pool.map(run_point,jobs)))[:,0].reshape(len(rs),3)
    rows=[dict(r_um=r,N320_ppm=a,N640_ppm=b,N1280_ppm=g,delta_ppm=a-g) for r,(a,b,g) in zip(rs,v)]
    c.save(OUT/f'{name}_convergence.csv',rows)

@lru_cache(12)
def distribution(d,T):
    # Rician radial distance and independent axial Gaussian at the pulse midpoint.
    sr,_,sz=np.sqrt(2*(c.W[:3]**2+(.5*T*c.W[3:])**2))
    r=np.linspace(grid(d)[0],6.5,round((6.5-grid(d)[0])*2000)+1)
    def density(r,u):
        return r/sr**2*np.exp(-.5*((u-d)/sr)**2)*i0e(u*d/sr**2)
    x,w=roots_legendre(180)
    z=r[:,None]*(.5+.5*x)
    a=np.sqrt(r[:,None]**2-z**2)
    full=(density(r[:,None],a)*np.exp(-.5*(z/sz)**2))@w*r/(np.sqrt(2*np.pi)*sz)
    xy=density(r,r)
    assert all(abs(simpson(f,x=r)-1)<2e-8 for f in (full,xy))
    return r,xy,full

def lost(T):
    a=[]
    for i in range(8):
        g=c.normals(17,682251+i)
        a.extend(escape(c.W,u,T,10.) for u in (g[:6],g[6:]))
    return 1-(1-np.mean(a))**2

def data(name,mode):
    rows=c.read(OUT/f'{name}_{mode}.csv')
    return np.array([float(a['r_um']) for a in rows]),np.array([readv(a) for a in rows])

def integrate(name):
    d=control(name)[0]
    T=duration(name)
    r,xy,full=distribution(d,T)
    def avg(v,f=full):
        return simpson(v*f[:,None],x=r,axis=0)
    x,vs=data(name,'quiet')
    quiet=CubicSpline(x,vs)
    q=quiet(r)
    v0=quiet(d)
    vxy=avg(q,xy)
    v3=avg(q)
    inc={}
    diag={}
    for label in ('doppler','total'):
        t,u=data(name,label)
        diff=u-quiet(t)
        inc[label]=CubicSpline(t,diff)(r)
        sub=np.unique(np.r_[np.arange(0,len(t),2),len(t)-1])
        diag[label+'_coarsen_ppm']=avg(CubicSpline(t[sub],diff[sub])(r)-inc[label])[0]
    sub=np.unique(np.r_[np.arange(0,len(x),2),len(x)-1])
    diag['quiet_coarsen_ppm']=avg(CubicSpline(x[sub],vs[sub])(r)-q)[0]
    noise={row['source']:readv(row) for row in c.read(OUT/f'{name}_noise.csv')}
    np.testing.assert_allclose(noise['both'],v0,atol=1e-5)
    dop=avg(inc['doppler'])
    sources=dict(control=noise['coherent'],intermediate=noise['e_only']-noise['coherent'],
        rydberg=v0-noise['e_only'],xy=vxy-v0,axial=v3-vxy,doppler=dop,ir_static=avg(inc['total'])-dop,
        field=noise['field'],phase420=noise['phase420'],phase1013=noise['phase1013'])
    m=r>=3.
    err=(q+inc['total'])[:,0]
    stats=dict(name=name,mean_R_um=simpson(full*r,x=r),p_ge3=simpson(full[m],x=r[m]),
        error_ge3_ppm=simpson(full[m]*err[m],x=r[m]),**diag)
    return sources,stats

def report():
    main,details,pauli,geom=[],[],[],[]
    for name,d,blue in DESIGNS:
        a,stats=integrate(name)
        v=sum(a.values())
        loss=lost(duration(name))
        final=(1.-loss)*v
        assert min(final[1:])>-1.e-5
        b=event(final,loss*1.e6)
        assert abs(b['error_ppm']-b['Pauli_Haar_ppm']-b['loss_ppm']-b['leakage_ppm'])<1e-5
        main.append(dict(name=name,d_um=d,peak_blue_MHz=blue or S.blue,peak_two_photon_MHz=(blue or S.blue)*S.f/S.blue,
            duration_ns=duration(name)*1e3,F_pct=100-b['error_ppm']/1.e4,**b))
        for key,vec in a.items():
            details.append(dict(name=name,source=key,**event(vec)))
        details.append(dict(name=name,source='recapture',**event(-loss*v,loss*1.e6)))
        pauli.append(dict(name=name,**dict(zip(c.LABELS,[1.e6-sum(final[1:])-loss*1.e6,*final[4:]]))))
        geom.append(stats)
        print(name,round(main[-1]['F_pct'],6),[round(q[0],2) for q in a.values()],flush=True)
    for k,rows in [('summary',main),('budget',details),('pauli_ppm',pauli),('geometry',geom)]:
        c.save(OUT/(k+'.csv'),rows)


def ancillary():
    with c.ProcessPoolExecutor(6) as pool:
        for name,_,_ in DESIGNS:
            run_noise(pool,name)
            run_checks(pool,name)


def export(name,n=1200):
    d,edge,p,z=control(name)
    s=c.setting(edge,d)
    t,u,env,chirp=wave(s,p,n)
    mid=.5*(u[:-1]+u[1:])
    dt=t[1]
    freq=single(s,env,chirp)[:,5,5]
    phase=TAU*dt*(np.cumsum(freq)-.5*freq)
    if isinstance(p,Smooth):
        phi=p.phase(mid)
        phase=phi-p.phase(-HALF)+TAU*p.carrier*(t[:-1]+dt/2)
        np.testing.assert_allclose(freq,p.rate(mid),atol=1.e-12)
    else:
        phi=p.phase(mid)
    rows=[dict(t_mid_ns=(t[j]+dt/2)*1e3,dt_ns=1e3*dt,blue_MHz=S.blue*env[j],
              blue_power_vs_237=env[j]**2,two_photon_MHz=S.f*env[j],phase_mod_rad=phi[j],
              total_phase_rad=phase[j],total_rate_MHz=freq[j]) for j in range(n)]
    c.save(OUT/f'{name}_waveform.csv',rows)
    w=np.eye(49,dtype=complex)[:,[0,1,7,8]]
    pop=[]
    def record(i):
        pr=(abs(w)**2).reshape(7,7,4)
        a=pr.mean(axis=2)
        def any_at(indices):
            return a[indices,:].sum()+a[:,indices].sum()-a[np.ix_(indices,indices)].sum()
        local=a.sum(axis=0)+a.sum(axis=1)
        pop.append(dict(t_ns=t[i]*1e3,any_R=any_at([5,6]),any_6P=any_at([2,3,4]),
                        any_lower=any_at([6]),N_R=local[5:].sum(),N_6P=local[2:5].sum(),
                        P11_RR=pr[5:,5:,3].sum(),P11_return=pr[1,1,3],P01_return=pr[0,1,1],
                        outside=1-a[:2,:2].sum()))
    record(0)
    for i,mat in enumerate(pieces(s,p,n,full=False),1):
        w=mat@w
        record(i)
    c.save(OUT/f'{name}_path.csv',pop)
    a,b,cc,h=np.diag(w[[0,1,7,8]])
    return dict(name=name,d_um=d,duration_ns=t[-1]*1e3,carrier_MHz=p.carrier if isinstance(p,Smooth) else '',
        max_two_photon_MHz=max(env)*S.f,min_rate_MHz=min(freq),max_rate_MHz=max(freq),
        integrated_R_ns=np.trapezoid([q['N_R'] for q in pop],dx=dt*1e3),
        integrated_P_ns=np.trapezoid([q['N_6P'] for q in pop],dx=dt*1e3),
        max_P11_RR=max(q['P11_RR'] for q in pop),
        z_rad=z,conditional_error_rad=np.angle(-a*h/(b*cc)),end_outside=pop[-1]['outside'])

def profiles():
    rows=[]
    for name,d,blue in DESIGNS:
        rows.append(export(name))
        print(name,rows[-1]['integrated_R_ns'],rows[-1]['integrated_P_ns'],flush=True)
    c.save(OUT/'profiles.csv',rows)
    raw=[]
    for name,d,blue in DESIGNS:
        if not blue: continue
        for fitted in (False,True):
            p=control(name)[2] if fitted else Smooth(blue)
            s=c.setting(r=d)
            w=columns(s,p,960)
            a,b,cc,h=np.diag(w[[0,1,7,8]])
            sub=w[[0,1,7,8]]
            z=c.z_phase(w)
            f=(np.linalg.norm(sub)**2+abs(c.target(z).conj()@np.diag(sub))**2)/20
            raw.append(dict(name=name,calibrated=fitted,blue_MHz=blue,fref_MHz=p.f0,
                  carrier_MHz=p.carrier,duration_ns=p.duration*1e3,linear=p.linear,B=p.B,lam=p.lam,
                  z_rad=z,conditional_error_rad=np.angle(-a*h/(b*cc)),F_coherent_pct=f*100))
    c.save(OUT/'calibration.csv',raw)
