"""Independent checks of the thermal gate approximation and geometry sensitivity."""
from thermal_gate import (S,TG,D,P,N,Z,OUT,RS,run_exact,model,features,save,read,np,
                          ProcessPoolExecutor,wave,CFG,ROOT,json)
from thermal_scan import Trap,one,K,nonmotional,brentq
from eight import single,unitary,BLOCK,target
from scipy.interpolate import PchipInterpolator

def validate_gate(job):
    r,c,d=job
    calc=features(c,d)@model()(r)
    f=lambda n: (run_exact(r,c,d,n)+run_exact(r,-c,d,n))/2
    a=f(320)
    b=f(640)
    return dict(r_um=r,c_MHz=c,d_MHz=d,predicted=calc,direct_320=a,direct_640=b,
              interpolation_ppm=1e6*(calc-a),step_ppm=1e6*(a-b))


def moving(r,c,d,v):
    # A separate full coherent two-site propagation at changing interatomic distance.
    # v in um/us, with radial (along pair) and transverse components.
    t,_,env,chirp=wave(S,P,N)
    dt=t[1]
    x=(t[:-1]+dt/2-TG/2)[:,None]*np.asarray(v)[None,:]
    x[:,0]+=r
    V=S.blockade*(D/np.linalg.norm(x,axis=1))**6
    a=single(S,env,chirp,c+d)
    b=single(S,env,chirp,c-d)
    code=[0,1,7,8]
    w=np.eye(49,dtype=complex)[:,code]
    for j in range(0,N,80):
        sl=slice(j,j+80)
        h=(np.einsum('tij,kl->tikjl',a[sl],np.eye(7))+
           np.einsum('ij,tkl->tikjl',np.eye(7),b[sl])).reshape(-1,49,49)
        for op in unitary(h+V[sl,None,None]*BLOCK,dt):
            w=op@w
    m=w[code]
    return (np.linalg.norm(m)**2+abs(target(Z).conj()@np.diag(m))**2)/20


def motion_case(job):
    r,v=job
    stationary=moving(r,.026,.041,[0,0])
    actual=moving(r,.026,.041,[v,v])
    return dict(r_mid_um=r,v_parallel_m_s=v,v_perp_m_s=v,
                frozen=stationary,ballistic=actual,change_ppm=(actual-stationary)*1e6)


def summaries(folder=OUT):
    rows=read(folder/'temperature.csv')
    thresholds=[]
    for label in ['radial']:
        data=[r for r in rows if r['axis']==label]
        x=[float(r['temp_uK']) for r in data]
        for key,targ in [('CZ_pct',99.75),('CZ_pct',99.7),('CZ_pct',99.5),('T2_IRon_us',5),
                         ('T2_IRoff_us',5),('pair_loss_ppm',100)]:
            fn=PchipInterpolator(x,[float(r[key]) for r in data])
            limit=brentq(lambda t:fn(t)-targ,0,50)
            thresholds.append(dict(axis=label,observable=key,target=targ,interpolated_temp_uK=limit))
    save(folder/'targets.csv',thresholds)
    print(thresholds)


if __name__=='__main__':
    points=[(1.77,.023,.052),(1.935,.071,.009),(2.0,.034,.034),(2.068,.044,.004),
        (2.222,.045,.071),(2.455,.02,.049),(2.716,.033,.019),(2.932,.057,.081),
        (3.122,.021,.058),(3.283,.077,.113),(3.682,.12,.041),(3.88,.092,.051),
        (4.125,.03,.045),(4.375,.099,.091),(4.715,.071,.024),(5.225,.051,.022)]
    motion=[(r,v) for r in [1.8,2.,2.3,2.65,3.,3.13,3.2,3.23,3.28,3.5,4.] for v in [.03,.1]]
    with ProcessPoolExecutor(8) as pool:
        save(OUT/'direct_check.csv',list(pool.map(validate_gate,points)))
        save(OUT/'moving_check.csv',list(pool.map(motion_case,motion)))
    summaries()
    summaries(OUT/'planar')
