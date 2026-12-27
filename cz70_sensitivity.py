"""Conditional 70S checks. Differences evaluated at the nominal geometry."""
import os
if __name__=='__main__': os.environ['CZ108_LEVEL']='70'
from cz108_results import *

def new_power(job):
    name,slope_mhz,z=job
    s=setting(params(name)[0])
    eps=SIG_IR*z
    v=solve(name,laser=fields(np.array([0.,eps,0.,0.]),slope_mhz-dressing(s)))
    return v[0]

def phase_deltas(job):
    name,j,k=job
    previous='edge60' if name=='same60' else name
    z_prev=float(next(r['z_rad'] for r in read(ROOT/'cz108/design.csv') if r['name']==previous))
    edge,p,z=params(name)
    s=setting(edge)
    laser=fields(np.array([0.,SIG_IR*k,0.,0.]),EXTRA)
    a=SD/np.sqrt(2)
    rho=propagate(s,p,N,(a*(j+1),a*(j-1)),laser)
    return (resolve(rho,z_prev)-resolve(rho,z))[0]

def extra():
    assert LEVEL==70
    power=ATOM['IR_intensity_ratio']
    main=read(OUT/'summary.csv')
    nodes,weights_gh=np.polynomial.hermite.hermgauss(5)
    nodes*=np.sqrt(2)
    w=weights_gh/np.sqrt(np.pi)
    scale=[20.,20.*power]
    rows=[]
    with ProcessPoolExecutor(6) as pool:
        for name in NAMES:
            f=float(next(r['F_pct'] for r in main if r['name']==name))
            jobs=[(name,k,z) for k in scale for z in nodes]
            terms=np.array(list(pool.map(new_power,jobs))).reshape(len(scale),-1)@w
            for k,err in zip(scale,terms):
                rows.append(dict(name=name,slope_MHz=k,IR_RMS_kHz=k*SIG_IR*1.e3,
                         delta_vs_fixed_slope_ppm=err-terms[0],approx_F_pct=f-(err-terms[0])*1.e-4))
        save(OUT/'slope_check.csv',rows)
        phase=[]
        for name in ['original','initial20','same60']:
            tasks=[(name,j,k) for j in (-1,1) for k in (-1,1)]
            diff=np.mean(list(pool.map(phase_deltas,tasks)))
            f=float(next(r['F_pct'] for r in main if r['name']==name))
            phase.append(dict(name=name,delta_at_D_ppm=diff,F_with_Z70_pct=f,
                              approx_F_with_Z53_pct=f-diff*1.e-4))
        save(OUT/'z_check.csv',phase)
    print(rows,phase)
if __name__=='__main__':extra()
