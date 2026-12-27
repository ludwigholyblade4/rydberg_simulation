"""Fixed-control CZ response to separation and the two local detunings.

Run once to build a 64-state dissipative interpolation table for thermal_gate_scan.
Distances in micrometres, ordinary frequencies MHz, times microseconds.
"""
from bias_field import (ROOT,B0,P,N,setup,save,read,np,channel,metrics,coherent,wave,
                        ProcessPoolExecutor,replace,CFG,laser_cost)
from magnetic_static import Z,LASER
from scipy.interpolate import CubicSpline
import json

OUT=ROOT/'thermal'
S=setup(B0)
D=S.distance
TG=wave(S,P,N)[0][-1]
# t2 is only the scale of the sampling variables consumed by eight.pieces.
# Explicit offsets supplied to that method replace all legacy random terms.
SCALE=np.sqrt(2)/(2*np.pi*S.t2)
RS=np.unique(np.round(np.r_[1.1,1.25,1.4,1.5,1.6,np.arange(1.7,4.81,.05),
                             np.arange(2.75,3.51,.01),np.arange(3.055,3.361,.01),np.arange(3.525,3.926,.05),4.9,5.,5.15,5.3,5.5,5.75,6.,6.5,7.,8.,9.5,12.],6))
A=.095
B=.19
COORDS=[(0.,0.),(A,0.),(-A,0.),(B,0.),(-B,0.),(0.,A),(0.,B),(A,A),(-A,A)]
NAMES=['base','common2','diff2','common4','cross','diff4']


def run_exact(r,c,d,n=320):
    v=S.blockade*(D/r)**6
    a=replace(S,blockade=v)
    rho,_=channel(a,P,n,((c+d)/SCALE,(c-d)/SCALE,0.))
    m=metrics(rho,Z)
    if m['trace_error']>1e-8 or m['choi_min'] < -1e-8:
        raise RuntimeError(m)
    return m['fidelity']


def features(c,d):
    x,y=c*c,d*d
    return np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],axis=-1)


def fit(r,solver=run_exact):
    # Averaging the two signs of c is exact for the symmetric ensemble.
    # Swapping atoms already makes the channel fidelity even in d.
    f=np.array([solver(r,c,d) for c,d in COORDS])
    pairs=[[0,0],[1,2],[3,4],[5,5],[6,6],[7,8]]
    design=features(*np.array([COORDS[i] for i,j in pairs]).T)
    coefficients=np.linalg.solve(design,f[pairs].mean(axis=1))
    return dict(r_um=r,V_MHz=S.blockade*(D/r)**6,**dict(zip(NAMES,coefficients)),
                **{'f'+str(i):v for i,v in enumerate(f)})


def model(folder=OUT):
    rows=read(folder/'gate_map.csv')
    r=np.array([float(row['r_um']) for row in rows])
    np.testing.assert_allclose(r,RS)
    return CubicSpline(r,[[float(x[k]) for k in NAMES] for x in rows],extrapolate=False)


def build(resume=False):
    OUT.mkdir(exist_ok=True)
    ref=coherent(S,P,N)
    assert abs(ref['z_rad']-Z)<1e-9 and abs(laser_cost(S,P,N)[1]-LASER)<1e-9
    (OUT/'gate_config.json').write_text(json.dumps(dict(B_G=B0,rabi_MHz=S.f,site_um=D,steps=320,
        gate_us=TG,blockade_MHz=S.blockade,z_rad=Z,laser_penalty=LASER,offsets_cd_MHz=COORDS,
        field=vars(S),control=vars(P)),indent=2))
    rows=read(OUT/"gate_map.csv") if resume else []
    todo=[r for r in RS if r not in {float(x["r_um"]) for x in rows}]
    with ProcessPoolExecutor(8) as pool:
        for row in pool.map(fit,todo):
            rows.append(row)
            if len(rows)%8==0 or len(rows)==len(RS):
                save(OUT/'gate_map.csv',sorted(rows,key=lambda a:float(a['r_um'])))
                print(len(rows),'of',len(RS),row['r_um'],row['base'],flush=True)


if __name__=='__main__':
    import sys
    build("--resume" in sys.argv)
