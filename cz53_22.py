"""Recalculate the 87Rb 53S1/2 CZ channel at 2.2 um, retaining the old controls."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
os.environ['CZ108_LEVEL']='53'

from dataclasses import asdict, replace
from pathlib import Path
import json, sys
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
import cz53_smooth as sm
from cz53_smooth import c,symmetrical
from smooth_results import distribution,phase_modes,lost
from cz108_results import event,readv

D=2.2
OUT=c.ROOT/'cz53_22'
FIXED=['original','edge60','cap25']
NAMES=FIXED+['edge60_fit']
N=c.N

def setup(edge=0.,r=D,**kw):
    return replace(c.setting(edge,r,**kw),distance=D)

def old(name):
    if name=='cap25':
        return sm.control(name)[1:]
    return c.params(name)

def prepare():
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((c.OUT/'config.json').read_text(encoding='utf-8-sig'))
    s=setup()
    assert c.LEVEL==53 and (s.blue,s.ir,s.delta)==(237.,303.,7800.)
    assert cfg['trap']==asdict(c.TRAP) and cfg['B_G']==c.B and cfg['steps']==N
    assert cfg['T_axial_uK']==cfg['T_radial_uK']==10
    assert cfg['C_MHz_um6']==c.C and cfg['IR_power_rms']==c.SIG_IR
    assert np.allclose([cfg['rabi_MHz'],cfg['split_MHz'],cfg['sigmaD_kHz'],cfg['tau_room_us']],
                       [s.f,s.split,c.SD*1e3,s.tau_r])
    cfg.update(site_um=D,blockade_MHz=s.blockade)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    designs={}
    for name in NAMES:
        if name in FIXED:
            edge,p,z=old(name)
        else:
            edge=.060
            p=c.tune(setup(edge),n=N,iterations=6)
            z=None
        s=setup(edge)
        w=c.columns(s,p,960)
        aa,b,cc,dd=np.diag(w[[0,1,7,8]])
        znom=c.z_phase(w)
        if z is None: z=znom
        designs[name]=dict(edge_us=edge,pulse=asdict(p),z_rad=float(z),z_nominal_rad=float(znom),
            phase_error_rad=np.angle(-aa*dd/(b*cc)),duration_ns=1e3*c.wave(s,p,N)[0][-1])
    (OUT/'design.json').write_text(json.dumps(designs,indent=2)+'\n',encoding='utf8')
    design.cache_clear()
    print('D, V',D,s.blockade,flush=True)

@lru_cache(None)
def design(name):
    path=OUT/('thermal/design.json' if name.endswith('_thermal') else 'design.json')
    return json.loads(path.read_text(encoding='utf8'))[name]

def control(name):
    cfg=design(name)
    pulse=(sm.Smooth if name=='cap25' else c.Pulse)(**cfg['pulse'])
    return cfg['edge_us'],pulse,cfg['z_rad'],cfg['z_nominal_rad']

def variants(name):
    return [name,name+'_z'] if name in FIXED else [name]

def solve(job):
    name,r,kind,param=job
    edge,p,z,znew=control(name)
    delta=(0.,0.)
    laser=None
    db=0.
    n=N
    if kind=='joint':
        i,k=param
        a=c.SD/np.sqrt(2)
        delta=(a*(i+1),a*(i-1))
        if k: laser=c.fields(np.array([0,k*c.SIG_IR,0,0]),c.EXTRA)
    elif kind=='field': db=param*c.SIG_B
    elif kind=='phase': laser=c.fields(param,c.EXTRA)
    elif kind=='check': n=param
    elif kind not in ['quiet','coherent','e_only']: raise ValueError(kind)
    s=setup(edge,r,db=db,e=kind!='coherent',rdec=kind not in ('coherent','e_only'))
    rho=c.propagate(s,p,n,delta,laser)
    return np.stack([c.resolve(rho,zz) for zz in ([z,znew] if name in FIXED else [z])])

def calc(pool,jobs):
    return symmetrical(np.array(list(pool.map(solve,jobs))))

def grid():
    return np.unique(np.r_[sm.grid(D),D,1.875,1.925,2.175,2.225,2.275])

def sparse():
    return np.unique(np.r_[sm.sparse(D),D,1.9,2.03,2.15,2.19,2.23,2.27,2.31,2.43])

def save_curves(name,mode,r,v):
    for j,tag in enumerate(variants(name)):
        c.save(OUT/f'{tag}_{mode}.csv',[dict(r_um=x,**c.packed(y)) for x,y in zip(r,v[:,j])])

def scan(pool,name):
    x=grid()
    q=calc(pool,[(name,r,'quiet',None) for r in x])
    save_curves(name,'quiet',x,q)
    print(name,'nominal ppm',q[x==D,:,0],flush=True)
    j=sparse()
    vals=calc(pool,[(name,r,'joint',(i,k)) for r in j for k in (0,-1,1) for i in (-1,1)])
    vals=vals.reshape(len(j),6,len(variants(name)),-1)
    save_curves(name,'doppler',j,vals[:,:2].mean(1))
    save_curves(name,'total',j,vals[:,2:].mean(1))
    print(name,'3D grid',len(x),len(j),flush=True)

def noise(pool,name):
    modes,fraction=phase_modes(np.linspace(0,design(name)['duration_ns']*.001,N+1))
    jobs=[(name,D,k,None) for k in ('coherent','e_only','quiet')]
    jobs.extend((name,D,'field',i) for i in (-1,1))
    for k in (2,3):
        for mode in modes:
            a=np.zeros((4,N))
            a[k]=mode
            jobs.extend((name,D,'phase',i*a) for i in (-1,1))
    v=calc(pool,jobs)
    for j,tag in enumerate(variants(name)):
        y=v[:,j]
        rows=[]
        def add(key,value,m=1,frac=1.):
            rows.append(dict(source=key,modes=m,fraction=frac,**dict(zip(c.KEY,value))))
        for key,a in zip(('coherent','e_only','both'),y[:3]): add(key,a)
        add('field',y[3:5].mean(0)-y[2])
        for key,vs in zip(('phase420','phase1013'),np.split(y[5:],2)):
            add(key,.5*(vs-y[2]).sum(0),len(modes),fraction)
        c.save(OUT/f'{tag}_noise.csv',rows)
    rs=[D,2.5,3.12,3.30]
    checks=calc(pool,[(name,r,'check',n) for r in rs for n in (N,2*N,4*N)])
    checks=checks.reshape(len(rs),3,len(variants(name)),-1)
    for j,tag in enumerate(variants(name)):
        c.save(OUT/f'{tag}_convergence.csv',[dict(r_um=r,ppm320=a,ppm640=b,ppm1280=d,diff_ppm=a-d)
                  for r,(a,b,d) in zip(rs,checks[:,:,j,0])])
    print(name,'field, phase, convergence done',flush=True)

def run():
    prepare()
    with ProcessPoolExecutor(8) as pool:
        for name in ['original','edge60','edge60_fit','cap25']:
            scan(pool,name)
            noise(pool,name)

if __name__=='__main__': run()
