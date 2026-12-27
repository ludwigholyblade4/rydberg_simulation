"""53S1/2 smooth-amplitude CZ. Time in us, H/h in MHz, phase in rad."""
import os
for key in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CZ108_LEVEL"]="53"

from dataclasses import dataclass, asdict
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import least_squares
import cz108 as c
from eight import wave,single,columns,pieces
from tune8 import coherent,tune,residual

OUT=c.ROOT/'cz53_smooth'
OUT.mkdir(exist_ok=True)
TAU=2*np.pi
CYC=1.207
HALF=np.pi*CYC
PEAK=32.7403-31.1404
S=c.setting()
HIGH=PEAK*S.ir

def ratio(x):
    return 32.7403-31.1404*np.cosh(.2668*x)**.1131

def ac(env):
    """Leading Stark correction at the *programmed*, noiseless fields."""
    return single(S,env,0.)[:,5,5]

@dataclass(frozen=True)
class Smooth:
    blue: float=HIGH
    stretch: float=1.
    linear: float=-.9491
    B: float=TAU*.2503
    lam: float=.9372

    @property
    def f0(self):
        return self.blue/PEAK*S.ir/(2*S.delta)

    @property
    def duration(self):
        return CYC*self.stretch/self.f0

    @property
    def carrier(self):
        return ac(np.array([self.blue/PEAK/S.blue]))[0]

    def phase(self,x):
        return self.linear*x+self.B*np.tanh(self.lam*x)

    def rate(self,x):
        return self.carrier+CYC/self.duration*(self.linear+
                   self.B*self.lam/np.cosh(self.lam*x)**2)

    def sample_wave(self,s,n):
        # Keep the printed endpoints when adjusting T. Do not also add the
        # old envelope-dependent Stark compensation to the laboratory phase.
        t=np.linspace(0,self.duration,n+1)
        x=np.linspace(-HALF,HALF,n+1)
        mid=(x[:-1]+x[1:])/2
        env=self.blue/(PEAK*s.blue)*ratio(mid)
        return t,x,env,self.rate(mid)-ac(env)

def calibrate(d,blue,n=160):
    s=c.setting(r=d)
    x0=np.array([1.,-.9491,TAU*.2503,.9372])
    def fun(x):
        p=Smooth(blue,*x)
        r=residual(s,p,n)
        return np.r_[r,.003*(x-x0)]
    res=least_squares(fun,x0,diff_step=5e-5,gtol=1e-7,max_nfev=30,
            bounds=([.82,-2.5,.4,.45],[1.4,.1,4.,2.0]))
    return Smooth(blue,*res.x)


from cz108_average import symmetrical

def design(job):
    name,d,blue=job
    edge=0. if blue else .06
    s=c.setting(edge,d)
    if blue:
        p=calibrate(d,blue)
    else:
        p=tune(s,n=320,iterations=6)
    info=coherent(s,p,960)
    return dict(name=name,d=d,edge=edge,pulse=asdict(p),**info)

@lru_cache(None)
def control(name):
    return load_controls()[name]

@lru_cache(None)
def load_controls():
    rows=json.loads((OUT/'design.json').read_text())
    return {r['name']:(r['d'],r['edge'],(c.Pulse if r['edge'] else Smooth)(**r['pulse']),r['z_rad']) for r in rows}

def solve(name,r=None,n=c.N,db=0.,delta=(0.,0.),ir=0.,laser=None,e=True,rdec=True):
    d,edge,p,z=control(name)
    s=c.setting(edge,d if r is None else r,db,e,rdec)
    if ir:
        assert laser is None
        laser=c.fields(np.array([0,ir,0,0]),c.EXTRA)
    return c.resolve(c.propagate(s,p,n,delta,laser),z)

def grid(d):
    x=c.radii()
    if d<2.5:
        x=np.unique(np.r_[1.1,1.3,1.4,1.55,1.6,1.65,1.75,1.8,1.9,2.,x])
    return x

def sparse(d):
    x=grid(d)
    return np.unique(np.r_[x[x<2.68][::2],x[(x>=2.68)&(x<3.5)][::2],x[x>=3.5][::3],d,x[-1]])

def job_solve(job):
    name,r,mode=job
    if mode=='quiet':
        return solve(name,r)
    i,sign=mode
    a=c.SD/np.sqrt(2.)
    return solve(name,r,delta=(a*(i+1),a*(i-1)),ir=sign*c.SIG_IR)

def scan(pool,name):
    d=control(name)[0]
    for mode in ('quiet','combined'):
        x=grid(d) if mode=='quiet' else sparse(d)
        sub=['quiet'] if mode=='quiet' else [(i,k) for k in (0,-1,1) for i in (-1,1)]
        data=np.array(list(pool.map(job_solve,[(name,r,q) for r in x for q in sub])))
        data=symmetrical(data.reshape(len(x),len(sub),-1))
        for label,vs in ([('quiet',data[:,0])] if mode=='quiet' else
                          [('doppler',data[:,:2].mean(1)),('total',data[:,2:].mean(1))]):
            c.save(OUT/f'{name}_{label}.csv',[dict(r_um=r,**c.packed(v)) for r,v in zip(x,vs)])
            print(name,label,len(x),'nominal ppm',vs[np.argmin(abs(x-d)),0],flush=True)

DESIGNS=[('cap25',2.5,S.blue),('high25',2.5,HIGH),('cap20',2.,S.blue),
         ('high20',2.,HIGH),('edge20um',2.,None),
         ('ref25',2.5,S.blue*PEAK),('ref20',2.,S.blue*PEAK)]

def run_scan():
    with c.ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(design,DESIGNS))
        (OUT/'design.json').write_text(json.dumps(rows,indent=2)+'\n')
        for r in rows:
            print(r['name'],r['duration_ns'],r['fidelity'],flush=True)
        for name,_,_ in DESIGNS:
            scan(pool,name)
