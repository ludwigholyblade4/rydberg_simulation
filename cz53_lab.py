
"""Two-trap 87Rb 53S CZ calculation, using the Dec 24 lab parameter sheet.
Hamiltonians in MHz (H/h), time in us, distances in um and fields in G.
"""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
os.environ['CZ108_LEVEL']='53'
import json,sys
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq, minimize_scalar, least_squares
from scipy.interpolate import CubicSpline
from scipy.special import ndtri
from scipy.stats import qmc
import cz108 as c
import eight as e
import bias_field as bf
from thermal_scan import Trap
from laser_noise import Fields
from cz108_results import event, readv
from gate import TAU
OUT=c.ROOT/'cz53_lab'
OUT.mkdir(exist_ok=True)
D,B,V0=2.2,10.8,269.50
RABI=4.194
RAW_B=np.array([2.25,278.8,463.5])
RAW_I=np.array([64.4,142.4,103.9])
DET=np.array([8745.5,8804.,8890.2])
KB_EFF=1/.4203056-1/1.014777
T0,TR=155.,73.
RIN=.00175
B_RMS=.001
SIG=.14933
SAMPLE=.0008
LEVELS=bf.levels(B,0.)
EV,ROT=np.linalg.eigh(bf.E0+LEVELS[4])
ROT=ROT*np.sign(ROT.T@LEVELS[2])
P0,P1,PR,PQ=[ROT.T@k for k in LEVELS[:4]]
# At 10.8 G all three products connecting |1> to |r+> have the same sign.
assert np.all(P1*PR>0)
G0_REL=P0/np.linalg.norm(P1)
Q_REL=PQ/np.linalg.norm(PR)
BASE=e.Setup()
@dataclass(frozen=True)
class Lab(e.Setup):
    applied:float=B
    det_error:float=0.
    @property
    def f(self):
        return RABI

    def field_terms(self,h,env,b,ir):
        # The previous API starts in the zero-field F basis. Replace its terms
        # by the three measured finite-B eigenchannels; keep its laser offsets.
        db=self.applied-B
        prog=BLUE**2/(3*self.delta)*env**2-self.ir**2/(4*self.delta)
        ramp=h[:,5,5]+prog+SHIFT_I-SHIFT_B*env**2
        carrier=h[:,2,2]-self.delta+51+prog+SHIFT_I-SHIFT_B*env**2
        h[:,2:5,2:5]=np.diag(DET+self.det_error)
        if db:
            h[:,2:5,2:5]+=ROT.T@(bf.levels(self.applied,0.)[4]-LEVELS[4])@ROT
            h[:,0,0]-=bf.clock(self.applied)-bf.clock(B)
            ramp+=bf.transition(self.applied,0.)-bf.transition(B,0.)
        h[:,range(2,5),range(2,5)]+=carrier[:,None]
        h[:,5,5]=ramp
        h[:,6,6]=ramp-self.split
        for idx,scale,vec in ((0,b,G0_REL),(1,b,BUNIT),(5,ir,IUNIT),(6,ir,Q_REL)):
            h[:,2:5,idx]=h[:,idx,2:5]=np.asarray(scale)[...,None]*vec/2

# Match the minimum avoided-crossing gap of the driven atom. Fit one common
# overlap factor on the two field amplitudes, preserving the measured ratio.
def gap(scale):
    b,ir=scale*RAW_B,scale*RAW_I
    h=np.diag([-BASE.hyperfine,0.,*DET,0.,-bf.split(B,0.)])
    for k,vec in [(0,np.linalg.norm(b)*G0_REL),(1,b),(5,ir),(6,np.linalg.norm(ir)*Q_REL)]:
        h[2:5,k]=h[k,2:5]=vec/2
    def split_at(x):
        H=h.copy()
        H[range(2,7),range(2,7)]+=x
        v=np.linalg.eigvalsh(H)
        return v[3]-v[2]
    m=minimize_scalar(split_at,bounds=(-15.,2.),method='bounded',options={'xatol':1.e-8})
    return m.fun,m.x

SCALE=brentq(lambda t:gap(t)[0]-RABI,.7,1.1)
BB,II=RAW_B*SCALE,RAW_I*SCALE
BLUE,IR=np.linalg.norm(BB),np.linalg.norm(II)
BUNIT,IUNIT=BB/BLUE,II/IR
SHIFT_B,SHIFT_I=np.sum(BB**2/DET)/4,np.sum(II**2/DET)/4
def setup(r=D,db=0.,de=0.,scatter=True,decay=True):
    return Lab(blue=BLUE,ir=IR,delta=DET[1],split=bf.split(B+db,0.),blockade=V0*(D/r)**6,
        distance=D,tau_r=TR if decay else np.inf,tau_e=.110 if scatter else np.inf,
        applied=B+db,det_error=de)

@dataclass(frozen=True)
class Control:
    duration:float
    amp:float
    ratio:float
    phi0:float
    bias:float
    edge:float
    def sample_wave(self,s,n):
        t=np.linspace(0,self.duration,n+1)
        mid=(t[:-1]+t[1:])/2
        u=np.minimum(mid,self.duration-mid)
        if self.edge:
            # Half-Blackman optical field as in the 60 ns comparison.
            x=np.pi*np.minimum(u/self.edge,1)
            a=.42-.5*np.cos(x)+.08*np.cos(2*x)
        else:
            # Slew-limited optical power with quadratic ends, 10-90% in 20 ns.
            a=np.sqrt(intensity(u))
        angle=np.r_[0.,np.cumsum(a)*TAU*s.f*t[1]]
        chirp=-self.amp*self.ratio*s.f*a*np.sin(self.ratio*(angle[:-1]+angle[1:])/2-self.phi0)+self.bias
        return t,angle,a,chirp

def intensity(t,rounding=.002):
    x=np.clip(t,0,.025+rounding)
    y=.025+rounding-x
    return np.where(x<rounding,x*x/(.05*rounding),
                    np.where(y<rounding,1-y*y/(.05*rounding),(x-.5*rounding)/.025))

def make(duration,edge,x,n):
    a,k,offset=x
    p=Control(duration,a,k,0.,offset,edge)
    area=p.sample_wave(setup(),n)[1][-1]
    return replace(p,phi0=k*area/2-1.5*np.pi)

def fit(duration,edge,n=320):
    def fun(x):
        p=make(duration,edge,x,n)
        w=e.columns(setup(),p,n)
        a,b,cc,d=np.diag(w[[0,1,7,8]])
        leak=np.array([w[5,1]/b,w[12,3]/d,w[6,1]/b,w[13,3]/d])/np.sqrt(2)
        return np.r_[leak.real,leak.imag,np.angle(-a*d/b/cc)/np.sqrt(20)]
    result=least_squares(fun,[.70,1.045,.03],bounds=([.25,.7,-2.],[1.4,1.5,2.]),
                       diff_step=2e-5,max_nfev=28,gtol=1e-8)
    return make(duration,edge,result.x,n)
def nominal(p,n=960):
    w=e.columns(setup(),p,n)
    z=e.z_phase(w)
    sub=w[[0,1,7,8]]
    a,b,cc,d=np.diag(sub)
    f=(np.linalg.norm(sub)**2+abs(e.target(z).conj()@np.diag(sub))**2)/20
    return dict(z_rad=z,virtual_z_rad=-z,err_ppm=(1-f)*1e6,
                conditional_err_rad=np.angle(-a*d/b/cc),area_cycles=p.sample_wave(setup(),n)[1][-1]/TAU)

# Conditional length-64 channel with the lab lifetime and blackbody branching.
def propagate(s,p,n,delta=(0.,0.),laser=None):
    rho=np.zeros((10,64,64),complex)
    rho[np.arange(10),e.CODE[e.I],e.CODE[e.J]]=1.
    dt=p.duration/n
    def step(dt):
        surv,transfer=e.decay_map(s,dt)
        transfer[:,3:]=np.array([[1.],[1.],[6.]])/8*(TR/T0)*(-np.expm1(-dt/s.tau_r))
        return surv,transfer
    half,whole=step(dt*.5),step(dt)
    rho=e.damp(rho,half)
    scale=np.sqrt(2)/(TAU*s.t2)
    for i,u in enumerate(e.pieces(s,p,n,(*np.array(delta)/scale,0.),laser=laser)):
        rho=e.damp(u@rho@u.conj(),half if i==n-1 else whole)
    return rho

def design(job):
    key,t,edge,n=job
    p=fit(t,edge,n=240)
    info=nominal(p,1920)
    return dict(key=key,wave=asdict(p),steps=n,**info)
@lru_cache(None)
def load(name):
    design_file='thermal_design.json' if name=='thermal60' else 'design.json'
    row=next(a for a in json.loads((OUT/design_file).read_text()) if a['key']==name)
    return Control(**row['wave']),row['z_rad'],row['steps']

def ir_dress(p):
    def er(frac):
        h=e.single(setup(),np.zeros(1),np.zeros(1),laser=Fields(ir_field=np.sqrt(1+frac)))[0]
        w,v=np.linalg.eigh(h)
        return w[np.argmax(abs(v[5]))]
    return (er(.0001)-er(-.0001))/.0002

def solve(name,r=D,n=None,common=0.,diff=0.,ir=0.,slope=20.,db=0.,de=0.,scatter=True,decay=True,laser=None):
    p,z,n0=load(name)
    s=setup(r,db,de,scatter,decay)
    if ir:
        extra=0. if slope is None else (slope-ir_dress(p))*ir
        laser=Fields(ir_field=np.sqrt(1.+ir),extra_shift=extra)
    rho=propagate(s,p,n or n0,(common+diff,common-diff),laser)
    return c.resolve(rho,z)

def worker(job):
    name,kwargs=job
    return solve(name,**kwargs)
def parallel(pool,name,params):
    return np.array(list(pool.map(worker,[(name,kw) for kw in params])))

def radii():
    return np.unique(np.round(np.r_[.70,1.,1.2,1.35,1.45,1.5,1.55,1.6,np.arange(1.65,2.7,.04),D,
            np.arange(2.7,2.94,.015),np.arange(2.94,3.53,.008),
            np.arange(3.54,3.9,.02),np.arange(3.9,4.8,.05),4.85,5.,5.25,5.5,6.,6.5,7.5],6))

def sparse():
    r=radii()
    return np.unique(np.r_[r[r<2.7][::3],r[(r>=2.7)&(r<3.54)][::2],r[r>=3.54][::3],D,r[-1]])

# Common detuning and differential detuning (half-difference), ordinary MHz.
CSTEP=.245
DSTEP=.085
NODES=[(m,0) for m in (-3,-2,-1,1,2,3)]+[(m,1) for m in (-1,0,1)]
WAVES=[('TO',.3104,0.,512),('edge60',.360,.06,450)]

def scan(pool,name):
    r=radii()
    q=parallel(pool,name,[dict(r=x) for x in r])
    c.save(OUT/f'{name}_quiet.csv',[dict(r_um=x,**c.packed(y)) for x,y in zip(r,q)])
    print(name,'quiet',len(r),q[r==D,0],flush=True)
    x=sparse()
    chunks=[]
    for xx in np.array_split(x,4):
        v=parallel(pool,name,[dict(r=t,common=u*CSTEP,diff=d*DSTEP) for t in xx for u,d in NODES])
        chunks.append(v.reshape(len(xx),len(NODES),-1))
        print(name,'detunings',sum(len(s) for s in chunks),'/',len(x),flush=True)
    np.savez_compressed(OUT/f'{name}_response.npz',r=r,q=q,x=x,v=np.concatenate(chunks),nodes=NODES)

def noise(pool,name):
    from smooth_results import phase_modes
    p,z,n=load(name)
    modes,fraction=phase_modes(np.linspace(0,p.duration,n+1))
    jobs=[dict(scatter=False,decay=False),dict(decay=False),{}]
    for kw in (dict(ir=RIN),dict(ir=-RIN),dict(ir=RIN,slope=None),dict(ir=-RIN,slope=None),
               dict(db=B_RMS),dict(db=-B_RMS),dict(de=20.),dict(de=-20.)):
        jobs.append(kw)
    for attr in ['blue_frequency','ir_frequency']:
        for mode in modes:
            jobs.extend(dict(laser=Fields(**{attr:i*mode})) for i in [-1,1])
    vals=parallel(pool,name,jobs)
    q=vals[2]
    rows=[]
    def record(key,v):
        rows.append(dict(source=key,**dict(zip(c.KEY,v))))
    for k,v in zip(['control','e_only','both'],vals[:3]): record(k,v)
    for k,v in zip(['ir','ir_direct','B','wl20'],vals[3:11].reshape(4,2,-1)):
        record(k,v.mean(0)-q)
    for k,v in zip(['phase420','phase1013'],np.split(vals[11:],2)):
        record(k,.5*(v-q).sum(0))
    c.save(OUT/f'{name}_noise.csv',rows)
    print(name,'noise',len(modes),fraction,[round(float(x['infidelity']),2) for x in rows],flush=True)
    checks=[dict(n=a,r=r) for r in [D,2.8,3.12,3.3] for a in (n,2*n,4*n)]
    vals=parallel(pool,name,checks)
    c.save(OUT/f'{name}_convergence.csv',[dict(**kw,err_ppm=v[0]) for kw,v in zip(checks,vals)])
    spots=[dict(r=x,common=b,diff=a) for x in [1.99,2.2,2.463,2.81,3.092,3.183,3.32,3.78]
                for a,b in [(.036,.15),(-.055,-.175),(.051,.37),(-.031,-.48)]]
    vals=parallel(pool,name,spots)
    c.save(OUT/f'{name}_spots.csv',[dict(**kw,**dict(zip(c.KEY,v))) for kw,v in zip(spots,vals)])

def run():
    with ProcessPoolExecutor(8) as pool:
        d=list(pool.map(design,WAVES))
        (OUT/'design.json').write_text(json.dumps(d,indent=2)+'\n')
        print(d,flush=True)
        for name,*_ in WAVES:
            scan(pool,name)
            noise(pool,name)
if __name__=='__main__': run()
