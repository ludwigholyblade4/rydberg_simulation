"""87Rb 53S1/2 or 70S1/2, 10.8 G. Local loss-resolved clock-state channel, us, MHz."""
from bias_field import (np,ROOT,setup,replace,split,slope,dressing,BLUES,FB,FREQ,SPEC,weights,save,read,ProcessPoolExecutor,transition)
from eight import (BLOCK,DIAG,I,J,BE,CODE,wave,single,columns,z_phase,target,choi,decay_map,damp,pieces)
from gate import Pulse,TAU
from tune8 import tune,coherent,pulse
from laser_noise import fields,gaussian_trace
from thermal_scan import Trap,normals,K
from scipy.interpolate import CubicSpline
import json,sys
from functools import lru_cache
from pathlib import Path

import os
from functools import partial
LEVEL=int(os.environ.get('CZ108_LEVEL','53'))
if LEVEL not in (53,70): raise ValueError('Expected 53 or 70')
OUT=ROOT/('cz108' if LEVEL==53 else 'cz108_70S')
OUT.mkdir(exist_ok=True)
ATOM=json.loads(((ROOT/'results' if LEVEL==53 else OUT)/'atom.json').read_text(encoding='utf-8-sig'))
if LEVEL==70:
    options=dict(hfs=ATOM['RHFS_MHz'],dia=ATOM['DIA_MHz_G2'])
    setup=partial(setup,**options)
    slope=partial(slope,**options)
    transition=partial(transition,**options)
    split=partial(split,hfs=options['hfs'])
BASE=json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8-sig'))
B=10.8
D=2.5
C=28800. if LEVEL==53 else -ATOM['C6_over_h_MHz_um6']
V=C/D**6
T0=ATOM['tau_0K_us']
TR=ATOM['tau_300K_us']
BB=1-TR/T0
# Return to 8 hyperfine/Zeeman states in the radiative part. BB exits the trap.
BR_LEAK=np.array([1/8,1/8,6/8])*(1-BB)
TRAP=Trap()
W=TRAP.widths(10.)
SD=K*W[4]
SIG_B=.001
SIG_IR=.005
EXTRA=20.-dressing(setup(B))
PAULIS={'I':np.eye(2),'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1,-1])}
LABELS=[i+j for i in PAULIS for j in PAULIS]
PM=np.stack([np.kron(a,b) for a in PAULIS.values() for b in PAULIS.values()])
NOT_R=[0,1,2,3,4,7]
N=320

def setting(edge=0,r=D,db=0.,e=True,rdec=True):
    return replace(setup(B,db),distance=D,blockade=C/r**6,edge=edge,
                   tau_r=TR if rdec else np.inf,tau_e=.110 if e else np.inf)

def step(s,dt):
    surv,transfer=decay_map(s,dt)
    transfer[:,3:]=BR_LEAK[:,None]*(-np.expm1(-dt/s.tau_r))
    return surv,transfer

def propagate(s,p,n,delta=(0.,0.),laser=None):
    # Keep a dark reservoir for OTHER GROUND STATES only. BB branches remove trace.
    rho=np.zeros((10,64,64),complex)
    rho[np.arange(10),CODE[I],CODE[J]]=1.
    dt=wave(s,p,n)[0][1]
    scale=np.sqrt(2)/(TAU*s.t2)
    half,whole=step(s,.5*dt),step(s,dt)
    rho=damp(rho,half)
    for j,u in enumerate(pieces(s,p,n,(*np.array(delta)/scale,0.),laser=laser)):
        rho=damp(u@rho@u.conj(),half if j==n-1 else whole)
    return rho

def resolve(rho,z):
    # After both drives turn off, let residual 6P decay by BE. Any terminal R is lost.
    pop=rho[DIAG].diagonal(axis1=1,axis2=2).real.mean(axis=0).reshape(8,8)
    bb=1.-pop.sum()
    after=damp(rho,(np.array([1,1,0,0,0,1,1,1.]),np.column_stack([BE]*3+[np.zeros(3)]*2)))
    c=choi(after)
    retained=pop[np.ix_(NOT_R,NOT_R)].sum()
    survive=np.trace(c).real/4.
    # U_target^dagger after the physical gate. Input index first in eight.choi.
    vec=(target(z)[None,:,None]*PM).transpose(0,2,1).reshape(16,16)
    pp=np.einsum('ki,ij,kj->k',vec.conj(),c,vec).real/16
    rloss=pop.sum()-retained
    lg=retained-survive
    f=(4*pp[0]+survive)/5
    if (abs(pp.sum()-survive)>1e-9 or min(bb,lg,rloss,pp.min())< -1.e-8 or
            np.linalg.eigvalsh(c).min() < -1.e-8):
        raise ValueError((pp,bb,lg,rloss))
    return np.array([1-f,bb,rloss,lg,*pp[1:]])*1.e6

KEY=['infidelity','BBR','residual_R','leakage',*LABELS[1:]]
def packed(v):
    p=v[4:].sum()
    return dict(zip(KEY,v))|dict(loss=v[1]+v[2],Pauli=p,Pauli_Haar=.8*p,
                  Z_only=sum(v[KEY.index(k)] for k in ['IZ','ZI','ZZ']),F_pct=100-v[0]*1e-4)

def design(name,edge,p):
    s=setting(edge)
    a=coherent(s,p,960)
    w=columns(s,p,960)
    aa,b,c,d=np.diag(w[[0,1,7,8]])
    phi=float(np.angle(-aa*d/(b*c)))
    return dict(name=name,edge_ns=edge*1e3,**vars(p),**a,phase_err_rad=phi)

def prep(edge):
    s=setting(edge)
    p=tune(s,320,iterations=6)
    return design('edge%d'%round(edge*1000),edge,p)

def pulse_from(row):
    return Pulse(**{k:float(row[k]) for k in vars(Pulse())})

def prepare():
    rows=[design('original',0.,Pulse()),design('initial20',.02,Pulse(**BASE['calibrated'])),
          design('original20',.02,Pulse()),design('original80',.08,Pulse())]
    if LEVEL==70:
        prev=next(r for r in read(ROOT/'cz108/design.csv') if r['name']=='edge60')
        rows.append(design('same60',.06,pulse_from(prev)))
    with ProcessPoolExecutor(8) as pool:
        rows+=list(pool.map(prep,np.arange(0.,.130,.01)))
    save(OUT/'design.csv',rows)
    for row in rows:
        print(row['name'],round(row['duration_ns'],3), round((1-row['fidelity'])*1e6,2),row['phase_err_rad'])

@lru_cache(None)
def params(name):
    row=next(r for r in read(OUT/'design.csv') if r['name']==name)
    return float(row['edge_ns'])*.001,pulse_from(row),float(row['z_rad'])

def solve(name,r=D,n=N,db=0.,delta=(0.,0.),ir=0.,laser=None,e=True,rdec=True):
    edge,p,z=params(name)
    s=setting(edge,r,db,e,rdec)
    if ir:
        assert laser is None
        laser=fields(np.array([0,ir,0,0]),EXTRA)
    rho=propagate(s,p,n,delta,laser)
    return resolve(rho,z)

def radii():
    if LEVEL==70:
        # The V~30 MHz resonance is now in the far tail. Resolve the
        # V~7800 MHz crossing of the extrapolated scalar model separately.
        return np.unique(np.round(np.r_[1.5,1.8,1.95,2.03,2.08,2.12,2.14,
              np.arange(2.15,2.24,.002),np.arange(2.24,2.34,.02),
              np.arange(2.34,3.4,.04),D,np.arange(3.4,4.6,.1),
              4.65,4.72,4.78,4.85,4.95,5.05,5.15,5.25,5.35,5.45,5.55,5.7,6.,6.5],6))
    return np.unique(np.round(np.r_[1.5,1.7,1.85,np.arange(1.95,2.68,.04),D,
             np.arange(2.68,2.92,.015),np.arange(2.92,3.50,.01),
             np.arange(3.50,3.82,.02),np.arange(3.82,4.4,.05),4.5,4.7,5.,5.5,6.5],6))

def worker(job):
    name,r,mode=job
    if mode=='quiet': v=solve(name,r)
    elif mode=='total':
        # Symmetric two-point quadrature for IR power, and for each independent
        # common and differential velocity component. Exchange symmetry removes one sign.
        a=SD/np.sqrt(2.)
        v=np.mean([solve(name,r,delta=(a*(i+1),a*(i-1)),ir=k*SIG_IR)
                       for k in (-1,1) for i in (-1,1)],axis=0)
    else: raise ValueError(mode)
    return dict(name=name,r_um=r,mode=mode,**packed(v))

def build(names,modes):
    jobs=[(name,r,m) for m in modes for name in names for r in radii()]
    with ProcessPoolExecutor(8) as pool:
        idx=0
        for row in pool.map(worker,jobs):
            if idx==0: rows=[]
            rows.append(row)
            idx=(idx+1)%len(radii())
            if idx==0:
                save(OUT/(row['name']+'_'+row['mode']+'.csv'),rows)
                print(row['name'],row['mode'],len(rows),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prep': prepare()
    if sys.argv[1]=='build': build(sys.argv[3:],sys.argv[2].split(','))
