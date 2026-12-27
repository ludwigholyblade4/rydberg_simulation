"""Longitudinal bias scan. Frequencies H/h in MHz, time us, fields G."""
from phase_graphs import (ROOT,S,P,Z,CFG,N,read,save,FR,WR,weights,spectrum,
                          response,digitize,interpolate,ProcessPoolExecutor,np)
from eight import Setup,U,W,single,columns,target,channel,metrics,wave
from tune8 import coherent,tune
from laser_noise import dressing
from dataclasses import dataclass,replace
from scipy.constants import physical_constants
from scipy.optimize import brentq
from itertools import product
import json

OUT = ROOT/'bias_results'
B0 = 8.5
MU = physical_constants['Bohr magneton in Hz/T'][0]*1e-10
GI,GG,GR = -.0009951414,2.00233113,2.00231930437
GAP = 6834.6826109
RHFS = 37100/(53-3.131252136)**3
DIA = .001535454175 # MHz/G^2, ARC radial integral (see check_bias.py)
ZG,ZR = MU*(GG-GI),MU*(GR-GI)
E0 = np.diag([S.delta-51,S.delta,S.delta+87])
MJ = 2*np.outer(U,U)+3*np.outer(W,W)-.5*np.eye(3)
ZE = MU*((4/3-GI)*MJ+GI*np.eye(3))
REF = np.linalg.inv(E0)
BASE_OMEGA = U@REF@(U+W)
FREQ,SPEC = spectrum(ROOT/'example_psd.csv')
FB = digitize(1)[0]
BLUES = [interpolate(FB,digitize(i)) for i in (1,2)]
FIELDS = [2.,3.,4.,5.,6.,7.,7.5,8.,8.5,9.,9.5,10.,11.,12.,14.,15.,16.,18.,20.,25.,30.]


def split(b,hfs=RHFS):
    return np.hypot(hfs,ZR*b)


def clock(b):
    return np.hypot(GAP,ZG*b)


def transition(b,hfs=RHFS,dia=DIA):
    # Relative to the excitation in zero field, upper mF=0 branch in both manifolds.
    return .5*(split(b,hfs)-hfs-clock(b)+GAP)+dia*b*b


def levels(b,hfs=RHFS):
    g = ZG*b/clock(b)
    x,y = np.sqrt(1+g),np.sqrt(1-g)
    a = .5*np.arctan2(hfs,ZR*b)
    return (y*U-x*W,x*U+y*W,np.cos(a)*U+np.sin(a)*W,
            -np.sin(a)*U+np.cos(a)*W,ZE*b-.5*(clock(b)-GAP)*np.eye(3))


@dataclass(frozen=True)
class Bias(Setup):
    applied: float=B0
    nominal: float=B0
    lock: float=B0
    hfs: float=RHFS
    dia: float=DIA

    def field_terms(self,h,env,b,ir):
        # In the 6P hyperfine basis with mF=1. Keep all three intermediate states.
        g0,g1,r,q,m = levels(self.applied,self.hfs)
        _,gref,rref,_,mr = levels(self.nominal,self.hfs)
        inv = np.linalg.inv(E0+mr)
        gain = BASE_OMEGA/(rref@inv@gref)
        # Apply the field-dependent change of the leading light shift only.
        _,gl,rl,_,ml = levels(self.lock,self.hfs)
        il = np.linalg.inv(E0+ml)
        al = BASE_OMEGA/(rl@il@gl)
        correction = (self.ir**2*(rl@il@rl-U@REF@U)
                 -(env*self.blue)**2*(al**2*(gl@il@gl)-(U+W)@REF@(U+W)))/4
        h[:,2:5,2:5] += m
        for j,v in enumerate([g0,g1,r,q]):
            c = (b*gain if j<2 else ir)
            k = [0,1,5,6][j]
            h[:,2:5,k] = h[:,k,2:5] = np.asarray(c)[...,None]*v/2
        h[:,range(2,7),range(2,7)] += correction[:,None]
        # Frequency retuning is on the IR beam, with 420 carrier held near original.
        h[:,[5,6],[5,6]] += transition(self.applied,self.hfs,self.dia)-transition(self.lock,self.hfs,self.dia)
        h[:,0,0] -= clock(self.applied)-clock(self.nominal)


def setup(b,noise=0.,lock=None,hfs=RHFS,dia=DIA):
    return Bias(**(vars(S)|dict(split=split(b+noise,hfs))),nominal=b,applied=b+noise,hfs=hfs,dia=dia,
                lock=b if lock is None else lock)


def fidelity(s,p,z,n):
    m=columns(s,p,n)[[0,1,7,8]]
    return (np.linalg.norm(m)**2+abs(target(z).conj()@np.diag(m))**2)/20


def average(s,p,z,n,order=2):
    # Site exchange leaves the Haar average invariant.
    nd,w=np.polynomial.hermite.hermgauss(order)
    total=0.
    for i,j,k in product(range(order),repeat=3):
        if i>j:
            continue
        rho,_=channel(s,p,n,np.sqrt(2)*nd[[i,j,k]])
        m=metrics(rho,z)
        if m['trace_error']>1e-8 or m['choi_min'] < -1e-8:
            raise ValueError(m)
        total+=m['fidelity']*(1+(i!=j))*w[i]*w[j]*w[k]/np.pi**1.5
    return total


def laser_cost(s,p,n):
    f=np.unique(np.r_[FB,FREQ])
    k=response(s,p,n,f,CFG['ir_slope_MHz']-dressing(s))
    other=np.sum(k[[0,1,3]][:,np.searchsorted(f,FREQ)]*weights(FREQ,SPEC[[0,1,3]]))
    return [other+np.sum(k[2,np.searchsorted(f,FB)]*weights(FB,psd)) for psd in BLUES]


def dressed(b,noise,hfs=RHFS,dia=DIA):
    s=setup(b,noise,hfs=hfs,dia=dia)
    h=single(s,np.zeros(1),np.zeros(1))[0]
    e,v=np.linalg.eigh(h)
    return e[np.argmax(abs(v[5]))]


def slope(b,hfs=RHFS,dia=DIA):
    return (dressed(b,.001,hfs,dia)-dressed(b,-.001,hfs,dia))/.002


def t2(b,rms_mG=0.,graph=2,light=True):
    # Both laser phases sampled at the ideal Ramsey pulses. IR RIN only for IR on.
    a=slope(b) if light else (transition(b+.001)-transition(b-.001))/.002
    def logloss(t):
        x=np.pi*t*1e-6
        return ((t/S.t2)**2+t/(2*S.tau_r)+2*(np.pi*t*a*rms_mG*.001)**2
                +2*np.sin(x*FREQ)**2@(weights(FREQ,SPEC[3])+(WR if light else 0))
                +2*np.sin(x*FB)**2@weights(FB,BLUES[graph-1]))
    return brentq(lambda t:logloss(t)-1,0,10)


def study(job):
    b,opt=job
    s=setup(b)
    p=tune(s) if opt else P
    design=coherent(s,p,N)
    z=design['z_rad']
    avg=average(s,p,z,N)
    cost=laser_cost(s,p,N)
    _,g,r,_,m=levels(b)
    gain=BASE_OMEGA/(r@np.linalg.inv(E0+m)@g)
    row=dict(B_G=b,retuned_pulse=opt,split_MHz=s.split,blue_gain=gain,
             carrier_shift_MHz=transition(b)-transition(B0),slope_MHz_G=slope(b),
             **vars(p),**design,background_pct=100*avg,
             CZ1_pct=100*(avg-cost[0]),CZ2_pct=100*(avg-cost[1]))
    for label,mg in [('zero',0.),('1mG',1.),('10mG',10.),('30mG',30.),('rel1e3',b)]:
        delta=0. if not mg else design['fidelity']-np.mean(
            [fidelity(setup(b,i*mg*.001),p,z,N) for i in [-1,1]])
        row['cost_'+label+'_ppm']=delta*1e6
        row['CZ2_'+label+'_pct']=row['CZ2_pct']-100*delta
        row['T2_'+label+'_us']=t2(b,mg)
    row['T2_IRoff_10mG_us']=t2(b,10.,light=False)
    row['T2_1_zero_us']=t2(b,graph=1)
    return row


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for opt in [False,True]:
            rows=[]
            for row in pool.map(study,[(b,opt) for b in FIELDS]):
                rows.append(row)
                print(opt,row['B_G'],row['CZ2_pct'],row['T2_10mG_us'],flush=True)
                save(OUT/('tuned.csv' if opt else 'scan.csv'),rows)
