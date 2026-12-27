"""Thermal Wigner sampling of two released 87Rb atoms. See 温度与关镊CZ.md.
Lengths um, velocities um/us, times us, frequencies MHz and temperatures microkelvin.
"""
from thermal_gate import (S,TG,ROOT,OUT,CFG,save,np,model,RS,D,LASER,ProcessPoolExecutor)
from magnetic_ramsey import background
from scipy.constants import h,hbar,atomic_mass,Boltzmann
from scipy.stats import qmc
from scipy.special import ndtri
from scipy.optimize import brentq
import argparse,json
from dataclasses import dataclass,asdict

M=86.90918053*atomic_mass
KB=Boltzmann*1e-6
K=1/.420-1/1.013
SIG=CFG['other_local_kHz']*.001
TEMPS=[0,.25,.5,1,2,3,4,5,6,7.5,10,12,15,20,25,30,40,50]
AXES={'radial':1}


@dataclass(frozen=True)
class Trap:
    waist:float=1.
    wavelength:float=.850
    depth:float=5.
    @property
    def u(self):
        return self.depth*1e6*h/KB
    @property
    def zr(self):
        return np.pi*self.waist**2/self.wavelength
    @property
    def omega(self):
        return np.sqrt(self.u*KB/M)*np.array([2/self.waist,2/self.waist,np.sqrt(2)/self.zr])
    def widths(self,temp):
        if temp<0:
            raise ValueError('Require T >= 0')
        # Thermal Wigner variances for the axial and radial oscillators.
        zero=hbar*1e6*self.omega/(2*KB)
        teff=zero if temp==0 else zero/np.tanh(zero/temp)
        vel=np.sqrt(teff*KB/M)
        return np.r_[vel/self.omega,vel]
    def potential(self,pos):
        # Negative single-beam potential, zero at infinity (uK).
        x,y,z=pos
        scale=1+(z/self.zr)**2
        return -self.u/scale*np.exp(-2*(x*x+y*y)/(self.waist**2*scale))
    def energy(self,atom,t):
        v=atom[3:]
        return .5*M/KB*np.sum(v*v,axis=0)+self.potential(atom[:3]+t*v)


def normals(power,seed,dim=12):
    return ndtri(qmc.Sobol(dim,scramble=True,seed=seed).random_base2(power)).T.copy()


def release(trap,w,g):
    x=g*w[:,None]
    start=trap.energy(x,0)
    end=trap.energy(x,TG)
    return x,start<0,end<0,end-start


def rare_loss(trap,w,g,temp):
    # Estimate single-atom escape numerator using a broader Gaussian for rare events.
    scale=np.clip(np.sqrt(trap.u/(6*max(temp,.5))),1.,6.)
    x,initial,after,_=release(trap,w*scale,g)
    escaped=initial & (~after)
    mask=(w>0)
    weight=scale**int(mask.sum())*np.exp(-.5*(scale**2-1)*np.sum(g[mask][:,escaped]**2,axis=0))
    return weight.sum()/initial.size


def separation(x,y,t):
    a=y[:3]-x[:3]+t*(y[3:]-x[3:])
    a[0]+=D
    return np.sqrt((a*a).sum(axis=0))


def moments(u,v,sigma=SIG):
    # Analytic expectation over two additional independent Gaussian detunings.
    c2=((u+v)/2)**2
    d2=((u-v)/2)**2
    q=sigma**2/2
    return np.stack([np.ones_like(c2),c2+q,d2+q,c2*c2+6*q*c2+3*q*q,
                     (c2+q)*(d2+q),d2*d2+6*q*d2+3*q*q],axis=-1)


def nonmotional(t,light=True):
    # Replace, do not add to, the former 5 uK Doppler + local term.
    return np.exp(-background(t,light)+(t/S.t2)**2-2*(np.pi*SIG*t)**2)


def ramsey(trap,x,axis,light,only=False):
    # Atom sample already conditioned on initial binding. C=|<exp(i k v t)>|.
    # Inversion symmetry makes the sine part vanish in the infinite ensemble.
    v=2*np.pi*K*x[axis+3]
    def c(t,recap):
        z=np.cos(v*t)
        if recap:
            z*=trap.energy(x,t)<0
        return z.mean()*nonmotional(t,light)
    t=brentq(lambda t:c(t,False)-1/np.e,0,25,xtol=2e-6)
    if only:
        return t
    observed=brentq(lambda t:c(t,True)-1/np.e,0,25,xtol=2e-5)
    return t,observed,np.mean(trap.energy(x,t)<0)


def one(args):
    temp,trap,seed,power,planar=args
    w=trap.widths(temp)
    if planar:
        w[[2,5]]=0.
    g=normals(power,seed)
    x,ix,fx,heat=release(trap,w,g[:6])
    y,iy,fy,_=release(trap,w,g[6:])
    keep=ix&iy
    both=keep&fx&fy
    x1=x[:,ix]
    # Each site sampled independently. For the rare-loss estimate use importance
    # sampling for the marginal, direct samples for conditioning the gate.
    p1loss=rare_loss(trap,w,g[:6],temp)/ix.mean()
    p2=(1-p1loss)**2
    r=separation(x,y,TG/2)
    ok=both[keep]
    r0=r[keep]
    curve=model()
    c=curve(np.clip(r0,RS[0],RS[-1]))
    at_d=curve(D)
    rest=at_d@moments(0.,0.)-LASER
    meta=dict(temp_uK=temp,seed=seed,initial_bound=ix.mean(),pair_loss_ppm=p1loss*(2-p1loss)*1e6,
              pair_loss_direct_ppm=(1-ok.mean())*1e6,recapture_pair=p2,
              energy_gain_uK=heat[ix&fx].mean(),radial_nm=1000*w[0],axial_nm=1000*w[2],
              radial_speed_mm_s=1000*w[3],axial_speed_mm_s=1000*w[5],
              flight_radial_nm=1000*TG*w[3],r_mid_mean_um=r0.mean(),r_mid_sd_um=r0.std(),
              map_clip_ppm=1e6*np.mean((r0<RS[0])|(r0>RS[-1])),frozen_pct=100*rest)
    rows=[]
    for name,ax in AXES.items():
        u,v=K*x[ax+3,keep],K*y[ax+3,keep]
        m=moments(u,v)
        ideal_spacing=np.mean(m@at_d)-LASER
        all_f=np.einsum('ij,ij->i',c,m)-LASER
        internal=all_f.mean()
        conditional=all_f[ok].mean()
        total=conditional*p2
        dr=K*x1[ax+3].std()
        t,observed,recap_t=ramsey(trap,x1,ax,True)
        tdark=ramsey(trap,x1,ax,False,only=True)
        row=dict(**meta,axis=name,doppler_kHz=1000*dr,doppler_only_gaussian_us=1/(np.sqrt(2)*np.pi*dr),
                 T2_IRon_us=t,T2_IRoff_us=tdark,T2_raw_us=observed,recap_at_T2=recap_t,
                 doppler_ppm=1e6*(rest-ideal_spacing),spacing_ppm=1e6*(ideal_spacing-internal),
                 release_ppm=1e6*(internal-total),F_before_retrap_pct=100*internal,
                 F_given_retrap_pct=100*conditional,CZ_pct=100*total)
        rows.append(row)
    return rows


def run(trap,temps,reps,power,out,planar=False):
    out.mkdir(exist_ok=True,parents=True)
    args=[(t,trap,569130+i,power,planar) for t in temps for i in range(reps)]
    with ProcessPoolExecutor(6) as pool:
        results=list(pool.map(one,args))
    samples=[x for pair in results for x in pair]
    save(out/'batches.csv',samples)
    final=[]
    for name in AXES:
        for temp in temps:
            group=[r for r in samples if r['axis']==name and r['temp_uK']==temp]
            avg={key:np.mean([r[key] for r in group]) for key in group[0] if key not in ['axis','seed']}
            se={key+'_se':np.std([r[key] for r in group],ddof=1)/np.sqrt(reps)
                for key in ['CZ_pct','T2_IRon_us','T2_raw_us','pair_loss_ppm','spacing_ppm']}
            final.append(dict(axis=name,**avg,**se))
            print(name,temp,*[round(avg[key],6) for key in ['CZ_pct','T2_IRon_us','pair_loss_ppm']],flush=True)
    save(out/'temperature.csv',final)
    config=dict(excitation="radial",motion="xy" if planar else "xyz",trap=asdict(trap),U_uK=trap.u,zR_um=trap.zr,frequency_kHz=(trap.omega*1e3/(2*np.pi)).tolist(),
        time_us=TG,lambda_nm=[420,1013],other_kHz=1000*SIG,site_um=D,nominal_MHz=S.blockade,
        B_G=S.nominal,additional_magnetic_noise_mG=0,rabi_MHz=S.f,laser_cost=LASER,
        samples_per_T=2**power*reps,replicates=reps)
    (out/'parameters.json').write_text(json.dumps(config,indent=2))
    return final


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--planar',action='store_true',help='constrain motion to radial plane as well')
    p.add_argument('--reps',type=int,default=8)
    p.add_argument('--power',type=int,default=17)
    opts=p.parse_args()
    run(Trap(),TEMPS,opts.reps,opts.power,OUT/'planar' if opts.planar else OUT,opts.planar)
