"""2.5 um tweezers, radial counterpropagating excitation and 3D thermal motion.

Run thermal_25_gate.py first. All output stays under thermal_25/.
"""
from thermal_25_gate import (DEST,SPACING,C,NEW,ROOT,OUT,TG,RS,CONFIG,save,read,
                             controls,json,np,ProcessPoolExecutor)
from thermal_gate import model
from thermal_scan import Trap,K,KB,M,SIG,normals,moments,ramsey,TEMPS
from scipy.interpolate import PchipInterpolator
from functools import lru_cache
from dataclasses import asdict
from pathlib import Path
import argparse

TRAP=Trap()
D=SPACING
FULLTEMPS=sorted(set(TEMPS+[1.5,2.5,3.5,4.5,5.5,6.5,7.,8.,9.]))
AT_2={float(r['temp_uK']):float(r['CZ_pct']) for r in read(OUT/'temperature.csv')}


@lru_cache(maxsize=2)
def parameters(mode):
    if mode=='fixed':
        r=json.loads(CONFIG.read_text())['fixed']
        return model(OUT),TG,r['laser_cost_at_new_spacing']
    if mode=='calibrated':
        _,_,tg,laser=controls()
        return model(DEST),tg,laser
    raise ValueError(mode)


def offsets(x,y,t):
    a=y[:3]-x[:3]+t*(y[3:]-x[3:])
    a[0]+=D
    xy2=a[0]**2+a[1]**2
    return np.sqrt(xy2+a[2]**2),np.sqrt(xy2)


def escape(w,g,t,temp):
    # Importance sampling of one-atom release loss, conditioned on initial capture.
    # Average two estimates, one from each independent trap.
    scale=np.clip(np.sqrt(TRAP.u/(6*max(temp,.5))),1.,6.)
    a=w[:,None]*scale*g
    lost=(TRAP.energy(a,0)<0)&(TRAP.energy(a,t)>=0)
    return scale**6*np.exp(-.5*(scale**2-1)*np.sum(g[:,lost]**2,axis=0)).sum()/g.shape[1]


def gate(mode,x,y,ix,iy,g,w,temp,detuning):
    curve,t,laser=parameters(mode)
    bound=ix&iy
    rx,ry=TRAP.energy(x,t),TRAP.energy(y,t)
    good=((rx<0)&(ry<0))[bound]
    p1=(escape(w,g[:6],t,temp)+escape(w,g[6:],t,temp))/(ix.mean()+iy.mean())
    loss=p1*(2-p1)
    r,rxy=offsets(x,y,t/2)
    r,rxy=r[bound],rxy[bound]
    def score(radius):
        coefs=curve(np.clip(radius,RS[0],RS[-1]))
        return np.einsum('ij,ij->i',coefs,detuning)-laser
    f=score(r)
    xy=score(rxy)
    rest=curve(D)@moments(0.,0.)-laser
    fd=(detuning@curve(D)).mean()-laser
    mean_f=f.mean()
    conditional=f[good].mean()
    total=conditional*(1-loss)
    rz=np.percentile(r,[5,50,95,99])
    vulnerable=r>=3.
    return dict(duration_ns=t*1e3,nominal_MHz=C/D**6,
        Rmean_um=r.mean(),Rsd_um=r.std(),R05_um=rz[0],R50_um=rz[1],
        R95_um=rz[2],R99_um=rz[3],V05_MHz=C/rz[2]**6,V50_MHz=C/rz[1]**6,
        Rge3_pct=100*vulnerable.mean(),
        Rge3_extra_ppm=1e6*np.sum((xy-f)[vulnerable])/len(f),
        map_clip_ppm=np.mean((r<RS[0])|(r>RS[-1]))*1e6,
        frozen_pct=100*rest,doppler_ppm=(rest-fd)*1e6,xy_ppm=(fd-xy.mean())*1e6,
        axial_R_ppm=(xy.mean()-mean_f)*1e6,release_ppm=(mean_f-total)*1e6,
        pair_loss_ppm=loss*1e6,recapture_pair=1-loss,energy_gain_uK=(rx-TRAP.energy(x,0))[ix&(rx<0)].mean(),
        F_ignore_z_in_R_pct=xy[good].mean()*(1-loss)*100,
        F_before_retrap_pct=mean_f*100,F_given_retrap_pct=conditional*100,CZ_pct=total*100)


def batch(job):
    temp,seed,power,tz,modes=job
    w=TRAP.widths(temp)
    w[[2,5]]=TRAP.widths(tz)[[2,5]]
    g=normals(power,seed)
    x,y=g[:6]*w[:,None],g[6:]*w[:,None]
    ix,iy=TRAP.energy(x,0)<0,TRAP.energy(y,0)<0
    # Pair along x, counterpropagating 420 and 1013 along y. The z velocity
    # never enters the optical detuning, but z position and velocity enter R.
    m=moments(K*x[4,ix&iy],K*y[4,ix&iy])
    atom=x[:,ix]
    t2,observed,pr=ramsey(TRAP,atom,1,True)
    dark=ramsey(TRAP,atom,1,False,only=True)
    common=dict(radial_uK=temp,axial_uK=tz,seed=seed,radial_nm=w[0]*1e3,axial_nm=w[2]*1e3,
                relative_z_nm=np.sqrt(2)*w[2]*1e3,initial_bound=(ix.mean()+iy.mean())*.5,
                doppler_kHz=1e3*K*atom[4].std(),T2_IRon_us=t2,T2_IRoff_us=dark,
                T2_raw_us=observed,recap_at_T2=pr)
    return [dict(**common,mode=mode,**gate(mode,x,y,ix,iy,g,w,temp,m)) for mode in modes]


def average(samples,temps,modes):
    out=[]
    for temp,tz in temps:
        for mode in modes:
            grp=[x for x in samples if (x['radial_uK'],x['axial_uK'],x['mode'])==(temp,tz,mode)]
            avg={k:np.mean([x[k] for x in grp]) for k in grp[0] if k not in ['mode','seed']}
            err={k+'_se':np.std([x[k] for x in grp],ddof=1)/np.sqrt(len(grp))
                 for k in ['CZ_pct','axial_R_ppm','pair_loss_ppm','T2_IRon_us']}
            out.append(dict(mode=mode,**avg,**err))
    return out


def summary(rows):
    compare=[]
    limits=[]
    for v in rows[::2]:
        temp=v['radial_uK']
        x,y=[r for r in rows if r['radial_uK']==temp]
        assert (x['mode'],y['mode'])==('fixed','calibrated')
        compare.append(dict(T_uK=temp,reference_2um_pct=AT_2.get(temp,''),
            original_25_pct=x['CZ_pct'],calibrated_25_pct=y['CZ_pct'],
            recalibration_ppm=1e4*(y['CZ_pct']-x['CZ_pct']),
            axial_R_ppm=y['axial_R_ppm'],CZ_25_ignore_z_in_R_pct=y['F_ignore_z_in_R_pct'],
            T2_IRon_us=y['T2_IRon_us'],T2_IRoff_us=y['T2_IRoff_us'],pair_loss_ppm=y['pair_loss_ppm'],
            Rmean_um=y['Rmean_um'],R95_um=y['R95_um'],Rge3_pct=y['Rge3_pct'],V50_MHz=y['V50_MHz']))
    save(DEST/'comparison.csv',compare)
    for mode in ['fixed','calibrated']:
        group=[r for r in rows if r['mode']==mode]
        for key,goal in [('CZ_pct',99.75),('CZ_pct',99.70),('CZ_pct',99.50),
                         ('CZ_pct',99.),('T2_IRon_us',5.),('T2_IRoff_us',5.),('pair_loss_ppm',100.)]:
            fn=PchipInterpolator([r['radial_uK'] for r in group],[r[key] for r in group])
            roots=fn.solve(goal,extrapolate=False)
            limits.append(dict(mode=mode,metric=key,target=goal,
                       first_crossing_uK=roots[0] if len(roots) else 'not reached'))
    save(DEST/'limits.csv',limits)


def run(power=17,reps=8,preview=False):
    modes=['fixed'] if preview else ['fixed','calibrated']
    temps=[(t,t) for t in (TEMPS if preview else FULLTEMPS)]
    other=[] if preview else [(5.,v) for v in (0.,1.,2.,3.,5.,7.5,10.,15.,20.)]
    args=[(t,682251+i,power,tz,modes) for t,tz in temps+other for i in range(reps)]
    with ProcessPoolExecutor(6) as pool:
        results=list(pool.map(batch,args))
    k=len(temps)*reps
    flat=lambda res:[x for each in res for x in each]
    rows=average(flat(results[:k]),temps,modes)
    if preview:
        for r in rows:
            print(r['radial_uK'],r['CZ_pct'],r['axial_R_ppm'],r['T2_IRon_us'])
        return
    save(DEST/'thermal_samples.csv',flat(results[:k]))
    save(DEST/'temperature.csv',rows)
    save(DEST/'axial_scan.csv',average(flat(results[k:]),other,modes))
    summary(rows)
    settings=dict(trap=asdict(TRAP),trap_frequencies_kHz=(TRAP.omega*1000/(2*np.pi)).tolist(),
        U_uK=TRAP.u,zR_um=TRAP.zr,site_um=D,beams_nm=[420,1013],k_cycles_um=K,
        k_direction='y',separation_direction='x',trap_axis='z',other_local_kHz=1e3*SIG,
        reps=reps,power=power,trajectories_per_temperature=2**power*reps)
    (DEST/'geometry.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    for r in rows:
        if r['radial_uK'] in (0,1,3,5,10,15,20):
            print(r['mode'],r['radial_uK'],r['CZ_pct'],r['T2_IRon_us'],r['axial_R_ppm'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--power',type=int,default=17)
    parser.add_argument('--reps',type=int,default=8)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    run(args.power,args.reps,args.preview)
