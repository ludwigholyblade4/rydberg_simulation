"""2.5 um gate calibration. The published-model blockade anchor stays at 2 um."""
from thermal_gate import (S,P,N,Z,D,RS,ROOT,OUT,LASER,COORDS,SCALE,TG,save,
    read,channel,metrics,coherent,wave,laser_cost,fit,replace,json,np,ProcessPoolExecutor)
from gate import Pulse
from tune8 import tune
from bias_field import fidelity
from functools import lru_cache

DEST=ROOT/'thermal_25'
SPACING=2.5
C=S.blockade*D**6
NEW=replace(S,distance=SPACING,blockade=C/SPACING**6)
CONFIG=DEST/'gate_config.json'


def calibrate():
    DEST.mkdir(exist_ok=True)
    p=tune(NEW,n=384,iterations=6)
    opt=coherent(NEW,p,N)
    original=coherent(NEW,P,N)
    adapted=dict(pulse=vars(p),laser_cost=laser_cost(NEW,p,N)[1],**opt)
    fixed=dict(pulse=vars(P),z_rad=Z,laser_cost=LASER,duration_ns=TG*1e3,
               fidelity=fidelity(NEW,P,Z,N),laser_cost_at_new_spacing=laser_cost(NEW,P,N)[1],
               z_only_fidelity=original['fidelity'],z_only_rad=original['z_rad'])
    out=dict(site_um=SPACING,V_MHz=NEW.blockade,vdW_MHz_um6=C,rabi_MHz=NEW.f,
             anchor_um=D,anchor_MHz=S.blockade,B_G=NEW.nominal,steps=320,offsets=COORDS,
             fixed=fixed,calibrated=adapted)
    CONFIG.write_text(json.dumps(out,indent=2),encoding='utf8')
    print(out,flush=True)


@lru_cache(None)
def controls():
    opt=json.loads(CONFIG.read_text())['calibrated']
    return Pulse(**opt['pulse']),opt['z_rad'],opt['duration_ns']/1e3,opt['laser_cost']


def direct(r,c,d,n=320):
    p,z,_,_=controls()
    rho,_=channel(replace(NEW,blockade=C/r**6),p,n,((c+d)/SCALE,(c-d)/SCALE,0.))
    m=metrics(rho,z)
    if m['trace_error']>1.e-8 or m['choi_min'] < -1.e-8:
        raise RuntimeError(m)
    return m['fidelity']


def point(r):
    return fit(r,direct)


def build(resume=False):
    if not resume:
        calibrate()
    path=DEST/'gate_map.csv'
    rows=read(path) if resume and path.exists() else []
    remaining=[r for r in RS if r not in {float(q['r_um']) for q in rows}]
    # Save partial fits for reuse; actual separations determine V, independently of the trap centers.
    with ProcessPoolExecutor(8) as pool:
        for row in pool.map(point,remaining):
            rows.append(row)
            if len(rows)%10==0 or len(rows)==len(RS):
                save(path,sorted(rows,key=lambda q:float(q['r_um'])))
                print(len(rows),'of',len(RS),row['r_um'],flush=True)


if __name__=='__main__':
    import sys
    build('--resume' in sys.argv)
