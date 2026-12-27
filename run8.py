"""Reproducible eight-level CZ study. Run python run8.py --verify."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
import csv
import json
import numpy as np
from eight import Setup, Pulse, wave, metrics, channel, choi, DIAG, I, J
from tune8 import coherent, tune

ROOT = Path(__file__).resolve().parent


def save(file,rows):
    with file.open("w",newline="",encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def propagate(job):
    s,p,n,x = job
    return channel(s,p,n,x)[0]


def ensemble(pool,s,p,n,order):
    nodes,weights = np.polynomial.hermite.hermgauss(order)
    points = list(zip(np.sqrt(2)*nodes,weights/np.sqrt(np.pi)))
    jobs = list(product(points,repeat=3))
    args = [(s,p,n,tuple(k[0] for k in j)) for j in jobs]
    return sum(np.prod([k[1] for k in j])*rho for j,rho in zip(jobs,pool.map(propagate,args)))


def summary(pool,name,s,p,n,order,out):
    design = coherent(s,p,n)
    z = design["z_rad"]
    avg = ensemble(pool,s,p,n,order)
    m = metrics(avg,z)
    if m["trace_error"]>1e-8 or m["choi_min"] < -1e-9:
        raise RuntimeError(f"Nonphysical result: {m}")
    np.savez_compressed(out/(name+".npz"),choi=choi(avg),matrix_units=avg,
                        inputs=np.column_stack([I,J]),z_rad=z)
    row = dict(name=name,steps=n,order=order,**asdict(s),**asdict(p),z_rad=z,
               duration_ns=design["duration_ns"],rabi_MHz=s.f,
               coherent_pct=design["fidelity"]*100,fidelity_pct=100*m["fidelity"],
               leakage_pct=100*m["leakage"],sink_pct=100*m["lost"],
               trace_error=m["trace_error"],choi_min=m["choi_min"])
    print(name,round(row['fidelity_pct'],7),flush=True)
    return row


def populations(out,name,s,p,n):
    rho,path = channel(s,p,n,collect=True)
    np.savetxt(out/(name+"_pop.csv"),path,delimiter=",",comments="",
               header="t_ns,N0,N1,Ne1,Ne2,Ne3,Nplus,Nminus,Nloss,Prr,trace")
    t,u,env,chirp = wave(s,p,n)
    shift = s.ir**2/(4*s.delta)-(s.blue*env)**2/(3*s.delta)+s.trim
    phase = p.phase(u)+np.r_[0.,np.cumsum(shift)*t[1]*2*np.pi]
    data = np.column_stack([1000*t[:-1],1000*t[1:],env*s.blue,np.full(n,s.ir),
                            phase[:-1],phase[1:],chirp,shift])
    np.savetxt(out/(name+"_controls.csv"),data,delimiter=",",comments="",
               header="start_ns,end_ns,blue_MHz,ir_MHz,phi_start_rad,phi_end_rad,chirp_MHz,compensation_MHz")
    return rho


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=640)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"results8")
    parser.add_argument("--setup",type=Path,default=ROOT/"setup8.json")
    opt = parser.parse_args()
    n,out = opt.steps,opt.out
    out.mkdir(parents=True,exist_ok=True)
    base = Setup(**json.loads(opt.setup.read_text(encoding="utf-8-sig")))
    rows,plans = [],{}
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        def study(name,s,p=None):
            if p is None:
                p = tune(s)
            plans[name] = s,p
            row = summary(pool,name,s,p,n,2,out)
            rows.append(row)
            save(out/"scenarios.csv",rows)
            return row

        seed = Pulse(.6970119883258032,1.0496048874049073,-.7042467617736197,0.,1.215534825270261)
        study("previous",base,seed)
        study("reference",base)
        scan = [rows[-1]]
        for e in [40,60,80,100,120]:
            scan.append(study(f"edge{e}",replace(base,edge=e/1000)))
        best = max(scan,key=lambda row:row["fidelity_pct"])["name"]
        s,p = plans[best]
        study("longer_T2",replace(s,t2=2*s.t2),p)
        study("longer_T1",replace(s,tau_r=3*s.tau_r),p)
        far = replace(s,blue=s.blue*np.sqrt(2),ir=s.ir*np.sqrt(2),delta=2*s.delta)
        study("detuned",far)
        study("combined",replace(far,t2=2*s.t2,tau_r=3*s.tau_r),plans["detuned"][1])
        fast = replace(base,blue=base.blue*np.sqrt(6),ir=base.ir*np.sqrt(6),delta=2*base.delta)
        study("fast",fast)
        study("fast_split",replace(fast,split=4*base.split))
        study("fast_T2",replace(plans["fast_split"][0],t2=2*base.t2),plans["fast_split"][1])
        checks,breakdown = [],[]
        for name in dict.fromkeys(["reference",best,"fast_split","fast_T2"]):
            s,p = plans[name]
            row = next(r for r in rows if r["name"]==name)
            fixed_z = row["z_rad"]
            rho = populations(out,name,s,p,n)
            variants = [replace(s,tau_r=np.inf),replace(s,tau_e=np.inf)]
            e_only,r_only = [metrics(r,fixed_z)["fidelity"]*100 for r in
                             pool.map(propagate,[(v,p,n,(0,0,0)) for v in variants])]
            both = 100*metrics(rho,fixed_z)["fidelity"]
            clean = row["coherent_pct"]
            breakdown.append(dict(name=name,coherent=100-clean,intermediate=clean-e_only,
                                  rydberg=clean-r_only,dissipative_cross=e_only+r_only-clean-both,
                                  noise=both-row["fidelity_pct"],total=100-row["fidelity_pct"]))
            save(out/"budget.csv",breakdown)
            if opt.verify:
                for mode,steps,q in [("time",2*n,2),("noise",n,3)]:
                    detail = summary(pool,name+"_"+mode,s,p,steps,q,out)
                    checks.append(dict(name=name,mode=mode,steps=steps,order=q,
                                       fidelity_pct=detail["fidelity_pct"],
                                       difference_pp=detail["fidelity_pct"]-row["fidelity_pct"]))
                    save(out/"convergence.csv",checks)
    (out/"selection.json").write_text(json.dumps(dict(best_edge=best,verified=opt.verify,
           settings=asdict(base),steps=n,order=2),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
