"""Variance reduction and a comparison of RIN, phase filtering and cooling."""
from run_laser import (ROOT,save,setup,wave,weights,spectrum,response,gaussian_trace,
                       ramsey,ProcessPoolExecutor,direct)
from itertools import product
import numpy as np
from scipy.optimize import brentq
from pathlib import Path
import csv,json,argparse


def read(file):
    with file.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def quadratic(hist,y):
    gen = np.einsum("tkab,kt->ab",hist,y)
    code = gen[[0,1,7,8]]
    return np.linalg.norm(gen)**2/4-(np.linalg.norm(code)**2+abs(np.trace(code))**2)/20


def corrected(s,p,cfg,hz,psd,out):
    samples = read(out/"trajectories.csv")
    table = read(out/"summary.csv")
    hist = response(s,p,cfg["steps"],hz,cfg["extra_MHz"],True)
    t = wave(s,p,cfg["steps"])[0]
    for r in samples:
        trace = gaussian_trace(t,hz,psd,int(r["seed"]))
        if r["source"]=="RIN":
            trace[2:] = 0
        elif r["source"]=="phase":
            trace[:2] = 0
        r["quadratic_pp"] = 100*quadratic(hist,trace)
        r["residual_pp"] = float(r["penalty_pp"])-r["quadratic_pp"]
    for row in table:
        d = np.array([r["residual_pp"] for r in samples if r["source"]==row["source"]])
        row["corrected_penalty_pp"] = float(row["filter_penalty_pp"])+d.mean()
        row["corrected_fidelity_pct"] = float(row["background_pct"])-row["corrected_penalty_pp"]
        row["mc_se_pp"] = np.sqrt(d.reshape(-1,8).var(axis=0,ddof=1).mean()/len(d))
    save(out/"paired.csv",samples)
    save(out/"estimates.csv",table)
    print(table)


def study(cfg,hz,psd,out,workers):
    kernel = np.loadtxt(out/"response.csv",delimiter=",",skiprows=1)
    np.testing.assert_allclose(hz,kernel[:,0],rtol=1e-12)
    base = float(read(out/"summary.csv")[0]["background_pct"])
    cool = cfg|dict(temperature_uK=1.)
    field = cool|dict(other_local_kHz=5.)
    plans = [("initial",cfg,1.,1.),("phase_band",cfg,1.,.1),("ir_half",cfg,.5,1.),
             ("cooling",cool,1.,1.),("cool_and_ir",cool,.5,1.),
             ("combined",cool,.5,.1),("combined_field",field,.5,.1)]
    backgrounds = {setup(cfg)[0].t2:base}
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name,c,gain,att in plans:
            s,p,z = setup(c)
            if s.t2 not in backgrounds:
                jobs = [(s,p,z,c["steps"],sample,None,0.) for sample in product((-1.,1.),repeat=3)]
                backgrounds[s.t2] = 100*np.mean(list(pool.map(direct,jobs)))
            filtered = psd.copy()
            filtered[1] *= gain**2
            filtered[2:,(hz>=3e6)&(hz<7e6)] *= att
            penalty = 100*np.sum(kernel[:,1:].T*weights(hz,filtered))
            t = np.linspace(0,30,1501)
            below = np.flatnonzero(ramsey(t,c,hz,filtered,s.tau_r)<=1/np.e)
            t2 = None
            if len(below):
                j = below[0]
                t2 = brentq(lambda x:ramsey([x],c,hz,filtered,s.tau_r)[0]-1/np.e,t[j-1],t[j])
            rows.append(dict(name=name,local_T2_us=s.t2,T2star_us=t2,
                             background_pct=backgrounds[s.t2],laser_penalty_pp=penalty,
                             estimated_fidelity_pct=backgrounds[s.t2]-penalty))
    save(out/"improvements.csv",rows)
    print(rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"laser_results")
    parser.add_argument("--psd",type=Path,default=ROOT/"example_psd.csv")
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    cfg = json.loads((args.out/"parameters.json").read_text())
    hz,psd = spectrum(args.psd)
    np.testing.assert_allclose(np.sqrt(weights(hz,psd).sum(axis=1))*[100,100,1000,1000],
                               [float(r["rms"]) for r in read(args.out/"by_beam.csv")])
    s,p,z = setup(cfg)
    corrected(s,p,cfg,hz,psd,args.out)
    study(cfg,hz,psd,args.out,args.workers)
