"""Run from the project venv. See 激光噪声与相干时间.md for assumptions."""
from run8 import ROOT, ProcessPoolExecutor, save
from stress8 import load_plan
from eight import channel,metrics,wave
from laser_noise import (KEYS, spectrum, weights, gaussian_trace, fields, response,
                         dressing, ramsey, residual, doppler_kHz)
from scipy.optimize import brentq
from dataclasses import replace
from itertools import product
from pathlib import Path
import numpy as np
import json,csv,argparse


def setup(cfg):
    with (ROOT/"results8/scenarios.csv").open(encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["name"]==cfg["plan"])
    s,p,z = load_plan(row)
    return replace(s,t2=residual(cfg)),p,z


def direct(job):
    s,p,z,n,point,trace,extra = job
    laser = fields(trace,extra) if trace is not None else None
    rho,_ = channel(s,p,n,point,laser=laser)
    d = metrics(rho,z)
    if d["trace_error"]>1e-8 or d["choi_min"]<-1e-9:
        raise RuntimeError(d)
    return d["fidelity"]


def monte_carlo(cfg,s,p,z,hz,psd,extra,workers,out):
    n = cfg["steps"]
    t = wave(s,p,n)[0]
    points = list(product((-1.,1.),repeat=3))
    if cfg["pairs"]%8 or cfg["pairs"]<16:
        raise ValueError("pairs must be a multiple of 8 >=16")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        clean = list(pool.map(direct,[(s,p,z,n,x,None,extra) for x in points]))
        baseline = np.mean(clean)
        print("Background",100*baseline,flush=True)
        samples = []
        for name in ["RIN","phase","joint"]:
            jobs = []
            for i in range(cfg["pairs"]):
                y = gaussian_trace(t,hz,psd,cfg["seed"]+i)
                if name=="RIN":
                    y[2:] = 0.
                if name=="phase":
                    y[:2] = 0.
                jobs.extend((s,p,z,n,points[i%8],sign*y,extra) for sign in (-1,1))
            results = np.array(list(pool.map(direct,jobs))).reshape(-1,2)
            for i,(fm,fp) in enumerate(results):
                ref = clean[i%8]
                samples.append(dict(source=name,pair=i,seed=cfg["seed"]+i,
                                    background_pct=100*ref,minus_pct=100*fm,plus_pct=100*fp,
                                    penalty_pp=100*(ref-.5*(fm+fp))))
            save(out/"trajectories.csv",samples)
            print(name,100*results.mean(),flush=True)
    return baseline,samples


def predictions(cfg,s,p,hz,psd,extra,baseline,out):
    n = cfg["steps"]
    k = response(s,p,n,hz,extra)
    k2 = response(s,p,2*n,hz,extra)
    native = response(s,p,n,hz,0.)
    w = weights(hz,psd)
    areas = w.sum(axis=1)
    costs = 100*(w*k).sum(axis=1)
    np.savetxt(out/"response.csv",np.column_stack([hz,k.T]),delimiter=",",comments="",
               header="Hz,"+",".join(KEYS))
    rows,scan,bands = [],[],[]
    for i,name in enumerate(KEYS):
        ref = np.sqrt(areas[i])
        unit = "percent_power" if i<2 else "mrad"
        scale = 100 if i<2 else 1000
        peak = int(np.argmax(k[i]))
        rows.append(dict(source=name,rms=ref*scale,unit=unit,penalty_pp=costs[i],
                         fidelity_pct=baseline*100-costs[i],peak_MHz=hz[peak]*1e-6,
                         penalty_2n_pp=100*(w[i]*k2[i]).sum(),
                         native_slope_penalty_pp=100*(w[i]*native[i]).sum()))
        if ref>0 and costs[i]>0:
            for v in ([0,.05,.1,.2,.3,.5,1.] if i<2 else [0,2,5,10,15,20,30,50]):
                de = costs[i]*(v/scale/ref)**2
                scan.append(dict(source=name,rms=v,unit=unit,penalty_pp=de,
                                 fidelity_pct=baseline*100-de))
        edges = [0.,1e5,1e6,3e6,7e6,1e7,np.inf]
        for lo,hi in zip(edges,edges[1:]):
            idx = (hz>=lo)&(hz<hi)
            bands.append(dict(source=name,min_Hz=lo,max_Hz=hi,
                             penalty_pp=100*(w[i,idx]*k[i,idx]).sum()))
    save(out/"by_beam.csv",rows)
    if scan:
        save(out/"amplitude_scan.csv",scan)
    save(out/"bands.csv",bands)
    return costs


def ramsey_study(cfg,hz,psd,s,out):
    ts = np.linspace(0,30,1501)
    plans = [("initial",cfg,1.),("cooling",cfg|{"temperature_uK":1.},1.),
             ("ir_half",cfg,.5),("both",cfg|{"temperature_uK":1.},.5),
             ("both_field",cfg|{"temperature_uK":1.,"other_local_kHz":5.},.5)]
    rows,curves = [],[ts]
    for name,settings,gain in plans:
        power = psd.copy()
        power[1] *= gain**2
        curve = ramsey(ts,settings,hz,power,s.tau_r)
        curves.append(curve)
        ix = np.flatnonzero(curve<=1/np.e)
        t2 = brentq(lambda t:ramsey([t],settings,hz,power,s.tau_r)[0]-1/np.e,
                    ts[ix[0]-1],ts[ix[0]]) if len(ix) else None
        rows.append(dict(name=name,temperature_uK=settings["temperature_uK"],
                         doppler_rms_kHz=doppler_kHz(settings["temperature_uK"]),
                         other_rms_kHz=settings["other_local_kHz"],
                         ir_rin_gain=gain,local_only_us=residual(settings),T2star_us=t2))
    save(out/"ramsey.csv",rows)
    np.savetxt(out/"contrast.csv",np.column_stack(curves),header="t_us,"+",".join(r["name"] for r in rows),
               comments="",delimiter=",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"laser_setup.json")
    parser.add_argument("--psd",type=Path,default=ROOT/"example_psd.csv")
    parser.add_argument("--out",type=Path,default=ROOT/"laser_results")
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    s,p,z = setup(cfg)
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    hz,psd = spectrum(args.psd)
    if hz[-1]*1e-6*wave(s,p,cfg["steps"])[0][1]>=.5:
        raise ValueError("Increase steps to resolve the highest PSD frequency")
    extra = cfg["ir_slope_MHz"]-dressing(s)
    info = dict(**cfg,local_T2_us=s.t2,native_slope_MHz=dressing(s),extra_MHz=extra,
                min_Hz=hz[0],max_Hz=hz[-1],psd=args.psd.name)
    (out/"parameters.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    ramsey_study(cfg,hz,psd,s,out)
    base,samples = monte_carlo(cfg,s,p,z,hz,psd,extra,args.workers,out)
    costs = predictions(cfg,s,p,hz,psd,extra,base,out)
    rows=[]
    for name,cost in zip(("RIN","phase","joint"),(sum(costs[:2]),sum(costs[2:]),sum(costs))):
        delta = np.array([r["penalty_pp"] for r in samples if r["source"]==name])
        # Background nodes are fixed strata. Each +/- pair is one observation.
        se = np.sqrt(delta.reshape(-1,8).var(axis=0,ddof=1).mean()/len(delta))
        rows.append(dict(source=name,background_pct=100*base,filter_penalty_pp=cost,
                         filter_fidelity_pct=100*base-cost,direct_penalty_pp=delta.mean(),
                         direct_fidelity_pct=100*base-delta.mean(),direct_se_pp=se))
    save(out/"summary.csv",rows)
    print(rows)


if __name__=="__main__":
    main()
