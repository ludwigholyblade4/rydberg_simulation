"""Fixed control robustness, including full quadrature for two-sided blue errors."""
from run8 import ROOT, ProcessPoolExecutor, ensemble, save
from eight import Setup,Pulse,metrics,channel
import argparse
from dataclasses import fields,replace
import csv,json


def load_plan(row):
    data = {k.name:float(row[k.name]) for k in fields(Setup) if k.name in row and k.name!="neighbor"}
    s = Setup(**data,neighbor=row["neighbor"]=="True")
    p = Pulse(**{k.name:float(row[k.name]) for k in fields(Pulse)})
    return s,p,float(row["z_rad"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=type(ROOT),default=ROOT/"results8")
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--refine",action="store_true")
    opt=parser.parse_args()
    out = opt.out
    with (out/"scenarios.csv").open(encoding="utf-8-sig") as f:
        data = {r["name"]:r for r in csv.DictReader(f)}
    chosen = json.loads((out/"selection.json").read_text())["best_edge"]
    result = []
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for name in (["fast_split","fast_T2"] if opt.refine else [chosen,"fast_split","fast_T2"]):
            s,p,z = load_plan(data[name])
            order = 3 if opt.refine else 2
            eps_list = [.002 if name=="fast_split" else .005] if opt.refine else [0.,.002,.005,.01]
            for eps in eps_list:
                ref = float(data[name]["fidelity_pct"])
                if opt.refine:
                    with (out/"convergence.csv").open(encoding="utf-8-sig") as f:
                        ref = next(float(r["fidelity_pct"]) for r in csv.DictReader(f)
                                   if r["name"]==name and r["mode"]=="noise")
                if eps==0.:
                    values = [ref,ref]
                else:
                    values = []
                    for sign in (-1,1):
                        shifted = replace(s,blue_gain=1+sign*eps)
                        avg = ensemble(pool,shifted,p,int(data[name]["steps"]),order)
                        values.append(metrics(avg,z)["fidelity"]*100)
                mean = sum(values)/2
                print(name,eps,mean,flush=True)
                result.append(dict(name=name,blue_rms_pct=eps*100,minus_pct=values[0],
                            plus_pct=values[1],mean_pct=mean,penalty_pp=ref-mean))
                save(out/("threshold.csv" if opt.refine else "robustness.csv"),result)


if __name__=="__main__":
    main()
