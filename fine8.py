"""Resolve GHz motion at the nominal point separately from noise convergence."""
from run8 import ROOT, ProcessPoolExecutor, save, propagate, metrics
from stress8 import load_plan
import csv,json


def main():
    out = ROOT/"results8"
    best = json.loads((out/"selection.json").read_text())["best_edge"]
    with (out/"scenarios.csv").open(encoding="utf-8-sig") as f:
        plans = {r["name"]:r for r in csv.DictReader(f)}
    jobs,labels = [],[]
    for name in ["reference",best,"fast_split"]:
        row = plans[name]
        s,p,z = load_plan(row)
        for n in (int(row["steps"]),8192):
            jobs.append((s,p,n,(0.,0.,0.)))
            labels.append((name,z,n,float(row["duration_ns"])/n))
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for (name,z,n,dt),rho in zip(labels,pool.map(propagate,jobs)):
            f = 100*metrics(rho,z)["fidelity"]
            rows.append(dict(name=name,steps=n,dt_ns=dt,fidelity_no_static_noise_pct=f))
    save(out/"fine.csv",rows)
    print(rows)


if __name__=="__main__":
    main()
