"""Run from the project venv. See README.md for definitions and units."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from atoms import spectrum
from budget import PAPER_PERCENT, EXPERIMENT_PERCENT, estimate, normal_rule
from gate import TAU, Pulse, calibrate, evolve, diagnostics

ROOT = Path(__file__).resolve().parent


def save_rows(file,rows):
    with file.open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trace(run,p):
    t,u,a,_,ab = run
    return dict(time_ns=t*1e3, phase_rad=p.phase(u), rabi_MHz=np.gradient(u,t)/TAU,
                detuning_MHz=-np.gradient(p.phase(u),t)/TAU,
                P_r_from_10=abs(a[:,1])**2, P_11_from_11=abs(ab[:,0])**2,
                P_one_r_from_11=(abs(ab[:,1:3])**2).sum(axis=1),
                P_rr_from_11=abs(ab[:,3])**2)


def sensitivity(p,v,s):
    f,n = s["rabi_MHz"],s["steps"]
    edge = s["edge_ns"]*.001
    ref = diagnostics(evolve(p,f,v,n,edge=edge))
    data = []
    for e in sorted({0,10,20,30,s["edge_ns"]}):
        rr = evolve(p,f,v,n,edge=e*.001,neighbor=True)
        x = diagnostics(rr)
        data.append(dict(parameter="edge_ns",value=e,metric="coherent_with_neighbor_pct",
                         error_pct=100*(1-x["fidelity"])))
    for rms in sorted({0,.05,.1,.15,.2,s["relative_distance_rms_um"]}):
        val = 0
        for x,w in normal_rule(s["quadrature_order"]):
            distance = s["distance_um"]+rms*x
            if distance<=0:
                val = np.nan
                break
            run = evolve(p,f,v*(s["distance_um"]/distance)**6,n,edge=edge)
            val += w*(ref["fidelity"]-diagnostics(run,ref["z_rad"])["fidelity"])
        data.append(dict(parameter="relative_distance_rms_um",value=rms,
                         metric="position_only_pct",error_pct=100*val))
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path,default=ROOT/"settings.json")
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    cli.add_argument("--verify", action="store_true",help="repeat with finer time and noise grids")
    cli.add_argument("--atoms-only", action="store_true")
    args = cli.parse_args()
    s = json.loads(args.config.read_text(encoding="utf-8-sig"))
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    if s["distance_um"]<=0 or s["relative_distance_rms_um"]<0:
        raise ValueError("Invalid distance parameters")
    transitions,atom = spectrum(s["n"],s["distance_um"])
    save_rows(out/"transitions.csv",transitions)
    (out/"atom.json").write_text(json.dumps(atom,indent=2),encoding="utf8")
    print(json.dumps(atom,indent=2))
    if args.atoms_only:
        return
    if s["n"]!=53:
        raise ValueError("Gate constants assume n=53. Use --atoms-only for other n.")
    v = {"paper":s["paper_blockade_MHz"],"pairinteraction":atom["V_over_h_MHz"]}[s["blockade_source"]]
    f,n,edge = s["rabi_MHz"],s["steps"],s["edge_ns"]*.001
    p = Pulse()
    q = calibrate(p,f,v,n)
    published = evolve(p,f,v,n)
    square = evolve(q,f,v,n)
    shaped = evolve(q,f,v,n,edge=edge)
    traces = {}
    for name,run,pulse in [("published",published,p),("calibrated",shaped,q)]:
        tr = trace(run,pulse)
        traces[name] = tr
        np.savetxt(out/(name+".csv"),np.column_stack(list(tr.values())),
                   header=",".join(tr),delimiter=",",comments="")
    errors,stats = estimate(q,v,s)
    rows = []
    for k,ref in PAPER_PERCENT.items():
        lo,hi = ref or (None,None)
        rows.append(dict(source=k,model_pct=errors[k]*100,paper_low_pct=lo,paper_high_pct=hi))
    save_rows(out/"error_budget.csv",rows)
    save_rows(out/"sensitivity.csv",sensitivity(q,v,s))
    fidelity = 100*stats["estimated_fidelity"]
    comparisons = [dict(atoms=num,measured_pct=obs,reported_uncertainty_pp=unc,
                    model_pct=fidelity,model_minus_measured_pp=fidelity-obs)
                    for num,(obs,unc) in EXPERIMENT_PERCENT.items()]
    save_rows(out/"experiment.csv",comparisons)
    report = dict(settings=s,blockade_MHz=v, two_photon_approx_MHz=s["blue_MHz"]*s["ir_MHz"]/
                  (2*s["intermediate_red_MHz"]),published=asdict(p),calibrated=asdict(q),
                  published_ns=published[0][-1]*1e3,shaped_ns=shaped[0][-1]*1e3,
                  published_square=diagnostics(published),calibrated_square=diagnostics(square),
                  fixed_pulse_at_pairinteraction_V=diagnostics(evolve(q,f,atom["V_over_h_MHz"],n,edge=edge),
                                                               stats["base"]["z_rad"]),
                  budget=stats,paper_simulation_pct=[99.53,99.62])
    if args.verify:
        checks = {}
        for name,cfg in [("time",dict(steps=n*2)),("quadrature",dict(quadrature_order=s["quadrature_order"]+2))]:
            e2,b2 = estimate(q,v,s|cfg)
            checks[name] = dict(**cfg,fidelity_pct=100*b2["estimated_fidelity"],
                                difference_pp=100*b2["estimated_fidelity"]-fidelity,
                                max_component_change_pp=100*max(abs(e2[k]-errors[k]) for k in errors))
        report["convergence"] = checks
        print(json.dumps(checks,indent=2))
    (out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    from plots import plot
    plot(out,traces,errors,fidelity)
    print(f"Estimated CZ fidelity: {fidelity:.6f}% | {out}")


if __name__=="__main__":
    main()
