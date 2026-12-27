"""Audit complete two-atom channels and the saved experimental projections."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import csv
import json
import numpy as np
from eight import I,J,choi,metrics


def audit(out):
    def rows(file):
        with (out/file).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    records = rows("scenarios.csv")
    setup = json.loads((out/"selection.json").read_text())
    expected = {r["name"]:float(r["fidelity_pct"]) for r in records}
    if setup["verified"]:
        for row in rows("convergence.csv"):
            expected[row["name"]+"_"+row["mode"]]=float(row["fidelity_pct"])
    worst_tp,worst_cp = 0,0
    for name,fidelity in expected.items():
        with np.load(out/(name+".npz")) as d:
            r = d["matrix_units"]
            c = np.empty((4,64,4,64),complex)
            c[I,:,J,:] = r
            c[J,:,I,:] = r.conj().swapaxes(1,2)
            np.testing.assert_allclose(choi(r),d["choi"],atol=1e-13)
            np.testing.assert_allclose(metrics(r,float(d["z_rad"]))["fidelity"]*100,
                                       fidelity,atol=1e-10,rtol=0.)
        worst_tp = max(worst_tp,abs(np.trace(c,axis1=1,axis2=3)-np.eye(4)).max())
        mat = c.reshape(256,256)
        np.testing.assert_allclose(mat,mat.conj().T,atol=1e-10)
        worst_cp = min(worst_cp,np.linalg.eigvalsh(mat).min())
    assert worst_tp<1e-9 and worst_cp>-1e-9
    for row in rows("budget.csv"):
        name = row["name"]
        np.testing.assert_allclose(sum(float(row[k]) for k in
            ("coherent","intermediate","rydberg","dissipative_cross","noise")),
            100-expected[name],atol=1e-10,rtol=0.)
        t = np.loadtxt(out/(name+"_pop.csv"),skiprows=1,delimiter=",")
        controls = np.loadtxt(out/(name+"_controls.csv"),skiprows=1,delimiter=",")
        np.testing.assert_allclose(t[:,1:9].sum(axis=1),2.,atol=1e-9)
        np.testing.assert_allclose(controls[:,1],t[1:,0])
        np.testing.assert_allclose(controls[1:,4],controls[:-1,5])
        assert t[:,1:].min()>-1e-10
    report = dict(channels=len(expected),max_trace_residual=float(worst_tp),
                  minimum_full_choi_eigenvalue_or_zero=float(worst_cp))
    print(report)
    (out/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__=="__main__":
    audit(Path(__file__).resolve().parent/"results8")
