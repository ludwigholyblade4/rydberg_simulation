"""Static spectral scale at the thermal distance quantiles. No time evolution."""
from pi53_results import thermal, read_native, OUT, save, F, np
from pi53_roots import Potential
from scipy.linalg import solve

def run():
    rows=thermal()
    s=Potential('Q25')
    eye=np.zeros(s.n)
    eye[s.i]=1.
    # Completeness: ||H^-1 |rr>||^2=sum_j w_j/(Delta_j)^2.
    def beff(r):
        h=s.ham(r)
        col=solve(h.toarray(order='F'),eye,overwrite_a=True,check_finite=False)
        assert np.linalg.norm(h@col-eye)<1.e-7
        return 1/np.linalg.norm(col)
    for row in rows:
        d=row['d_um']
        z=read_native('Q25',d)
        direct=1/np.linalg.norm(np.sqrt(z['w'])/z['delta'])
        val=beff(d)
        assert abs(val-direct)<1.e-3
        row.update(B_nominal_MHz=val,B_at_R05_MHz=beff(row['p05']),
                   B_at_R50_MHz=beff(row['p50']),B_at_R95_MHz=beff(row['p95']),
                   direct_difference_MHz=abs(val-direct))
        print(d,*(round(row[k],4) for k in ['B_nominal_MHz','B_at_R05_MHz','B_at_R50_MHz','B_at_R95_MHz']),flush=True)
    save(OUT/'thermal_spectra.csv',rows)
if __name__=='__main__':run()
