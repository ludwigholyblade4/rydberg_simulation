"""Export the recalibrated 2.2 um controls and comparisons, keeping the fixed-pulse figure."""
from cz53_22 import OUT, c, np, design, control, setup
from cz53_budget_plot import plot_budget

NOMINAL=('original_z','edge60_fit')
THERMAL=('original_thermal','edge60_thermal')

def export_controls(directory,tags,n=1200):
    """One common Z rotation per atom, applied after the two-qubit pulse."""
    summary={r['name']:r for r in c.read(directory/'summary.csv')}
    controls=[]
    for tag in tags:
        name=tag.removesuffix('_z')
        edge,p,z,znom=control(name)
        if tag.endswith('_z'): z=znom
        s=setup(edge)
        t,u,env,chirp=c.wave(s,p,n)
        dt=t[1]
        mid=.5*(u[:-1]+u[1:])
        freq=c.single(s,env,chirp)[:,5,5]
        ac=freq-chirp
        phase=p.phase(mid)
        total=phase+c.TAU*dt*(np.cumsum(ac)-ac/2)
        row=summary[tag]
        np.testing.assert_allclose([z,1.e3*t[-1]],[float(row['z_rad']),float(row['duration_ns'])],atol=1.e-9,rtol=0)
        controls.append(dict(name=tag,edge_ns=1e3*edge,duration_ns=1e3*t[-1],**vars(p),
            target_z_rad=z,virtual_z_per_atom_rad=-z,nominal_CZ_phase_error_rad=design(name)['phase_error_rad'],
            F_pct=float(row['F_pct'])))
        c.save(directory/f'{tag}_waveform.csv',[
            dict(t_mid_ns=1e3*(t[j]+.5*dt),dt_ns=1e3*dt,env=env[j],
                 Omega_over_2pi_MHz=env[j]*s.f,u_rad=mid[j],cos_phase_rad=phase[j],
                 chirp_MHz=chirp[j],compensation_MHz=ac[j],total_phase_rad=total[j],
                 phase_rate_MHz=freq[j]) for j in range(n)])
    c.save(directory/'calibrated_controls.csv',controls)

def plot():
    export_controls(OUT,NOMINAL)
    plot_budget(OUT,'comparison_fixed.png')
    plot_budget(OUT,'comparison.png',waves=NOMINAL,
                calibration='按 2.2 μm 标称间距校准局域 Z 并优化 60 ns 波形')
    directory=OUT/'thermal'
    if (directory/'summary.csv').exists():
        export_controls(directory,THERMAL)
        plot_budget(directory,'comparison.png',waves=THERMAL,
                    calibration='按 10 μK 间距分布校准局域 Z 并优化 60 ns 波形')

if __name__=='__main__': plot()
