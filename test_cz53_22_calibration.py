"""Cross-check calibrated channels, phase sign and plotted control selection."""
from cz53_22 import OUT, c, np, design, control, setup, D
from cz53_22_plot import THERMAL, NOMINAL
from cz53_22_thermal import nodes, distribution
from cz53_22_results import aggregate
from cz53_budget_plot import plot_budget
from matplotlib.figure import Figure
import pytest

@pytest.mark.parametrize("path,keys",[(OUT,NOMINAL),(OUT/'thermal',THERMAL)])
def test_calibration_and_waveforms(path,keys):
    controls={r['name']:r for r in c.read(path/'calibrated_controls.csv')}
    assert set(controls)==set(keys)
    for key in keys:
        model=key.removesuffix('_z')
        edge,p,z,znom=control(model)
        if key.endswith('_z'): z=znom
        if key.startswith('original'):
            assert edge==0 and p==c.Pulse()
        else:
            assert edge==.06 and p!=control('edge60')[1]
        s=setup(edge)
        t,u,env,chirp=c.wave(s,p,1200)
        data=c.read(path/f'{key}_waveform.csv')
        ctrl=controls[key]
        assert len(data)==1200 and abs(t[-1]*1e3-float(ctrl['duration_ns']))<1e-9
        assert abs(z+float(ctrl['virtual_z_per_atom_rad']))<1e-12
        np.testing.assert_allclose([float(r['Omega_over_2pi_MHz']) for r in data],s.f*env)
        np.testing.assert_allclose([float(r['cos_phase_rad']) for r in data],p.phase((u[1:]+u[:-1])/2))
        np.testing.assert_allclose([float(r['phase_rate_MHz']) for r in data],c.single(s,env,chirp)[:,5,5])
        np.testing.assert_allclose(c.z_phase(c.columns(s,p,960)),znom,atol=1e-9)
        if keys==NOMINAL: np.testing.assert_allclose(z,znom,atol=1e-9)
        allstats=aggregate(key)[0]
        assert abs(allstats['F_pct']-float(ctrl['F_pct']))<1.e-9

def test_thermal_fit():
    # Independent check on phase stationarity and the weighted projected fidelity.
    for key in THERMAL:
        e,p,z,_=control(key)
        T=design(key)['duration_ns']*.001
        r,_,pdf=distribution(D,T)
        x,w=nodes(2)
        a=w*np.interp(x,r,pdf)
        assert abs(a.sum()-1)<2e-5
        a/=a.sum()
        m=np.array([c.columns(setup(e,d),p,320)[[0,1,7,8]] for d in x])
        def loss(phi):
            L=abs(m.diagonal(axis1=1,axis2=2)@c.target(phi).conj())**2
            return (1-a@(L+(abs(m)**2).sum(axis=(1,2)))/20)*1e6
        assert loss(z)<min(loss(z+0.002),loss(z-0.002))
        assert abs(loss(z)-design(key)['coherent_avg_ppm'])<5.

def test_chart_data(monkeypatch):
    captures=[]
    monkeypatch.setattr(Figure,'savefig',lambda fig,*args,**kw: captures.append(fig))
    for path,tags in ((OUT,NOMINAL),(OUT/'thermal',THERMAL)):
        plot_budget(path,'unused.png',waves=tags,calibration='2.2 μm')
        fig=captures[-1]
        by_key={q['name']:q for q in c.read(path/'summary.csv')}
        source={(q['name'],q['source']):float(q['error_ppm']) for q in c.read(path/'budget.csv')}
        pauli={q['name']:q for q in c.read(path/'pauli_ppm.csv')}
        for j,tag in enumerate(tags):
            row=by_key[tag]
            label=fig.legends[0].get_texts()[j].get_text()
            assert f"{float(row['F_pct']):.4f}%" in label and f"{-float(row['z_rad']):+.5f} rad" in label
            a,b,g=fig.axes
            assert abs(a.containers[j][0].get_width()-source[tag,'control'])<1e-8
            for i,col in enumerate(['loss_ppm','leakage_ppm','Pauli_Haar_ppm']):
                assert abs(b.containers[i][j].get_width()-100*float(row[col])/float(row['error_ppm']))<1e-6
            assert abs(g.containers[j][2].get_height()-float(pauli[tag]['ZZ']))<1e-8
