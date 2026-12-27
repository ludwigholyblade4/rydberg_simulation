"""Independent checks on the phase convention, thermal integration and saved gates."""
from smooth_results import (control,solve,c,OUT,TAU,DESIGNS,S,HIGH,PEAK,Smooth,
                    HALF,single,wave,np,json,grid,sparse,data,distribution,duration,readv)
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
import cz108_average as baseline
from tune8 import coherent

def test_reference_rate_and_phase():
    p=Smooth()
    assert abs(HIGH-484.7697)<1e-7
    assert abs(p.duration*1e3-205.091)<1e-3
    assert abs(p.f0-S.ir**2/(2*S.delta))<1e-12
    assert abs(Smooth(S.blue*PEAK).f0-S.f)<1e-12
    for name,d,blue in DESIGNS:
        if not blue: continue
        _,_,p,_=control(name)
        t,x,env,chirp=wave(S,p,1201)
        mid=(x[1:]+x[:-1])/2
        np.testing.assert_allclose(env,env[::-1],atol=1e-13)
        assert min(env)>0 and abs(S.blue*max(env)-blue)<1.e-9
        h=single(S,env,chirp)
        # Check the derivative of the actual phase, including carrier correction.
        f=p.carrier+np.diff(p.phase(x))/(TAU*t[1])
        np.testing.assert_allclose(h[:,5,5],f,atol=3.e-5)
        np.testing.assert_allclose(h[:,5,5],p.rate(mid),atol=1.e-11)
        assert abs(h[600,5,5]-p.carrier-(p.linear+p.B*p.lam)*1.207/p.duration)<1e-10
        # B noise is applied to the atom, never to the programmed pulse.
        s=c.setting(r=d,db=c.SIG_B)
        np.testing.assert_allclose(wave(s,p,1201)[3],chirp,atol=1.e-12)
        actual=single(s,env,chirp)[:,5,5]-h[:,5,5]
        np.testing.assert_allclose(actual,c.transition(c.B+c.SIG_B)-c.transition(c.B),atol=1.e-12)

def test_gate_and_profiles():
    for name,d,blue in DESIGNS:
        _,edge,p,z=control(name)
        co=coherent(c.setting(edge,d),p,960)
        assert abs(z-co['z_rad'])<1.e-8 and co['fidelity']>.99999
        path=c.read(OUT/f'{name}_path.csv')
        pulse=c.read(OUT/f'{name}_waveform.csv')
        assert len(path)==1201 and len(pulse)==1200
        assert float(path[0]['P11_return'])==1.
        assert abs(float(path[-1]['t_ns'])-co['duration_ns'])<1e-6
        assert abs(float(path[-1]['outside']))<1.e-5
        if blue:
            phi=np.array([float(r['total_phase_rad']) for r in pulse])
            f=np.array([float(r['total_rate_MHz']) for r in pulse])
            np.testing.assert_allclose(np.diff(phi)/(TAU*duration(name)/1200),.5*(f[1:]+f[:-1]),atol=.0001)

def test_geometry_and_interpolation():
    for d in [2.,2.5]:
        r,xy,p=distribution(d,.334)
        # Exact second moment of independent displacements including expansion.
        sig2=2*(c.W[:3]**2+(.334*c.W[3:]/2)**2)
        for pdf,num in [(xy,2),(p,3)]:
            assert abs(simpson(pdf*r**2,x=r)-d*d-sig2[:num].sum())<2e-7
    # Compare sparse noise differences against the original fully sampled run.
    x=sparse(2.5)
    name='edge60'
    delta=lambda r: baseline.curve(name,'total')(r)-baseline.curve(name,'quiet')(r)
    coarse=CubicSpline(x,delta(x))
    assert abs(baseline.integrate(name,coarse)[0]-baseline.integrate(name,delta)[0])<1.

def test_saved_budgets():
    summary=c.read(OUT/'summary.csv')
    assert {r['name'] for r in summary}=={k for k,_,_ in DESIGNS}
    for row in summary:
        name=row['name']
        budget=[q for q in c.read(OUT/'budget.csv') if q['name']==name]
        for key in ('error_ppm','loss_ppm','leakage_ppm','Pauli_Haar_ppm'):
            assert abs(sum(float(r[key]) for r in budget)-float(row[key]))<1.e-4
        assert abs(sum(float(row[k]) for k in ('loss_ppm','leakage_ppm','Pauli_Haar_ppm'))-
                1e4*(100-float(row['F_pct'])))<1e-5
        weights=next(q for q in c.read(OUT/'pauli_ppm.csv') if q['name']==name)
        assert abs(sum(float(weights[k]) for k in c.LABELS)+
                float(row['loss_ppm'])+float(row['leakage_ppm'])-1.e6)<1e-4
        noise=c.read(OUT/f'{name}_noise.csv')
        assert min(float(q['retained']) for q in noise)>.999999
        assert abs(float(c.read(OUT/f'{name}_convergence.csv')[0]['delta_ppm']))<5.
