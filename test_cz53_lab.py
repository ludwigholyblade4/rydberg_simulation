"""Regression checks for the actual-parameter 53S calculation."""
import pytest
from cz53_lab_results import *
NAMES=['TO','edge60','thermal60']

def test_drive_and_lifetimes():
    assert abs(gap(SCALE)[0]-4.194)<1.e-7
    assert abs(gap(1.)[0]-4.96357)<1.e-4
    assert np.allclose(intensity(np.array([0,.0035,.0235,.027])),[0,.1,.9,1.])
    s=setup()
    assert s.blockade==269.50 and s.tau_e==.110 and s.tau_r==73.
    assert s.applied==10.8 and s.distance==2.2
    h=e.single(s,np.array([1.]),np.array([.1]))[0]
    np.testing.assert_allclose(h,h.T)
    np.testing.assert_allclose(h[2:5,1]*2,BB)
    np.testing.assert_allclose(h[2:5,5]*2,II)
    np.testing.assert_allclose(h.diagonal()[2:5]-h[5,5],DET)
    np.testing.assert_allclose(h[5,5],.1+SHIFT_I-SHIFT_B)
    d=e.single(s,np.array([1.]),np.array([.1]),laser=Fields(ir_field=1.01))[0]
    np.testing.assert_allclose(d[5,5],h[5,5])

def test_thermal_units_and_common():
    for trap,t,f in zip(TRAPS,STAGES['transfer'],[45.699,51.578]):
        w=widths(trap,t)
        assert abs(w[3]*KB_EFF*1000-f)<.001
        assert w[2]==trap.widths(10.)[2]
    u,y,sig=.135,-.358,.151
    m=np.array([[u**j*y**k for j,k in POWERS]])
    x,w=np.polynomial.hermite.hermgauss(5)
    ref=np.array([w@((u+x*np.sqrt(2)*sig/CSTEP)**j*y**k)/np.sqrt(np.pi)
                  for j,k in POWERS])
    np.testing.assert_allclose(gaussian(m,sig)[0],ref,atol=1.e-13)

@pytest.mark.parametrize('name',NAMES)
def test_interpolation_and_awg(name):
    resp=Response(name)
    with np.load(OUT/f'{name}_response.npz') as data:
        for i,(u,y) in enumerate(NODES):
            for j in (4,18,41):
                val=resp.evaluate(data['x'][j],u*CSTEP,y*DSTEP)
                np.testing.assert_allclose(val,data['v'][j,i],atol=1.e-6)
                swap=resp.evaluate(data['x'][j],u*CSTEP,-y*DSTEP)
                np.testing.assert_allclose(swap,val[SWAP],atol=1.e-4)
    for row in resp.check(name):
        if row['r_um']<=2.5:
            assert abs(row['delta_ppm'])<10.
    p,z,n=load(name)
    ctl=next(q for q in c.read(OUT/'calibrated_controls.csv') if q['name']==name)
    rows=c.read(OUT/f'{name}_waveform.csv')
    assert abs(float(ctl['virtual_z_rad'])+z)<1e-10
    assert abs(p.duration-len(rows)*SAMPLE)<1.e-10
    _,_,env,chirp=e.wave(setup(),p,len(rows))
    h=e.single(setup(),env,chirp)
    np.testing.assert_allclose([float(r['phase_rate_MHz']) for r in rows],h[:,5,5],atol=2e-10)
    np.testing.assert_allclose([float(r['power']) for r in rows],env**2)
    if name!='thermal60':assert abs(nominal(p,1920)['z_rad']-z)<1.e-9

@pytest.mark.parametrize('stage',list(STAGES))
def test_budgets(stage):
    def rows(tab,name):
        return [v for v in c.read(OUT/(tab+'.csv')) if v['name']==name and v['stage']==stage]
    for name in NAMES:
        b,=rows('summary',name)
        pauli,=rows('pauli_ppm',name)
        geom,=rows('geometry',name)
        err=float(b['error_ppm'])
        assert float(geom['out_of_grid_pairs'])==0
        assert abs(sum(float(r['error_ppm']) for r in rows('budget',name))-err)<1e-6
        assert abs(sum(float(r['share_pct']) for r in rows('types',name))-100)<1e-6
        probs=np.array([float(pauli[key]) for key in c.LABELS])
        assert probs.min()>=0
        noncode=float(b['loss_ppm'])+float(b['leakage_ppm'])
        assert abs(noncode+probs.sum()-1.e6)<1.e-5
        assert abs(noncode+.8*probs[1:].sum()-err)<1e-5
        assert abs((1.-float(b['recapture_ppm'])*1e-6)*float(b['F_internal_pct'])-float(b['F_pct']))<1.e-8
        sens={r['setting']:float(r['F_pct']) for r in rows('sensitivity',name)}
        assert sens['Ramsey_1.03']<sens['Ramsey_1.39']<sens['without_common']
        assert abs(sens['sheet_149']-float(b['F_pct']))<1e-8
