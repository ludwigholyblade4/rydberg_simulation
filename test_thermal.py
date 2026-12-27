"""Unit tests and independent on-disk validations of thermal release simulations."""
from thermal_scan import Trap,K,KB,M,TG,release,nonmotional,moments,np,OUT,AXES
from thermal_gate import S,model,read,RS,D,LASER
from scipy.constants import hbar
from magnetic_ramsey import background


def test_physical_scales():
    tr=Trap()
    assert tr.wavelength==.850 and tr.depth==5. and tr.waist==1.
    assert AXES=={'radial':1}
    assert abs(tr.u-239.962)<.001
    assert abs(tr.omega[0]*1e3/(2*np.pi)-48.2287)<.001
    assert abs(TG-.358284)<1e-6
    assert abs(1/K-.71747)<.00001
    w=tr.widths(0)
    np.testing.assert_allclose(w[:3]*w[3:]*1e-6,hbar/(2*M),rtol=1e-10,atol=0.)
    np.testing.assert_allclose(tr.widths(100)[3:]**2*M/KB,100,rtol=6e-5)


def test_release_and_recapture_boundary():
    tr=Trap()
    speed=np.sqrt(2*tr.u*KB/M)
    a=np.zeros((6,3))
    a[3]=speed*np.array([0,.9999,1.01])
    _,initial,final,dh=release(tr,np.ones(6),a)
    assert initial.tolist()==[True,True,False]
    assert final.tolist()==[True,False,False]
    assert dh[0]==0 and dh[1]>0
    # Match the radial spring curvature of the unexpanded Gaussian well.
    p=np.array([1.e-4,0,0])
    np.testing.assert_allclose(tr.potential(p)+tr.u,.5*M/KB*(tr.omega[0]*p[0])**2,rtol=1e-7)


def test_ramsey_recovers_classical_limit():
    t=5.2
    doppler=K*np.sqrt(5*KB/M)
    for light in [True,False]:
        np.testing.assert_allclose(nonmotional(t,light)*np.exp(-2*(np.pi*doppler*t)**2),
                                   np.exp(-background(t,light)),rtol=1e-12)


def test_detuning_moments():
    pts,weights=np.polynomial.hermite.hermgauss(4)
    u=.012
    v=-.02
    m=np.zeros(6)
    for a,wa in zip(pts,weights):
        for b,wb in zip(pts,weights):
            m+=wa*wb/np.pi*moments(u+.01*np.sqrt(2)*a,v+.01*np.sqrt(2)*b,0)
    np.testing.assert_allclose(m,moments(u,v))


def test_thermal_outputs():
    assert len(RS)==180
    curve=model()
    for path in [OUT,OUT/'planar']:
        rows=read(path/'temperature.csv')
        assert len(rows)>=16 and all(r['axis']=='radial' for r in rows)
        for r in rows:
            v=lambda k:float(r[k])
            f_nominal=curve(D)@moments(0.,0.)-LASER
            residual=sum(v(k) for k in ['doppler_ppm','spacing_ppm','release_ppm'])
            assert abs(v('CZ_pct')-(100*f_nominal-1e-4*residual))<1.e-9
            assert v('T2_IRoff_us')>v('T2_IRon_us')>0.
            assert v('F_given_retrap_pct')+1e-9>=v('CZ_pct')
        assert np.all(np.diff([float(r['T2_IRon_us']) for r in rows])<0)
        five=next(r for r in rows if float(r['temp_uK'])==5.)
        assert abs(float(five['T2_IRon_us'])-5.849)<.005
        assert float(five['pair_loss_ppm'])<1e-4
        assert 99.74<float(five['CZ_pct'])<99.78
    for r in read(OUT/'moving_check.csv'):
        if float(r['r_mid_um'])<=2.65:
            assert abs(float(r['change_ppm']))<1
    for r in read(OUT/'direct_check.csv'):
        if float(r['r_um'])<=2.7:
            assert abs(float(r['interpolation_ppm']))<1
