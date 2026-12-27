"""Independent checks of noise integration, field bases, frequency response and calibration."""
from magnetic_static import (OUT,curve,expected,F0,N,Z,P,setup,B0,read,transition,np,json)
from magnetic_response import field_h,propagate,response,measured
from bias_field import split,fidelity,levels
from eight import single,wave
import pytest


def test_dc_ensemble():
    fun=curve(read(OUT/'samples.csv'))
    np.testing.assert_allclose(fun(0)[0],F0,atol=1e-12,rtol=0)
    np.testing.assert_allclose(expected(fun,0),0,atol=1e-10)
    info=json.loads((OUT/'validation.json').read_text())
    assert abs(expected(fun,100)[0]-info['gh7_ppm_100mG'])<.01
    assert abs(expected(fun,10)[0]-30.14)<.02
    for r in read(OUT/'limits.csv'):
        np.testing.assert_allclose(expected(fun,float(r['sigma_mG']))[0],
                                   float(r['budget_ppm']),atol=1e-5)
    with pytest.raises(ValueError):
        expected(fun,100,1)


def test_fixed_53s_basis():
    n=24
    db=.002
    t,h,dh,_=field_h(n)
    _,_,env,chirp=wave(setup(B0),P,n)
    # Compare a real field shift transformed into the reference 53S basis.
    new=single(setup(B0,db),env,chirp)
    basis=np.column_stack(levels(B0)[2:4])
    moved=np.column_stack(levels(B0+db)[2:4])
    change=np.eye(7)
    change[5:,5:]=np.linalg.lstsq(basis,moved,rcond=None)[0]
    np.testing.assert_allclose(change@new@change.T,h+db*dh,atol=1e-8,rtol=0)
    np.testing.assert_allclose(propagate(10,10),fidelity(setup(B0,.01),P,Z,N),atol=2e-9,rtol=0)


def test_spectral_response_and_sites():
    f=np.array([0.,50.,1e6,5.14e6,10e6])
    k=response(f)
    assert (k>=0).all()
    np.testing.assert_allclose(k[:,0],k[:,4]+k[:,5],atol=1e-12)
    np.testing.assert_allclose(k[:,2],.5*(k[:,0]+k[:,1]))
    assert k[3,0]>k[0,0]>k[2,0]>k[4,0]
    assert k[0,3]<.001
    test=read(OUT/'tone_checks.csv')
    assert len(test)>=8
    for r in test:
        assert abs(float(r['predicted_ppm'])-float(r['propagated_ppm']))<.02


def test_feedforward():
    tr=read(OUT/'tracking.csv')
    for r in tr:
        db=float(r['offset_mG'])
        assert abs(float(r['extra_ppm']))<2
        np.testing.assert_allclose(float(r['IR_adjust_kHz']),1e3*(transition(B0+db*.001)-transition(B0)))


def test_psd_units(tmp_path):
    p=tmp_path/'field.csv'
    p.write_text("Hz,SB_mG2_per_Hz\n49,0\n50,100\n51,0\n")
    r=measured(p)
    np.testing.assert_allclose(r['rms_mG'],10)
    np.testing.assert_allclose(r['magnetic_loss_ppm'],30.20913,atol=.0001)
    p.write_text("Hz,SB_mG2_per_Hz\n0,1\n1,-1\n")
    with pytest.raises(ValueError):
        measured(p)
