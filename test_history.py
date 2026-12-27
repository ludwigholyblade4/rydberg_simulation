import numpy as np
from history_phase import power, kernel, SPEC, BASE
from history_mc import propagate


def test_half_power_and_servo():
    np.testing.assert_allclose(power(np.array([0,250e3,1e6])), [1,.5,1/17])
    f, red, ir, high = np.loadtxt(SPEC,delimiter=',',skiprows=1).T
    assert np.all(np.diff(f)>0)
    assert 8 < np.interp(1e6,f,high/ir) < 12
    assert 0.8e6 < f[np.argmax(red+4*ir)] < 1.05e6


def test_dc_and_parseval():
    # For an odd number of half cycles and a static detuning, loss = (delta/drive)^2.
    d = 1e6
    assert np.isclose(kernel(0,d,5)*d**2,1)
    assert kernel(0,d,4)*d**2 < 1e-24
    f=np.linspace(0,100*d,100001)
    assert np.isclose(np.trapezoid(kernel(f,d,5),f)*d,5*np.pi**2/8,rtol=1e-5)


def test_static_rabi():
    delta = np.array([0,.1,.3])
    z = propagate(np.repeat(delta[:,None],500,axis=1),1,.005,100)
    ratio = np.hypot(1,delta)
    def p(n):
        return (np.sin(n*np.pi*.5*ratio)/ratio)**2
    np.testing.assert_allclose(z,p(5)-p(4),atol=1e-12)


def test_blue_transfer():
    f,a,b,k,_=np.loadtxt(BASE/'phase_results/weighted_response.csv',delimiter=',',skiprows=1).T
    w=np.array([a,b])*k*1e6
    np.testing.assert_allclose(np.trapezoid(w,f),[.209,14.766],rtol=.001)
    np.testing.assert_allclose(np.trapezoid(w*power(f),f),[.000587,.04404],rtol=.002)
