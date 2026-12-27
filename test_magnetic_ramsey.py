import pytest
from magnetic_ramsey import (first_crossing, threshold, magnetic_time, K_ON, K_CLOCK,
                              B0, t2, chi, background, read_psd, np)


def test_scan_matches_bias():
    for light in [False,True]:
        for s in [0,1,10,30,100]:
            t=first_crossing(s,light)
            np.testing.assert_allclose(t,t2(B0,s,light=light),atol=1e-10)
            if s:
                np.testing.assert_allclose(threshold(t,light),s,rtol=1e-7)
    assert 3.6<threshold(.99*first_crossing())<3.7
    assert 2300<magnetic_time(10,K_CLOCK)<2310


def test_ramsey_characteristic():
    x,w=np.polynomial.hermite.hermgauss(32)
    for s in [5,10,30]:
        t=magnetic_time(s)
        c=np.exp(2j*np.pi*K_ON*t*s*np.sqrt(2)*x)@w/np.sqrt(np.pi)
        np.testing.assert_allclose(abs(c),np.exp(-1),atol=1e-12)
        np.testing.assert_allclose(chi(t,s)-background(t),1,atol=1e-12)


def test_psd_zero_limit_and_null(tmp_path):
    p=tmp_path/'field.csv'
    p.write_text("Hz,SB_mG2_per_Hz\n49,0\n50,100\n51,0\n")
    data=read_psd(p)
    np.testing.assert_allclose(first_crossing(noise=data),first_crossing(10),atol=1e-6)
    f=np.array([1e6]),np.array([100.])
    np.testing.assert_allclose(chi(5,noise=f),background(5),atol=1e-10)
    p.write_text('Hz,SB_mG2_per_Hz\n0,10\n1,-1\n')
    with pytest.raises(ValueError):
        read_psd(p)
