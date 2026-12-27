"""Trace calibration, frequency-response normalization and Ramsey checks."""
import numpy as np
from phase_graphs import (digitize,interpolate,kernels,CFG,FR,ROOT,S,P,grid,
                          spectrum,time_1e,decoherence,response)
from laser_noise import ramsey


def test_scale():
    for i,low,high in [(1,-100.,-140.),(2,-33.,-121.5)]:
        f,y=digitize(i)
        assert f[0]==1 and f[-1]==2e7 and np.all(np.diff(f)>0)
        assert abs(y[0]-low)<1. and abs(np.median(y[f>3e6])-high)<.4
        np.testing.assert_allclose(interpolate(f,(f,y)),10**(y/10))
        assert interpolate(3e7,(f,y))==0.


def test_kernel_equivalence():
    f=np.geomspace(1.,2e7,51)
    np.testing.assert_allclose(kernels(f,160),response(S,P,160,f,0.)[2:],
                               rtol=1e-11,atol=1e-13)


def test_visibility_and_normalization():
    f,psd=spectrum(ROOT/"example_psd.csv")
    totals=psd[2]+psd[3]
    times=[0.,.5,5.,6.]
    np.testing.assert_allclose([np.exp(-decoherence(t,f,totals)) for t in times],
                                ramsey(times,CFG,f,psd,S.tau_r),atol=1e-12)
    f=grid()
    t0=time_1e(f,0.*f)
    t1,t2=[time_1e(f,2*interpolate(f,digitize(i))) for i in (1,2)]
    assert t0>t1>t2
    assert abs((t1-t2)*1000-.1)<.02
