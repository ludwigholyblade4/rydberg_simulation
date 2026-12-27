"""Numerical checks on independent physical conventions and spectral response."""
import numpy as np
from dataclasses import replace
from eight import Setup, Pulse, TAU, channel, pieces, wave, single
from laser_noise import (Fields,fields,ramsey,example,weights,tone,response,
                         residual,dressing,doppler_kHz)


def test_power_and_frequency_mapping():
    s = Setup()
    env,chirp = np.ones(2),np.zeros(2)
    y = np.array([[.21,-.19],[-.19,.21],[.1,.2],[.3,.4]])
    bare = single(s,env,chirp)
    h = single(s,env,chirp,laser=fields(y,20.))
    np.testing.assert_allclose(h[:,1,2]/bare[:,1,2],[1.1,.9])
    np.testing.assert_allclose(h[:,2,5]/bare[:,2,5],[.9,1.1])
    np.testing.assert_allclose(h[:,2,2]-bare[:,2,2],y[2])
    np.testing.assert_allclose(h[:,5,5]-bare[:,5,5],y[2]+y[3]+20*y[1])
    # The native shift should be close to -Omega_ir^2/(4*Delta).
    assert np.isclose(dressing(s),-s.ir**2/(4*s.delta),rtol=.01)


def test_zero_noise_and_static_phase():
    s,p,n = Setup(),Pulse(),16
    zeros = np.zeros((4,n))
    zeros[2] = tone(wave(s,p,n)[0],0.,.2)
    np.testing.assert_allclose(channel(s,p,n)[0],channel(s,p,n,laser=fields(zeros,20))[0],
                               atol=1e-12,rtol=0)


def test_psd_and_ramsey():
    hz,psd = example()
    np.testing.assert_allclose(np.sqrt(weights(hz,psd).sum(axis=1)),[.003,.002,.015,.010])
    cfg = dict(temperature_uK=5.,other_local_kHz=10.,ir_slope_MHz=20.)
    t = residual(cfg)
    np.testing.assert_allclose(ramsey([0,t],cfg,hz,psd*0,np.inf),[1,np.exp(-1)])
    np.testing.assert_allclose(doppler_kHz(4),2*doppler_kHz(1))
    # Slow IR fluctuations are equivalent to a Gaussian quasi-static detuning.
    f = np.array([.1,.2])
    slow = np.zeros((4,2))
    slow[1] = .002**2/.1
    np.testing.assert_allclose(ramsey([t],cfg,f,slow,np.inf),np.exp(-1-2*(np.pi*t*.04)**2))


def test_spectral_kernel_vs_nonlinear_propagation():
    s,p,n = Setup(),Pulse(),144
    f = 4.6
    extra = 20.-dressing(s)
    t = wave(s,p,n)[0]
    def propagate(y):
        w = np.eye(49)[:,[0,1,7,8]]
        for u in pieces(s,p,n,full=False,laser=fields(y,extra)):
            w = u@w
        return w
    ref = propagate(np.zeros((4,n)))
    expected = response(s,p,n,np.array([f*1e6]),extra)[:,0]
    for k in range(4):
        eps = .0001
        values = []
        for phase in np.arange(4)*np.pi/2:
            y = np.zeros((4,n))
            y[k] = eps*(np.sqrt(2)*np.cos(TAU*f*(t[1:]+t[:-1])/2+phase)
                        if k<2 else tone(t,f,phase))
            m = ref.conj().T@propagate(y)
            values.append(1-(np.linalg.norm(m)**2+abs(np.trace(m))**2)/20)
        np.testing.assert_allclose(np.mean(values)/eps**2,expected[k],rtol=.001,atol=.0001)
