import numpy as np
from bias_field import (OUT,read,single,setup,B0,transition,clock,split,t2,slope,
                        S,U,W,BASE_OMEGA,E0,ZE,P,coherent,levels,weights,FREQ,SPEC,FB,BLUES)
from phase_graphs import decoherence,FR
from scipy.optimize import brentq


def test_rb_energies():
    assert abs((clock(1)-clock(0))*1e6-575.15)<.1
    assert abs(split(B0)-24)<.2
    assert abs(slope(B0)-1.424)<.002
    np.testing.assert_allclose(np.linalg.eigvalsh(ZE),[-.93518,.93238,2.79995],atol=.005)


def test_fixed_rabi():
    for b in [2.,8.5,15.,30.]:
        s=setup(b)
        h=single(s,np.ones(1),np.zeros(1))[0]
        np.testing.assert_allclose(h,h.T)
        # Strip the common programmed ramp before evaluating the leading Raman coupling.
        hi=h[2:5,2:5]-h[5,5]*np.eye(3)
        np.testing.assert_allclose(hi,E0+levels(b)[4])
        om=2*h[1,2:5]@np.linalg.solve(hi,h[2:5,5])
        np.testing.assert_allclose(om,S.blue*S.ir*BASE_OMEGA/2,rtol=1e-10)
        np.testing.assert_allclose(h[5,5]-h[6,6],split(b))


def test_drift_sign():
    def h(db):
        return single(setup(B0,db),np.ones(1),np.zeros(1))[0]
    a,b=h(0),h(.1)
    np.testing.assert_allclose(b[5,5]-a[5,5],transition(B0+.1)-transition(B0))
    np.testing.assert_allclose(b[0,0]-a[0,0],clock(B0)-clock(B0+.1))


def test_ramsey_limits():
    def chi(t):
        return (decoherence(t,FB,BLUES[1])
                +2*np.sin(np.pi*t*1e-6*FR)**2@weights(FREQ,SPEC[3]))
    np.testing.assert_allclose(t2(B0),brentq(lambda t:chi(t)-1,0,10),atol=1e-9)
    assert t2(B0)>t2(B0,10)>t2(B0,30)
    assert t2(20,20)<t2(B0,8.5)
    assert t2(B0,10,light=False)>t2(B0,10)


def test_simulation_outputs():
    rows=read(OUT/'scan.csv')
    data={float(r['B_G']):r for r in rows}
    assert list(data)==[float(r['B_G']) for r in read(OUT/'tuned.csv')]
    assert float(data[4]['CZ2_pct'])<float(data[B0]['CZ2_pct'])
    assert abs(float(data[20]['CZ2_pct'])-float(data[B0]['CZ2_pct']))<.001
    for r in read(OUT/'checks.csv'):
        if float(r['drift_mG'])==0:
            assert abs(float(r['background_pct'])-float(data[float(r['field_G'])]['background_pct']))<.0001
    np.testing.assert_allclose(coherent(setup(B0),P,320)['fidelity'],
                               float(data[B0]['fidelity']),atol=2e-7,rtol=0)
