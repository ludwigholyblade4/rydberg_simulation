import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from gate import Pulse, TAU, evolve, calibrate, diagnostics, grid
from budget import jump_cost, isometry, normal_rule, estimate
from atoms import spectrum


def test_independent_lab_phase_integrator():
    # Complex drive in a fixed frame vs real drive in the rotating phase frame.
    p = Pulse()
    f,v = 4.6,450.
    t,u,a,_,pair = evolve(p,f,v,960)
    def derivative(time,y):
        phase = p.phase(TAU*f*time)
        g = f*np.exp(1j*phase)/2
        h = np.array([[0,g.conjugate()],[g,0]])
        hh = np.kron(h,np.eye(2))+np.kron(np.eye(2),h)
        hh[-1,-1] += v
        return -1j*TAU*np.r_[h@y[:2],hh@y[2:]]
    sol = solve_ivp(derivative,[0,t[-1]],[1+0j,0,1,0,0,0],method="DOP853",
                    atol=1e-11,rtol=1e-10,t_eval=t)
    assert sol.success
    np.testing.assert_allclose(sol.y[0],a[:,0],atol=1e-5)
    np.testing.assert_allclose(sol.y[2],pair[:,0],atol=1e-5)


def test_noninteracting_factorization():
    for extra in (False,True):
        _,_,a,b,ab = evolve(Pulse(),4.6,0,250,(.15,-.2),neighbor=extra)
        np.testing.assert_allclose(ab,np.einsum("ti,tj->tij",a,b).reshape(ab.shape),atol=1e-11)


def test_calibration_and_area():
    q = calibrate(Pulse(),4.6,450)
    t,u,_ = grid(q,4.6,960,.02)
    assert abs(u[-1]/TAU-q.cycles)<1e-7
    run = evolve(q,4.6,450,960,edge=.02)
    assert diagnostics(run)["fidelity"]>1-1e-7
    w = isometry(run)
    np.testing.assert_allclose(w.conj().swapaxes(1,2)@w,np.tile(np.eye(4),(len(t),1,1)),atol=1e-11)


def test_lindblad_jump_cost():
    # Projector |1><1| on each qubit yields 2*(1/2 - (2+4)/20) per unit time.
    w = np.zeros((2,9,4))
    w[:,[0,1,3,4]] = np.eye(4)
    bra = np.array([[0,1,0]]*2)
    np.testing.assert_allclose(jump_cost(w,bra,(0,1),1.,np.arange(2)),(.4,1))


def test_noise_rule_and_zero_noise():
    rule = normal_rule(5)
    np.testing.assert_allclose([sum(w*x**k for x,w in rule) for k in (0,1,2,4)],[1,0,1,3],atol=1e-14)
    s = json.loads(Path(__file__).with_name("settings.json").read_text())
    s.update(steps=240,T2star_us=np.inf,relative_distance_rms_um=0.,quadrature_order=3)
    errors,stats = estimate(Pulse(),450,s)
    for name in ("T2star","position","cross"):
        assert abs(errors[name])<1e-12
    assert np.isclose(1-sum(errors.values()),stats["estimated_fidelity"])


def test_atomic_packages():
    rows,info = spectrum(53,2.)
    hz_sum = sum(row["freq_GHz"] for row in rows[:2])*1e9
    assert abs(hz_sum-info["two_photon_THz"]*1e12)<1.
    assert 470<info["V_over_h_MHz"]<510
    assert 420<rows[0]["vacuum_nm"]<421
    assert 1014<rows[1]["vacuum_nm"]<1016
