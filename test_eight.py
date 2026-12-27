"""Physics and numerical checks of the 8 x 8 two-atom calculation."""
from dataclasses import replace
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply
from eight import (U,W,BE,BR,Setup,Pulse,TAU,CODE,DIAG,I,J,channel,metrics,choi,
                   damp,decay_map,columns,pieces,single,wave,target)
from tune8 import coherent


def test_clebsch_conventions():
    assert abs(U@W)<1e-15
    np.testing.assert_allclose([(U+W)@(U+W),(U+W)@U,(U+W)@W],[4/3,1,1/3])
    np.testing.assert_allclose([BE.sum(),BR.sum()],[1,1])


def test_double_emission():
    s,dt = Setup(),.35
    initial = np.zeros((1,64,64))
    initial[0,21,21]=1 # |e1,r+>
    def local(k,tau,branch):
        v = np.zeros(8)
        v[k] = np.exp(-dt/tau)
        v[[0,1,7]] = branch*(1-v[k])
        return v
    pop = np.kron(local(2,s.tau_e,BE),local(5,s.tau_r,BR))
    np.testing.assert_allclose(damp(initial,decay_map(s,dt))[0],np.diag(pop),atol=1e-15)


def test_cz_metric_and_erasure():
    z = -.7
    rho = np.zeros((10,64,64),complex)
    rho[np.arange(10),CODE[I],CODE[J]]=target(z)[I]*target(z)[J].conj()
    assert np.isclose(metrics(rho,z)["fidelity"],1.)
    rho *= .9
    rho[DIAG,63,63] = .1
    np.testing.assert_allclose([metrics(rho,z)[k] for k in ("fidelity","lost","leakage")],[.9,.1,.1])


def test_unitary_limit():
    s,p = Setup(tau_e=np.inf,tau_r=np.inf),Pulse()
    x = (.4,-.23,.35)
    w = columns(s,p,40,x)
    r,_ = channel(s,p,40,x)
    v = np.zeros((64,4),complex)
    v[[8*i+j for i in range(7) for j in range(7)]]=w
    np.testing.assert_allclose(r,np.einsum("ai,bi->iab",v[:,I],v[:,J].conj()),atol=1e-11)


def test_full_choi_and_trace():
    r,path = channel(Setup(),Pulse(),50,collect=True)
    c = np.empty((4,64,4,64),complex)
    c[I,:,J,:] = r
    c[J,:,I,:] = r.conj().swapaxes(1,2)
    np.testing.assert_allclose(np.trace(c,axis1=1,axis2=3),np.eye(4),atol=1e-11)
    assert np.linalg.eigvalsh(c.reshape(256,256)).min()>-1e-11
    np.testing.assert_allclose(path[:,1:9].sum(axis=1),2,atol=1e-11)
    np.testing.assert_allclose(path[:,-1],1,atol=1e-11)


def test_independent_liouvillian():
    """Compare one fixed midpoint to a direct 4096 x 4096 Lindblad exponential."""
    s,p = Setup(edge=0.),Pulse()
    dt = .00008
    n = 2
    p = replace(p,cycles=s.f*dt*n,amplitude=0)
    _,_,env,chirp = wave(s,p,n)
    h = np.zeros((8,8))
    h[:7,:7] = single(s,env,chirp)[0]
    pair = np.kron(h,np.eye(8))+np.kron(np.eye(8),h)
    pair[[45,46,53,54],[45,46,53,54]] += s.blockade
    pair = sp.csr_matrix(pair)
    eye = sp.eye(64)
    gen = -1j*TAU*(sp.kron(pair,eye)-sp.kron(eye,pair.T))
    for i in range(2,7):
        branch,tau = (BE,s.tau_e) if i<5 else (BR,s.tau_r)
        for k,weight in zip([0,1,7],branch):
            jump = sp.csr_matrix(([np.sqrt(weight/tau)],([k],[i])),shape=(8,8))
            for L in (sp.kron(jump,sp.eye(8)),sp.kron(sp.eye(8),jump)):
                d = L.T@L
                gen += sp.kron(L,L)-.5*(sp.kron(d,eye)+sp.kron(eye,d.T))
    psi = np.eye(64)[[9,21,45,46]].sum(axis=0)/2
    r = np.outer(psi,psi).astype(complex)
    direct = expm_multiply(dt*gen,r.ravel()).reshape(64,64)
    errors = []
    for m in (1,2,4):
        u = next(pieces(s,replace(p,cycles=p.cycles/m),n))
        half = decay_map(s,dt/(2*m))
        approx = r[None]
        for _ in range(m):
            approx = damp(u@damp(approx,half)@u.conj().T,half)
        errors.append(np.linalg.norm(approx[0]-direct))
    assert errors[-1]<1e-6 and errors[0]>10*errors[-1],errors
