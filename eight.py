"""Two 87Rb atoms. H/h in MHz, t in us. No adiabatic elimination."""
from dataclasses import dataclass, replace
from itertools import combinations_with_replacement
import numpy as np
from gate import Pulse, grid, TAU

# Local states: |0>, |1>, |6P,F'=1,2,3>, |53S,+>, |53S,->, |loss>.
# 6P mF=1, columns of <F',1 | mJ,1-mJ> for mJ=3/2 and 1/2.
U = np.sqrt([.3,.5,.2])
W = np.array([-np.sqrt(.4),0.,np.sqrt(.6)])/np.sqrt(3.)
BE = np.array([.1354,.2504,.6142])
BR = np.array([.053,.053,.894])
CODE = np.array([0,1,8,9])
PAIRS = list(combinations_with_replacement(range(4),2))
I,J = np.array(PAIRS).T
DIAG = np.flatnonzero(I==J)
# Tensor embedding of the driven subspace, retaining loss in the density matrices.
ACTIVE = np.flatnonzero((np.arange(64)%8!=7)&(np.arange(64)//8!=7))
RR = np.isin(np.arange(7),[5,6])
BLOCK = np.diag(np.outer(RR,RR).ravel().astype(float))


@dataclass(frozen=True)
class Setup:
    blue: float = 237.
    ir: float = 303.
    delta: float = 7800.
    split: float = 24.
    blockade: float = 450.
    hyperfine: float = 6800.
    edge: float = .020
    tau_e: float = .110
    tau_r: float = 88.
    t2: float = 3.
    distance: float = 2.
    rms: float = .10
    neighbor: bool = True
    blue_gain: float = 1.0  # physical field error, leaves programmed control unchanged
    trim: float = 0.  # additional two-photon diagonal offset (MHz)

    @property
    def f(self):
        return self.blue*self.ir/(2*self.delta)


def wave(s,p,n):
    if hasattr(p, "sample_wave"):
        return p.sample_wave(s,n)
    t,u,env = grid(p,s.f,n,s.edge)
    # In the gauge with positive real couplings, both e and r acquire dphi/dt.
    chirp = s.f*env*p.slope(.5*(u[1:]+u[:-1]))
    return t,u,env,chirp


def single(s,env,chirp,offset=0.,laser=None):
    """The 7 driven states. State 7 is a dark sink with zero Hamiltonian."""
    b = s.blue*env
    h = np.zeros((len(env),7,7))
    h[:,0,0] = -s.hyperfine
    # Reference red detuning from F'=2. Subtract the leading light shifts
    # by programming a frequency correction on the blue drive.
    shift = s.ir**2/(4*s.delta)-b**2/(3*s.delta)+s.trim
    ramp = chirp+shift
    b = b*s.blue_gain
    ir = s.ir
    if laser is not None:
        # Both sites see the same optical fields. Keep the programmed
        # compensation fixed when intensity or frequency fluctuates.
        b = b*laser.blue_field
        ir = ir*laser.ir_field
        ramp = ramp+laser.blue_frequency
        offset = offset+laser.ir_frequency+laser.extra_shift
    for k,sep in enumerate((-51.,0.,87.)):
        h[:,k+2,k+2] = s.delta+sep+ramp
        h[:,k+2,0] = h[:,0,k+2] = b*(U[k]-W[k])/2
        h[:,k+2,1] = h[:,1,k+2] = b*(U[k]+W[k])/2
        h[:,k+2,5] = h[:,5,k+2] = ir*U[k]/2
        if s.neighbor:
            h[:,k+2,6] = h[:,6,k+2] = ir*W[k]/2
    h[:,5,5] = ramp+offset
    h[:,6,6] = ramp+offset-s.split
    if hasattr(s, "field_terms"):
        s.field_terms(h,env,b,ir)
    return h


def unitary(h,dt):
    values,vec = np.linalg.eigh(h)
    return (vec*np.exp(-1j*TAU*dt*values)[:,None,:]) @ vec.swapaxes(1,2)


def pieces(s,p,n,sample=(0.,0.,0.),full=True,chunk=96,laser=None):
    """Yield midpoint propagators. Embed exact loss sectors as direct sums."""
    x,y,z = sample
    t,_,env,chirp = wave(s,p,n)
    sigma = np.sqrt(2)/(TAU*s.t2)
    v = s.blockade/(1+z*s.rms/s.distance)**6
    a = single(s,env,chirp,sigma*x,laser)
    b = a if x==y else single(s,env,chirp,sigma*y,laser)
    for start in range(0,n,chunk):
        ha,hb = a[start:start+chunk],b[start:start+chunk]
        hab = (np.einsum('tij,kl->tikjl',ha,np.eye(7))+
               np.einsum('ij,tkl->tikjl',np.eye(7),hb)).reshape(-1,49,49)
        uu = unitary(hab+v*BLOCK,t[1])
        if full:
            big = np.zeros((len(ha),64,64),complex)
            big[:,ACTIVE[:,None],ACTIVE] = uu
            big[:,7:63:8,7:63:8] = unitary(ha,t[1])
            big[:,56:63,56:63] = unitary(hb,t[1])
            big[:,63,63] = 1.
            uu = big
        yield from uu


def columns(s,p,n,sample=(0.,0.,0.)):
    w = np.eye(49,dtype=complex)[:,[0,1,7,8]]
    for op in pieces(s,p,n,sample,False):
        w = op@w
    return w


def z_phase(w):
    a,b,c,d = np.diag(w[[0,1,7,8]])
    # Linearized optimal common phase for a small residual conditional phase.
    return np.angle((b+c)/a)+.5*np.angle(-a*d/(b*c))


def target(z):
    return np.array([1,np.exp(1j*z),np.exp(1j*z),-np.exp(2j*z)])


def decay_map(s,dt):
    """Exact local amplitude damping. All reservoirs feed stable states only."""
    p = -np.expm1(-dt/np.array([s.tau_e]*3+[s.tau_r]*2))
    transfer = np.column_stack([BE]*3+[BR]*2)*p
    survival = np.ones(8)
    survival[2:7] = np.sqrt(1-p)
    return survival, transfer


def damp(rho,channel):
    """Apply both sites including simultaneous emissions, batch of 64x64 inputs."""
    local,transfer = channel
    if not transfer.any():
        return rho
    blocks = rho.reshape(-1,8,8,8,8)
    # Apply the two single-site channels sequentially for exact double jumps.
    for _ in range(2):
        source = blocks.diagonal(axis1=1,axis2=3)[...,2:7]
        jump = source @ transfer.T
        blocks = blocks*local[None,:,None,None,None]*local[None,None,None,:,None]
        for i,k in enumerate((0,1,7)):
            blocks[:,k,:,k,:] += jump[...,i]
        blocks = blocks.transpose(0,2,1,4,3)
    return blocks.reshape(rho.shape)


def channel(s,p,n,sample=(0.,0.,0.),collect=False,laser=None):
    """Advance 10 matrix units, including coherences. Others follow by adjoints."""
    rho = np.zeros((10,64,64),complex)
    rho[np.arange(10),CODE[I],CODE[J]] = 1
    t = wave(s,p,n)[0]
    half = decay_map(s,t[1]/2)
    whole = decay_map(s,t[1])
    path = []
    def record(k):
        pop = rho[DIAG].diagonal(axis1=1,axis2=2).real.mean(axis=0).reshape(8,8)
        local = pop.sum(axis=0)+pop.sum(axis=1)
        path.append([t[k]*1000,*local,pop[5:7,5:7].sum(),pop.sum()])
    if collect:
        record(0)
    rho = damp(rho,half)
    for k,u in enumerate(pieces(s,p,n,sample,laser=laser),1):
        # H is real symmetric. U dagger equals the elementwise conjugate of U.
        rho = (u @ rho) @ u.conj()
        if collect and k<n:
            prev = rho
            rho = damp(prev,half)
            record(k)
            rho = prev
        rho = damp(rho,half if k==n else whole)
    if collect:
        record(n)
    return rho,np.array(path)


def choi(rho):
    """Unnormalized Choi of the trace-decreasing projected code channel."""
    tensor = np.empty((4,4,4,4),complex)
    projected = rho[:,CODE[:,None],CODE]
    tensor[I,:,J,:] = projected
    tensor[J,:,I,:] = projected.conj().swapaxes(1,2)
    return tensor.reshape(16,16)


def metrics(rho,z):
    c = choi(rho)
    ideal = np.diag(target(z)).ravel()
    fidelity = (np.trace(c)+ideal.conj()@c@ideal).real/20
    pop = rho[DIAG].diagonal(axis1=1,axis2=2).real.mean(axis=0).reshape(8,8)
    return dict(fidelity=float(fidelity),leakage=float(1-np.trace(c).real/4),
                lost=float(pop[7].sum()+pop[:7,7].sum()),
                trace_error=float(np.max(abs(np.trace(rho,axis1=1,axis2=2)-(I==J)))),
                choi_min=float(np.linalg.eigvalsh(c).min()))
