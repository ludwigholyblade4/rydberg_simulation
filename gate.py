"""Effective global CZ. Times in us, ordinary frequencies in MHz, phases in rad."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import least_squares

TAU = 2*np.pi


@dataclass(frozen=True)
class Pulse:
    amplitude: float = TAU*0.1122
    ratio: float = 1.0431
    phi0: float = -0.7318
    linear: float = 0.0
    cycles: float = 1.215
    sign: int = 1

    def phase(self, u):
        return self.sign*(self.amplitude*np.cos(self.ratio*u-self.phi0) + self.linear*u)

    def slope(self, u):
        return self.sign*(-self.amplitude*self.ratio*np.sin(self.ratio*u-self.phi0) + self.linear)


def grid(p, f, n, edge=0.0):
    """Phase as a function of integrated Rabi angle. Optional half-Blackman edges."""
    if f <= 0 or n < 2 or edge < 0 or p.cycles/f < 0.84*edge:
        raise ValueError("Invalid frequency, resolution or ramp duration")
    t = np.linspace(0, p.cycles/f + 1.16*edge, n+1)
    mid = (t[:-1]+t[1:])/2
    if edge:
        x = np.pi*np.minimum(1, np.minimum(mid, t[-1]-mid)/edge)
        env = 0.42-0.5*np.cos(x)+0.08*np.cos(2*x)
    else:
        env = np.ones(n)
    u = np.r_[0., np.cumsum(env)*TAU*f*t[1]]
    return t, u, env


def evolve(p, f, blockade, n, offsets=(0.,0.), edge=0., neighbor=False):
    """Columns are initial |00>, |01>, |10>, |11>. Block-diagonal propagation.

    Each active site uses (1,r[,r-]). In the phase frame Hrr/h = dphi/(2pi dt).
    Stack real-symmetric matrices, then apply time-ordered midpoint exponentials.
    """
    t,u,env = grid(p, f, n, edge)
    g = f*env/2
    shift = f*env*p.slope((u[:-1]+u[1:])/2)
    m = 3 if neighbor else 2
    def one(offset):
        h = np.zeros((n,m,m))
        h[:,0,1] = h[:,1,0] = g
        h[:,1,1] = shift+offset
        if neighbor:
            h[:,0,2] = h[:,2,0] = g/3
            h[:,2,2] = shift+offset-24
        return h

    def propagate(h):
        val, vec = np.linalg.eigh(h)
        unitary = (vec*np.exp(-1j*TAU*t[1]*val)[:,None,:]) @ vec.swapaxes(1,2)
        state = np.zeros((n+1,h.shape[1]), complex)
        state[0,0] = 1
        for j,step in enumerate(unitary):
            state[j+1] = step @ state[j]
        return state

    a,b = map(one, offsets)
    eye = np.eye(m)
    ab = (np.einsum('tij,kl->tikjl', a, eye)+np.einsum('ij,tkl->tikjl', eye,b))
    for i in range(1,m):
        for j in range(1,m):
            ab[:,i,j,i,j] += blockade
    sa = propagate(a)
    sb = sa if offsets[0] == offsets[1] else propagate(b)
    pair = propagate(ab.reshape(n,m*m,m*m))
    return t,u,sa,sb,pair


def diagnostics(run, z=None):
    _,_,a,b,ab = run
    v = np.array([1, b[-1,0], a[-1,0], ab[-1,0]])
    if z is None:
        z = np.angle(v[1])
    w = v*np.array([1,np.exp(-1j*z),np.exp(-1j*z),-np.exp(-2j*z)])
    fidelity = ((abs(w)**2).sum()+abs(w.sum())**2)/20
    return dict(fidelity=float(fidelity), z_rad=float(z),
                phase_error_rad=float(np.angle(-v[3]/(v[1]*v[2]))),
                leakage=float(1-np.mean(abs(v)**2)))


def calibrate(p, f, blockade, n=640):
    """Solve for a symmetric cosine profile near the published pulse at finite V."""
    def unpack(x):
        amp,ratio,cycles = x
        return replace(p, amplitude=amp, ratio=ratio, cycles=cycles,
                       phi0=np.pi*cycles*ratio-1.5*np.pi)
    def residual(x):
        q = unpack(x)
        run = evolve(q, f, blockade, n)
        a,b = run[2],run[4]
        return [a[-1,1].real, a[-1,1].imag, b[-1,1].real, b[-1,1].imag,
                diagnostics(run)['phase_error_rad']]
    result = least_squares(residual,[p.amplitude,p.ratio,p.cycles],
                           bounds=([0.5,0.9,1.15],[0.9,1.2,1.32]),gtol=1e-11)
    if not result.success:
        raise RuntimeError(result.message)
    return unpack(result.x)
