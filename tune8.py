"""Control search on the uneliminated Hamiltonian, verified by run8.py."""
from dataclasses import replace
import numpy as np
from eight import Pulse, Setup, columns, z_phase, target, wave


def pulse(x):
    amp,ratio,cycles = x
    return Pulse(amp,ratio,np.pi*cycles*ratio-1.5*np.pi,0.,cycles)


def residual(s,p,n):
    w = columns(s,p,n)
    a,b,c,d = np.diag(w[[0,1,7,8]])
    # Symmetric H(t) about the pulse centre: use real and imaginary parts.
    # Include return loss to the unwanted Zeeman state with its full weight.
    leak = np.array([w[5,1]/b,w[12,3]/d,w[6,1]/b,w[13,3]/d])/np.sqrt(2)
    return np.r_[leak.real,leak.imag,np.angle(-a*d/(b*c))/np.sqrt(20)]


def tune(s,n=256,iterations=4):
    """Damped Gauss-Newton on the three cosine parameters, no noise fitted."""
    x = np.array([.697012,1.049605,1.215535])
    h = .00025
    r = residual(s,pulse(x),n)
    for _ in range(iterations):
        jac = np.column_stack([(residual(s,pulse(x+step),n)-r)/h for step in h*np.eye(3)])
        dx = np.linalg.lstsq(jac,-r,rcond=None)[0]
        dx = np.clip(dx,-.025,.025)
        if np.linalg.norm(dx)<2e-6:
            break
        for frac in (1,.4,.15):
            trial = x+frac*dx
            rr = residual(s,pulse(trial),n)
            if rr@rr < r@r:
                r,x = rr,trial
                break
        else:
            break
    return pulse(x)


def coherent(s,p,n):
    w = columns(s,p,n)
    sub = w[[0,1,7,8]]
    z = z_phase(w)
    f = (np.linalg.norm(sub)**2+abs(target(z).conj()@np.diag(sub))**2)/20
    return dict(z_rad=float(z),fidelity=float(f),duration_ns=wave(s,p,n)[0][-1]*1000)
