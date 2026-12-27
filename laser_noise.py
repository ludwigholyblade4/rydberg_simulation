"""RIN and laser phase noise for the two-atom eight-level CZ.
PSD input columns use Hz. Hamiltonians use MHz, times use microseconds.
"""
from dataclasses import dataclass
import numpy as np
from scipy.constants import atomic_mass, Boltzmann
from eight import single, wave, TAU, BLOCK

KEYS = ("rin420","rin1013","phase420","phase1013")


@dataclass(frozen=True)
class Fields:
    blue_field: object = 1.
    ir_field: object = 1.
    blue_frequency: object = 0.
    ir_frequency: object = 0.
    extra_shift: object = 0.


def dressing(s):
    """Derivative in MHz per fractional IR power from the explicitly modeled 6P."""
    def center(r):
        h = single(s,np.zeros(1),np.zeros(1),laser=Fields(ir_field=np.sqrt(1+r)))[0]
        e,v = np.linalg.eigh(h)
        return e[np.argmax(abs(v[5]))]
    eps=1.e-4
    return (center(eps)-center(-eps))/(2*eps)


def fields(perturb,extra):
    """Rows are fractional power (blue, IR) and frequency excursions (MHz)."""
    b,r,db,dr = perturb
    if np.any(b<=-1) or np.any(r<=-1):
        raise ValueError("Negative power. Check fractional noise and units.")
    return Fields(np.sqrt(1+b),np.sqrt(1+r),db,dr,extra*r)


def doppler_kHz(temp_uK):
    """One-dimensional Maxwell velocity along two counterpropagating beams."""
    speed = np.sqrt(Boltzmann*temp_uK*1e-6/(86.90918053*atomic_mass))
    return abs(1/420e-9-1/1013e-9)*speed/1e3


def residual(cfg):
    sigma = np.hypot(doppler_kHz(cfg["temperature_uK"]),cfg["other_local_kHz"])
    return np.sqrt(2)*1000/(TAU*sigma) if sigma else np.inf


def tone(t,f_mhz,theta):
    """Unit RMS phase tone cos(2 pi f t + theta) converted to step-average MHz."""
    return np.sqrt(2)*np.diff(np.cos(TAU*f_mhz*t+theta))/(TAU*np.diff(t))


def spectrum(file):
    raw = np.genfromtxt(file,delimiter=",",names=True,encoding="utf-8-sig")
    f = np.atleast_1d(raw["Hz"])
    spectra = np.stack([raw[k] for k in KEYS])
    if (len(f)<2 or not np.isfinite(f).all() or f[0]<=0 or np.any(np.diff(f)<=0)
            or not np.isfinite(spectra).all() or np.any(spectra<0)):
        raise ValueError("PSD needs positive, increasing Hz and nonnegative finite columns")
    return f,spectra


def example():
    """Illustrative log-flat RIN and phase PSD with a broad servo peak."""
    hz = np.geomspace(1e4,3e7,501)
    bump = np.exp(-.5*(np.log(hz/4.6e6)/.32)**2)/hz
    logflat = 1/hz
    logflat /= np.trapezoid(logflat,hz)
    bump /= np.trapezoid(bump,hz)
    phase = .5*bump+.5*logflat
    return hz,np.array([.003**2*logflat,.002**2*logflat,.015**2*phase,.010**2*phase])


def weights(hz,psd):
    """Independent quadrature weights in variance units, trapezoidal integration."""
    df = np.diff(hz)
    return psd*(np.r_[df,0.]+np.r_[0.,df])/2


def gaussian_trace(t,hz,psd,seed):
    """Gaussian synthesis. Independent lasers, common time trace on both sites."""
    rng = np.random.default_rng(seed)
    scale = np.sqrt(weights(hz,psd))
    ab = rng.normal(size=(2,)+scale.shape)*scale
    args = TAU*hz[:,None]*1e-6*t[None,:]
    y = ab[0]@np.cos(args)+ab[1]@np.sin(args)
    mid = (args[:,1:]+args[:,:-1])/2
    intensity = ab[0,:2]@np.cos(mid)+ab[1,:2]@np.sin(mid)
    return np.vstack((intensity,np.diff(y[2:],axis=1)/(TAU*np.diff(t))))


def response(s,p,n,hz,extra,return_history=False):
    """Weak-noise sensitivity from the full 49-state coherent propagator.

    For each time interval form the interaction-picture generators acting on
    the four code columns. Integrate the piecewise-constant generator exactly
    in its instantaneous eigenbasis, including the fast optical phases.
    """
    t,_,env,chirp = wave(s,p,n)
    dt = t[1]
    if hz[-1]*1e-6*dt>=.5:
        raise ValueError("Increase step count for the highest PSD frequency")
    h = single(s,env,chirp)
    # Derivatives w.r.t. fractional power and frequency in MHz.
    deriv = np.zeros((n,4,7,7))
    deriv[:,0,0:2,2:5] = h[:,0:2,2:5]/2
    deriv[:,1,2:5,5:7] = h[:,2:5,5:7]/2
    deriv += deriv.swapaxes(-1,-2).copy()
    deriv[:,1,5,5] = deriv[:,1,6,6] = extra
    deriv[:,2,2:,2:] = np.eye(5)
    deriv[:,3,5:,5:] = np.eye(2)
    eye = np.eye(7)
    def pair(a):
        return (np.einsum('...ij,kl->...ikjl',a,eye)+
                np.einsum('ij,...kl->...ikjl',eye,a)).reshape(*a.shape[:-2],49,49)
    code = [0,1,7,8]
    hist = np.empty((n,4,49,4),complex)
    u = np.eye(49,dtype=complex)
    for j in range(n):
        val,v = np.linalg.eigh(pair(h[j])+s.blockade*BLOCK)
        dv = (val[:,None]-val[None,:])*dt
        # Integral of exp(i*2pi*(E_a-E_b)*time), multiplied by 2pi.
        gen = (v.T@pair(deriv[j])@v)*(TAU*dt*np.sinc(dv)*np.exp(1j*np.pi*dv))
        frame = v.T@u
        hist[j] = frame.conj().T@(gen@frame[:,code])
        u = v@(np.exp(-1j*TAU*dt*val)[:,None]*frame)
    if return_history:
        return hist
    ang = TAU*hz[:,None]*1e-6*t[None,:]
    carriers = [np.exp(1j*(ang[:,:-1]+ang[:,1:])/2),
                np.diff(np.exp(1j*ang),axis=1)/(TAU*dt)]
    result = []
    for k in range(4):
        transform = (carriers[k//2]@hist[:,k].reshape(n,-1)).reshape(len(hz),49,4)
        # Cosine/sine integrals of Hermitian generators. The trace of the
        # projected generator is real in the time domain. For the full norm
        # both sidebands are necessary because transitions have complex phases.
        minus = (carriers[k//2].conj()@hist[:,k].reshape(n,-1)).reshape(len(hz),49,4)
        def cost(x):
            j = x[:,code]
            return (np.sum(abs(x)**2,axis=(1,2))/4-
                    (np.sum(abs(j)**2,axis=(1,2))+abs(j.trace(axis1=1,axis2=2))**2)/20)
        result.append(.5*(cost(transform)+cost(minus)))
    return np.array(result)


def ramsey(times,cfg,hz,psd,tau_r):
    """Ideal Ramsey arms. 420 off, 1013 on. Uncorrelated stationary Gaussian noise."""
    times = np.asarray(times)
    w = weights(hz,psd)
    sin2 = np.sin(np.pi*times[:,None]*hz[None,:]*1e-6)**2
    shift = cfg["ir_slope_MHz"]*1e6
    variance = 4*sin2@(w[2]+w[3]+(shift/hz)**2*w[1])
    return np.exp(-(times/residual(cfg))**2-times/(2*tau_r)-variance/2)
