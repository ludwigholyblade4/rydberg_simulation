"""CZ error estimates. All internal errors are probabilities, not percentages."""
from itertools import product
import numpy as np
from gate import TAU, evolve, diagnostics

# Evered et al., Extended Data Table 1. Dark choice for scattering from 1.
PAPER_PERCENT = {
    "coherent": None,
    "scattering_1": (0.043,0.043),
    "scattering_0": (0.019,0.019),
    "T1": (0.113,0.113),
    "T2star": (0.134,0.134),
    "position": (0.012,0.012),
    "neighbor": (0.060,0.150),
    "cross": None,
}
EXPERIMENT_PERCENT = {20: (99.54,0.02), 60: (99.48,0.02)}


def isometry(run):
    """Map the computational inputs into (0,1,r) x (0,1,r) at each time."""
    t,_,a,b,ab = run
    w = np.zeros((len(t),9,4), complex)
    w[:,0,0] = 1
    w[:,[1,2],1] = b
    w[:,[3,6],2] = a
    w[:,[4,5,7,8],3] = ab
    return w


def jump_cost(w, bra, branches, lifetime, t):
    """Integrated first-order Lindblad infidelity in the ideal interaction frame.

    bra[t] acts on site A. Site B gives the same Haar mean by exchange symmetry.
    Missing branch weight goes into states orthogonal to the gate space.
    """
    # After contracting the emitting site, indices are time, spectator, input.
    states = w.reshape(len(t),3,3,4)
    emitted = np.einsum("ti,tijk->tjk",bra,states)
    event = (abs(emitted)**2).sum(axis=(1,2))/4
    cost = event.copy()
    for dest,weight in enumerate(branches):
        j = states[:,dest].conj().swapaxes(1,2) @ emitted
        cost -= weight*((abs(j)**2).sum(axis=(1,2))+abs(j.trace(axis1=1,axis2=2))**2)/20
    return tuple(float(2*np.trapezoid(x,t)/lifetime) for x in (cost,event))


def dissipative(run,s):
    t,u = run[:2]
    w = isometry(run)
    blue = s["blue_MHz"]*np.gradient(u,t)/(TAU*s["rabi_MHz"])
    ir = s["ir_MHz"]
    delta = s["intermediate_red_MHz"]
    zero = np.zeros(len(t))
    one = np.ones(len(t))
    def e(bra):
        return jump_cost(w,bra,(.1354,.2504),s["tau_e_us"],t)
    # Negative one-photon detuning, with |r> rephased to make H_1r positive.
    active = np.column_stack((zero,blue,-ir*one))/(2*delta)
    spectator = np.column_stack((blue,zero,zero))/(2*(delta+s["hyperfine_MHz"]))
    decay = np.column_stack((zero,zero,one))
    return dict(scattering_1=e(active),scattering_0=e(spectator),
                T1=jump_cost(w,decay,(.053,.053),s["tau_r_us"],t))


def normal_rule(order):
    x,w = np.polynomial.hermite.hermgauss(order)
    return list(zip(x*np.sqrt(2), w/np.sqrt(np.pi)))


def estimate(p, v, s):
    f,n,edge = s["rabi_MHz"],s["steps"],s["edge_ns"]/1000
    base = evolve(p,f,v,n,edge=edge)
    ideal = diagnostics(base)
    losses = dissipative(base,s)
    errors = {"coherent":1-ideal["fidelity"]}
    errors.update({k:cost for k,(cost,_) in losses.items()})
    # Ramsey envelope exp[-(t/T2*)^2]. Local detunings are independent.
    sigma = np.sqrt(2)/(TAU*s["T2star_us"])
    frac = s["relative_distance_rms_um"]/s["distance_um"]
    rule = normal_rule(s["quadrature_order"])
    if min(1+frac*x for x,_ in rule)<=0:
        raise ValueError("Distance distribution reaches non-positive separation")

    def infidelity(x=0.,y=0.,z=0.,neighbor=False,phase=ideal["z_rad"]):
        run = evolve(p,f,v/(1+frac*z)**6,n,(sigma*x,sigma*y),edge,neighbor)
        return 1-diagnostics(run,phase)["fidelity"]

    errors["T2star"] = sum(a*b*infidelity(x,y) for (x,a),(y,b) in product(rule,repeat=2))-errors["coherent"]
    errors["position"] = sum(a*infidelity(z=z) for z,a in rule)-errors["coherent"]
    # Recalibrate only the deterministic single-qubit Z once with the extra state.
    adjacent = diagnostics(evolve(p,f,v,n,edge=edge,neighbor=True))
    errors["neighbor"] = 1-adjacent["fidelity"]-errors["coherent"]
    joint = 0.
    for i,(x,a) in enumerate(rule):
        for j,(y,b) in enumerate(rule[:i+1]):
            for z,c in rule:
                joint += (1 if i==j else 2)*a*b*c*infidelity(x,y,z,True,adjacent["z_rad"])
    errors["cross"] = joint-sum(errors[k] for k in ("coherent","position","T2star","neighbor"))
    return errors,dict(base=ideal,with_neighbor=adjacent,detuning_rms_MHz=sigma,
                       joint_coherent_noise=joint,event_counts={k:b for k,(_,b) in losses.items()},
                       estimated_fidelity=1-sum(errors.values()))
