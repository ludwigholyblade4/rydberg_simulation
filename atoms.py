"""Rb-87 fine structure, ARC, and asymptotic Rb pair shifts, PairInteraction 2.7."""
from scipy.constants import c


def spectrum(n, separation):
    import arc
    import pairinteraction as pi
    rb = arc.Rubidium87()
    g,e,r = (5,0,.5), (6,1,1.5), (n,0,.5)
    rows = []
    for label,start,end,m1,m2,q in (
        ("5S1/2 -> 6P3/2",g,e,0.5,1.5,1),
        (f"6P3/2 -> {n}S1/2",e,r,1.5,0.5,-1),
        (f"{n}S1/2 -> {n}P1/2",r,(n,1,.5),.5,.5,0),
        (f"{n}S1/2 -> {n}P3/2",r,(n,1,1.5),.5,1.5,1)):
        hz = rb.getTransitionFrequency(*start,*end)
        dipole = rb.getDipoleMatrixElement(*start,m1,*end,m2,q)
        rows.append(dict(path=label,freq_GHz=hz/1e9,vacuum_nm=c/abs(hz)*1e9,
                         mj_from=m1,mj_to=m2,q=q,dipole_ea0=dipole))
    ket = pi.KetAtom("Rb",n=n,l=0,j=.5,m=.5)
    vdw = pi.C6(ket,ket)
    vdw.set_angle(0,unit="degree")
    c6 = vdw.get(unit="planck_constant * MHz * micrometer^6")
    info = dict(n=n,arc=arc.__version__,pairinteraction=pi.__version__,
                two_photon_THz=rb.getTransitionFrequency(*g,*r)/1e12,
                tau_0K_us=1e6*rb.getStateLifetime(*r),
                tau_300K_us=1e6*rb.getStateLifetime(*r,temperature=300,includeLevelsUpTo=n+40),
                C6_over_h_MHz_um6=c6, distance_um=separation, V_over_h_MHz=-c6/separation**6)
    return rows,info
