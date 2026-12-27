"""Reduced, coherent sensitivity to pair-state mixing at fixed distances.
No dissipation or spectator channels here. Do not add to the main error budget.
"""
import os
if __name__=='__main__':os.environ['CZ108_LEVEL']='70'
from cz108 import *
from arc import PairStateInteractions,Rubidium87

def star(freq,amp,name,n):
    # Implicit midpoint (Cayley) with Schur complement of the pair spectrum.
    # Basis |11>, (|1r>+|r1>)/sqrt(2), |pair_i>. Single-atom basis |1>,|r>.
    edge,p,z=params(name)
    t,_,env,chirp=wave(setting(edge),p,n)
    tau=t[1]*np.pi
    p0=np.ones(len(freq),complex)
    w=np.zeros_like(p0)
    e=np.zeros_like(freq,complex)
    a,b=1.+0j,0j
    for rabi,d in zip(env*setting(edge).f,chirp):
        q=1+1j*tau*d
        h=tau*rabi/2
        g=h*np.sqrt(2.)
        s=(b-1j*h*a)/(q+h*h)
        a,b=a-2j*h*s,2*s-b
        inv=1/(1+1j*tau*(freq+2*d))
        u=inv*amp
        center=(w-1j*g*(p0+np.sum(u*e,axis=1)))/(q+g*g*(1+np.sum(u*amp,axis=1)))
        p0-=2j*g*center
        w=2*center-w
        e=2*inv*(e-1j*g*amp*center[:,None])-e
    assert np.max(np.abs(abs(p0)**2+abs(w)**2+np.sum(abs(e)**2,axis=1)-1))<1.e-9
    return a,p0

def compare(freq,amp,name,n,rs):
    a,p=star(freq,amp,name,n)
    _,p0=star((C/rs**6)[:,None],np.ones((len(rs),1)),name,n)
    z=np.angle(a)+.5*np.angle(-p0[rs==2.5][0]/(a*a))
    def cost(u):
        return 1.e6*(1-(1+2*abs(a)**2+abs(u)**2+abs(1+2*a*np.exp(-1j*z)-u*np.exp(-2j*z))**2)/20)
    return cost(p),cost(p0)

def check(angle,dn,el,window):
    sys=PairStateInteractions(Rubidium87(),70,0,.5,70,0,.5,.5,.5,interactionsUpTo=1)
    sys.defineBasis(np.deg2rad(angle),0.,dn,el,window*1e9,Bz=.00108)
    i=sys.originalPairStateIndex
    h=sys.matDiagonal.toarray()
    vd=sys.matR[0].toarray()*1e18
    rs=np.array([2.25,2.3,2.4,2.5,2.55,2.6,2.7,2.8,2.9,3.,3.2,3.4])
    if len(h)>2000:rs=np.array([2.45,2.5,2.55])
    energies=[]
    overlaps=[]
    for r in rs:
        v,e=np.linalg.eigh(h+vd/r**3)
        energies.append((v-h[i,i])*1e3)
        overlaps.append(np.abs(e[i]))
        del e
    freq=np.stack(energies)
    amp=np.stack(overlaps)
    if len(h)>2000:
        np.savez_compressed(OUT/'check_perpendicular.npz',um=rs,freq_MHz=freq,amp=amp)
    rows=[]
    for name in ['original','edge60']:
        q,s=compare(freq,amp,name,640,rs)
        q2,s2=compare(freq,amp,name,1280,rs)
        for j,r in enumerate(rs):
            rows.append(dict(name=name,angle_deg=angle,delta_n=dn,lmax=el,window_GHz=window,
                        um=r,pair_ppm=q2[j],scalar_ppm=s2[j],delta_ppm=q2[j]-s2[j],
                        convergence_ppm=(q2[j]-s2[j])-(q[j]-s[j])))
    return rows
if __name__=='__main__':
    assert LEVEL==70
    cases=[(0,2,2,15),(0,3,3,25),(90,2,2,15),(90,3,3,25)]
    # ARC's angular cache uses one SQLite table. Construct bases sequentially.
    out=[r for args in cases for r in check(*args)]
    save(OUT/'pair_drive.csv',out)
    for r in out:
        if r['um']==2.5:print(r)
