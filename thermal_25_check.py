"""Independent numerical checks at 2.5 um, including integration of the axial tail."""
from thermal_25_gate import (DEST,NEW,direct,controls,save,read,N,ProcessPoolExecutor,P,Z)
from thermal_25 import np,parameters,D,C,K,SIG,TRAP,RS
from thermal_gate import features
from eight import wave,single,unitary,target,BLOCK
from scipy.special import roots_legendre

def test_point(point):
    r,c,d=point
    pred=features(c,d)@parameters('calibrated')[0](r)
    x=np.mean([direct(r,i*c,d,320) for i in [-1,1]])
    high=np.mean([direct(r,i*c,d,640) for i in [-1,1]])
    return dict(r_um=r,c_MHz=c,d_MHz=d,pred=pred,F320=x,F640=high,
                lookup_ppm=1e6*(pred-x),doubling_ppm=1e6*(x-high))


def exact_motion(mode,r,v):
    """Time-dependent 49 driven states. No dissipation in this midpoint test."""
    pulse,z=(P,Z) if mode=='fixed' else controls()[:2]
    t,_,env,chirp=wave(NEW,pulse,N)
    dt=t[1]
    mid=t[:-1]+dt/2-t[-1]/2
    sep=np.sqrt((r+v*mid)**2+(v*mid)**2)
    h1=single(NEW,env,chirp,.067)
    h2=single(NEW,env,chirp,-.015)
    code=[0,1,7,8]
    u=np.eye(49,dtype=complex)[:,code]
    for k in range(0,N,64):
        sl=slice(k,k+64)
        h=(np.einsum('tij,kl->tikjl',h1[sl],np.eye(7))+
           np.einsum('ij,tkl->tikjl',np.eye(7),h2[sl])).reshape(-1,49,49)
        for op in unitary(h+(C/sep[sl]**6)[:,None,None]*BLOCK,dt):
            u=op@u
    a=u[code]
    return (np.linalg.norm(a)**2+abs(target(z).conj()@np.diag(a))**2)/20


def motion(job):
    mode,r=job
    a=exact_motion(mode,r,0.)
    b=exact_motion(mode,r,.03)
    c=exact_motion(mode,r,.1)
    return dict(mode=mode,r_mid_um=r,change_at_30mm_s_ppm=(b-a)*1e6,
                change_at_100mm_s_ppm=(c-a)*1e6)


def gauss(n):
    u,w=roots_legendre(n)
    x=u*7.5
    w=w*np.exp(-x*x/2)
    return x,w/w.sum()


def integrate(mode,temp):
    """Direct Cartesian quadrature. Intended for T<=10 uK where truncation is negligible.
    Integrate over the three relative positions at mid-gate. Condition the velocity
    difference analytically on the separation along y, via joint Gaussian moments.
    """
    curve,t,laser=parameters(mode)
    w=TRAP.widths(temp)
    s2=2*(w[:3]**2+(t*.5*w[3:])**2)
    a,wa=gauss(92)
    b,wb=gauss(30)
    z,wz=gauss(300)
    x=D+np.sqrt(s2[0])*a[:,None]
    y=np.sqrt(s2[1])*b[None,:]
    # y = y2-y1, d = (f1-f2)/2, c = (f1+f2)/2
    cov=-K*t*w[4]**2/2
    q=(K**2*w[4]**2+SIG**2)/2
    var=q-cov**2/s2[1]
    mu2=(cov*y/s2[1])**2
    basis=np.stack(np.broadcast_arrays(1.,q,mu2+var,3*q*q,q*(mu2+var),
                                       mu2**2+6*var*mu2+3*var**2),axis=-1)
    total=0.
    for chunk in range(0,len(z),25):
        sl=slice(chunk,chunk+25)
        r=np.sqrt(x*x+y*y+s2[2]*z[sl,None,None]**2)
        coeff=curve(np.clip(r,*RS[[0,-1]]))
        vals=np.sum(coeff*basis,axis=-1)
        total+=wz[sl]@(vals@wb@wa)
    return (total-laser)*100


def validate():
    points=[(2.09,.03,.04),(2.383,.065,.043),(2.5,.028,.031),(2.568,.044,.063),
            (2.714,.008,.026),(2.847,.023,.07),(2.936,.063,.017),(3.123,.03,.08),
            (3.282,.077,.113),(3.69,.079,.049),(4.125,.037,.062),(4.56,.089,.094)]
    with ProcessPoolExecutor(6) as pool:
        save(DEST/'validation.csv',list(pool.map(test_point,points)))
        save(DEST/'motion.csv',list(pool.map(motion,[(s,r) for s in ['fixed','calibrated']
                        for r in [2.2,2.5,2.7,2.9,3.,3.18,3.27,3.5,4.]])))
    results=[]
    for row in read(DEST/'temperature.csv'):
        temp=float(row['radial_uK'])
        if temp in [1.,3.,5.,7.5,10.]:
            val=integrate(row['mode'],temp)
            results.append(dict(mode=row['mode'],temperature_uK=temp,gauss_pct=val,
                                sample_pct=row['CZ_pct'],difference_ppm=1e4*(val-float(row['CZ_pct']))))
    save(DEST/'quadrature.csv',results)
    print(results)

if __name__=='__main__':
    validate()
