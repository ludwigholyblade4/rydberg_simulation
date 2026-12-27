"""Integrate a sampled dissipative channel over the midpoint separation distribution."""
from cz108 import *
from scipy.special import i0e,roots_legendre
from scipy.integrate import simpson
from thermal_25 import escape

NAMES=['original','edge60']
SWAP=[KEY.index(k[::-1]) if k in LABELS else KEY.index(k) for k in KEY]

def symmetrical(v):
    return .5*(v+v[...,SWAP])

def curve(name,mode):
    x=read(OUT/(name+'_'+mode+'.csv'))
    return CubicSpline([float(r['r_um']) for r in x],symmetrical(
          np.array([[float(r[k]) for k in KEY] for r in x])))

def time(name):
    edge,p,_=params(name)
    return wave(setting(edge),p,N)[0][-1]

@lru_cache(None)
def distribution(name,axial=True):
    # Relative x,y have equal variance. Their radius is Rician. Integrate over z.
    t=time(name)*.5
    sr,_,sz=np.sqrt(2*(W[:3]**2+t*t*W[3:]**2))
    r=np.linspace(1.5,6.5,10001)
    def pdf(r,u):
        return r/sr**2*np.exp(-.5*((u-D)/sr)**2)*i0e(u*D/sr**2)
    if axial:
        x,w=roots_legendre(180)
        z=r[:,None]*(.5+.5*x)
        a=np.sqrt(r[:,None]**2-z*z)
        f=(pdf(r[:,None],a)*np.exp(-.5*(z/sz)**2))@w*r/(np.sqrt(2*np.pi)*sz)
    else:
        f=pdf(r,r)
    assert abs(simpson(f,x=r)-1)<2e-6
    return r,f

def integrate(name,fn,axial=True):
    r,g=distribution(name,axial)
    return simpson(g[:,None]*fn(r),x=r,axis=0)

def lost(name):
    a=[]
    for i in range(8):
        g=normals(17,682251+i)
        a += [escape(W,u,time(name),10) for u in (g[:6],g[6:])]
    return 1-(1-np.mean(a))**2

def samples():
    if LEVEL==70:
        return np.unique(np.r_[radii()[::3],D,6.5])
    return radii()[np.r_[0:23:3,23:39:2,39:96:2,96:125:4,125:130:2]]

def worker_d(job):
    name,r=job
    a=SD/np.sqrt(2)
    vs=[solve(name,r,delta=(a*(i+1),a*(i-1))) for i in [-1,1]]
    return dict(name=name,r_um=r,mode='doppler',**packed(symmetrical(np.mean(vs,axis=0))))

def doppler():
    with ProcessPoolExecutor(8) as pool:
        for name in NAMES:
            rows=list(pool.map(worker_d,[(name,r) for r in samples()]))
            save(OUT/(name+'_doppler.csv'),rows)

def d_increment(name):
    x=samples()
    return integrate(name,CubicSpline(x,curve(name,'doppler')(x)-curve(name,'quiet')(x)))

def reduced(job):
    # For the additional envelope comparisons, take IR+Doppler quadrature at R=D.
    name,r=job
    return worker((name,r,'quiet'))

def alternative():
    names=['initial20','original20','original80','edge80']
    with ProcessPoolExecutor(8) as pool:
        for name in names:
            rows=list(pool.map(reduced,[(name,r) for r in radii()]))
            save(OUT/(name+'_quiet.csv'),rows)
        save(OUT/'alternatives_noise.csv',list(pool.map(worker,[(k,D,'total') for k in names])))

def preview():
    for name in NAMES:
        r,g=distribution(name)
        print(name,'<R>',simpson(r*g,x=r),'P>=3',simpson(g[r>=3],x=r[r>=3]))
        for mode in ['quiet','total']:
            if not (OUT/(name+'_'+mode+'.csv')).exists():continue
            fn=curve(name,mode)
            v=integrate(name,fn)
            print(mode,'D',fn(D)[0], 'xy',integrate(name,fn,False)[0], 'full',v[0],
                  'loss',v[1]+v[2],'LG',v[3],'Pauli',v[4:].sum(), 'F',packed(v)['F_pct'])

if __name__=='__main__':
    if 'doppler' in sys.argv: doppler()
    if 'alternatives' in sys.argv: alternative()
    preview()
