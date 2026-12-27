"""Fit one common Z per atom and a 60 ns cosine pulse over the 10 uK separation distribution."""
from cz53_22 import (OUT,D,c,np,asdict,setup,control,scan,noise,design,distribution,
                      ProcessPoolExecutor,json)
from cz53_22_results import report
from scipy.special import roots_legendre
from scipy.optimize import minimize,minimize_scalar
from tune8 import pulse
import shutil

DEST=OUT/'thermal'
TAGS=('original_thermal','edge60_thermal')

def nodes(factor=1):
    # Resolve both the central distribution and the distant resonance separately.
    bounds=[1.1,1.85,2.68,2.93,3.4,4.1,6.5]
    x,w=[],[]
    for a,b,n in zip(bounds,bounds[1:],[5,11,5,20,5,4]):
        u,v=roots_legendre(n*factor)
        x.extend((a+b)/2+(b-a)*u/2)
        w.extend((b-a)*v/2)
    return np.array(x),np.array(w)

def block(task):
    distance,edge,p,n=task
    return c.columns(setup(edge,distance),p,n)[[0,1,7,8]]

def evaluate(pool,edge,p,n,ref_T,factor=1):
    x,w=nodes(factor)
    r,_,pdf=distribution(D,ref_T)
    weights=w*np.interp(x,r,pdf)
    if abs(weights.sum()-1)>2.e-5: raise ValueError(weights.sum())
    weights/=weights.sum()
    sub=np.array(list(pool.map(block,[(d,edge,p,n) for d in x])))
    diag=sub.diagonal(axis1=1,axis2=2)
    gram=diag.T@(weights[:,None]*diag.conj())
    trace=weights@(abs(sub)**2).sum((1,2))
    def objective(z):
        vec=c.target(z)
        return 1.-(trace+(vec.conj()@gram@vec).real)/20
    aa,b,cc,dd=diag[np.argmin(abs(x-D))]
    center=np.angle((b+cc)/aa)+.5*np.angle(-aa*dd/(b*cc))
    result=minimize_scalar(objective,bounds=(center-.25,center+.25),method='bounded',
                           options={'xatol':1.e-10})
    assert result.success and abs(result.x-center)<.245
    return float(result.fun),float(result.x)

def fit(pool):
    records={}
    for key,name in zip(TAGS,['original','edge60_fit']):
        edge,p,_,_=control(name)
        s=setup(edge)
        ref_T=c.wave(s,p,320)[0][-1]
        if edge:
            x0=np.array([p.amplitude,p.ratio,p.cycles])
            def cost(x):
                return evaluate(pool,edge,pulse(x),176,ref_T)[0]*1e6
            # Small local search within the same time-symmetric family.
            simplex=np.vstack((x0,x0+np.diag([-.012,.012,-.0014])))
            result=minimize(cost,x0,method='Nelder-Mead',bounds=[(.61,.75),(.98,1.12),(1.19,1.25)],
                options=dict(initial_simplex=simplex,maxiter=80,xatol=2e-5,fatol=.002))
            print(result.message,result.nfev,result.x,result.fun,flush=True)
            p=pulse(result.x)
        T=c.wave(s,p,960)[0][-1]
        coarse,_=evaluate(pool,edge,p,320,T)
        fine,z=evaluate(pool,edge,p,960,T,2)
        nominal=c.columns(s,p,960)
        aa,b,cc,dd=np.diag(nominal[[0,1,7,8]])
        records[key]=dict(edge_us=edge,pulse=asdict(p),z_rad=z,z_nominal_rad=float(c.z_phase(nominal)),
                          phase_error_rad=np.angle(-aa*dd/(b*cc)),duration_ns=T*1e3,
                          coherent_avg_ppm=1.e6*fine,coherent_coarse_ppm=1.e6*coarse)
        print(key,records[key],flush=True)
    DEST.mkdir(exist_ok=True)
    (DEST/'design.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
    shutil.copyfile(OUT/'config.json',DEST/'config.json')
    design.cache_clear()

def run():
    with ProcessPoolExecutor(8) as pool:
        fit(pool)
        for name in TAGS:
            scan(pool,name)
            noise(pool,name)
    report(TAGS,DEST)

if __name__=='__main__': run()
