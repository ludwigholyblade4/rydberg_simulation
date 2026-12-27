"""Supplementary design at fixed duration using the post-transfer distribution."""
from cz53_lab_results import *
from scipy.special import roots_legendre
from scipy.ndimage import gaussian_filter1d

def block(work):
    r,p,n=work
    return e.columns(setup(r),p,n)

def nodes(pdf,factor):
    # Quadrature within and around the 53S Zeeman crossings.
    points=[]
    for a,b,n in [(1,1.8,4),(1.8,2.67,10),(2.67,2.96,6),(2.96,3.42,18),
                  (3.42,4.15,7),(4.15,6.5,5)]:
        x,w=roots_legendre(n*factor)
        r=(a+b)/2+(b-a)*.5*x
        points.extend(zip(r,w*np.interp(r,GRID,pdf)*.5*(b-a)))
    r,w=np.array(points).T
    return r,w/w.sum()

def objective(pool,x,n,quadrature,output=False):
    rs,weights=quadrature
    p=make(.36,.06,x,n)
    w=np.stack(list(pool.map(block,[(r,p,n) for r in rs])))
    projected=w[:,[0,1,7,8]]
    diag=projected.diagonal(axis1=1,axis2=2)
    gram=diag.T@(weights[:,None]*diag.conj())
    def cost(z):
        vec=e.target(z)
        return -(vec.conj()@gram@vec).real
    a,b,c1,d=diag[np.argmin(abs(rs-D))]
    z0=np.angle((b+c1)/a)+.5*np.angle(-a*d/(b*c1))
    z=minimize_scalar(cost,bounds=(z0-.3,z0+.3),method='bounded',options={'xatol':1.e-10}).x
    # Exact Haar infidelity as a sum of squares, including population outside the code.
    leakage=np.delete(w,[0,1,7,8],axis=1)
    vec=e.target(z)
    residual=projected.copy()
    residual-=(diag@vec.conj()/4)[:,None,None]*np.diag(vec)
    residual=np.concatenate((leakage/2,residual/np.sqrt(5)),axis=1)*np.sqrt(weights)[:,None,None]
    if output:
        return p,z,np.linalg.norm(residual)**2*1e6
    return np.r_[residual.real.ravel(),residual.imag.ravel()]
def run():
    name='thermal60'
    with ProcessPoolExecutor(8) as pool:
        m=next(geometry('transfer',{'edge60':Response('edge60')},power=18,reps=4))[1]
        pdf=gaussian_filter1d(m[:,0],10.)
        ref=load('edge60')[0]
        x0=np.array([ref.amp,ref.ratio,ref.bias])
        coarse,fine=nodes(pdf,1),nodes(pdf,3)
        result=least_squares(lambda x:objective(pool,x,184,coarse),x0,
            bounds=([.5,.8,-1.],[.98,1.25,.8]),diff_step=1.e-4,max_nfev=10,ftol=2e-7)
        base=objective(pool,x0,568,fine,True)
        p,z,err=objective(pool,result.x,568,fine,True)
        print('baseline',base,'thermal',p,z,err,flush=True)
        row=dict(key=name,wave=asdict(p),steps=568,z_rad=z,virtual_z_rad=-z,
                 nominal_best_z=nominal(p),baseline_rephased_ppm=base[2],thermal_coherent_ppm=err)
        (OUT/'thermal_design.json').write_text(json.dumps([row],indent=2)+'\n')
        scan(pool,name)
        noise(pool,name)
if __name__=='__main__':
    run()
