"""Interval checks for a static pair spectrum. All energies in MHz.
Use Bernstein matrices and the min-max principle to exclude a continuous gap.
"""
from pi70_spacing import *
from math import comb
from scipy.linalg.lapack import dsytrf

def bernstein(powers,lo,hi):
    # x=D/R=x0*(1-t)+x1*t. Degree-elevate x**k to degree n.
    x0,x1=D/hi,D/lo
    n=int(max(powers))
    return np.array([[sum(comb(k,j)*comb(n-k,i-j)*x0**(k-j)*x1**j
                           for j in range(max(0,i-n+k),min(i,k)+1))/comb(n,i)
                      for k in powers] for i in range(n+1)])

def interval(s,lo,hi,margin):
    # A fixed negative and a fixed positive subspace at the same anchor.
    # The off-block elements cannot place any eigenvalue inside the gap
    # when both diagonal restrictions are definite with this margin.
    mid=2/(1/lo+1/hi)
    e,u=eigh(s.ham(mid),overwrite_a=True,check_finite=False)
    if min(abs(e))<margin:return False
    basis=bernstein(s.powers,lo,hi)
    for sign in [-1,1]:
        v=u[:,e*sign>0]
        projected=np.array([(sign*(v.T@(a.reshape(s.n,s.n)@v))).ravel() for a in s.coeff])
        size=v.shape[1]
        for row in basis:
            b=(row@projected).reshape(size,size)
            b.flat[::size+1]-=margin
            try:cholesky(b,lower=True,check_finite=False,overwrite_a=True)
            except LinAlgError:return False
    return True

def certify(s,lo,hi,margin,subdivisions=3):
    done=interval(s,lo,hi,margin)
    print(s.tag,'gap',lo,hi,margin,done,flush=True)
    if not done and subdivisions:
        mid=(lo+hi)/2
        return certify(s,lo,mid,margin,subdivisions-1)+certify(s,mid,hi,margin,subdivisions-1)
    return [dict(model=s.tag,size=s.n,R_lo_um=lo,R_hi_um=hi,gap_MHz=margin,
                 gap_over_F=margin/F,certified=done,reconstruction_MHz=s.err)]

def inertia(h):
    l,p,info=dsytrf(np.asfortranarray(h),lower=1,overwrite_a=1)
    if info:raise ArithmeticError(info)
    d=l.diagonal()
    pairs=np.where(p<0)[0]
    j=pairs[::2]
    assert (j+1==pairs[1::2]).all()
    det=d[j]*d[j+1]-l[j+1,j]**2
    return int((d[p>0]<0).sum()+np.sum(np.where(det<0,1,2*(d[j]<0))))

def root(s,low,high):
    def func(r):
        e,_,_,_=s.near(r)
        return e
    r=brentq(func,low,high,xtol=1.e-10)
    e,w,*_=s.near(r)
    assert abs(e)<1.e-4
    slope=(func(r+1.e-5)-func(r-1.e-5))/2.e-5
    line=dict(model=s.tag,R_um=r,weight=w,detuning_MHz=e,Omega_sym_MHz=F*np.sqrt(2*w),
              slope_MHz_per_um=slope,halfwidth_nm=1000*F*np.sqrt(2*w)/abs(slope))
    print('root',line,flush=True)
    return line

def job(tag):
    s=Static(tag)
    short=tag in ['QQ_n4l4','DD','QQ_n4l4_30','QQ_n4l5']
    lo=2.62 if short else 2.94
    proof=certify(s,lo,4.2,10*F+.01)
    save(tag+'_proof.csv',proof)
    if short:
        if tag in ['QQ_n4l4','DD']:
            brackets=[(2.535,2.55)] if tag=='QQ_n4l4' else [(2.505,2.52)]
            save(tag+'_roots.csv',[root(s,*p) for p in brackets])
        return
    # Scan from larger to smaller R. Count crossings even when the nearest
    # level switches identities. Resolve the last crossing separately.
    grid=[]
    roots=[]
    for nm in range(2940,2789,-2):
        r=nm*.001
        val=inertia(s.ham(r))
        if grid and val!=grid[-1]['inertia']:
            print(tag,r,val,grid[-1]['inertia'],flush=True)
            if len(roots)<1:
                roots.append(root(s,r,grid[-1]['R_um']))
                save(tag+'_roots.csv',roots)
        grid.append(dict(model=tag,R_um=r,inertia=val))
    save(tag+'_inertia.csv',grid)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(job,sys.argv[1:] or ['QQ_n5l4','QQ_n4l4','DD','QQ_n5l4_30']))
