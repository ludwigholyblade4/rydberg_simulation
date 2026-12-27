"""Exact DD pencil at fixed B and angle. Locate finite-R zeroes via shift-invert."""
from pi70_window import *
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse.linalg import eigs,LinearOperator

def find(tag):
    s=Static(tag)
    r0={'DD_n5l5':3.2,'DD_n5l6':3.4,'DD_n5l7':3.55}[tag]
    bare=s.coeff[0].reshape(s.n,s.n)
    diag=bare.diagonal()
    assert np.max(abs(bare-np.diag(diag)))<1e-5
    # H(r0) x = (1-(r/r0)^3) H_inf x for a null vector of H(r).
    lu=lu_factor(s.ham(r0),check_finite=False,overwrite_a=True)
    op=LinearOperator((s.n,s.n),matvec=lambda v:lu_solve(lu,diag*v,check_finite=False),dtype=float)
    e,u=eigs(op,k=38,which='LM',v0=s.v,tol=1.e-11)
    roots=[]
    for j in range(len(e)):
        if abs(e[j].imag)>1.e-7:continue
        r=r0*np.cbrt(1-1/e[j].real)
        if not 2.9<=r<=4.2:continue
        x=np.real(u[:,j])
        x/=np.linalg.norm(x)
        residual=np.linalg.norm(s.ham(r)@x)
        assert residual<1.e-4
        w=x[s.i]**2
        slope=3/r*(x@(diag*x))
        roots.append(dict(model=tag,R_um=r,weight=w,Omega_sym_MHz=F*np.sqrt(2*w),slope_MHz_per_um=slope,
                    halfwidth_nm=1000*F*np.sqrt(2*w)/abs(slope),residual_MHz=residual))
    roots.sort(key=lambda q:q['R_um'])
    save(tag+'_roots.csv',roots)
    print(tag,len(roots),'outer',roots[-1],flush=True)
    # DD is affine in 1/R^3, so the endpoint checks suffice.
    if tag=='DD_n5l7':
        proof=certify(s,3.5,4.2,10*F+.01,1)
        save(tag+'_proof.csv',proof)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(find,['DD_n5l5','DD_n5l6','DD_n5l7']))
