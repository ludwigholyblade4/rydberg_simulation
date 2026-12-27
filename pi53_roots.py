"""Find static molecular crossings via shift-inverted matrix polynomials.
R=rc*(1+x). Eigenvalues of the companion operator are 1/x.
"""
from pi53 import *
from scipy.linalg import lu_factor,lu_solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs,LinearOperator
from math import comb as binom

class Potential:
    def __init__(self,tag):
        self.tag=tag
        self.opt=MODELS[tag]
        self.order=self.opt[-1]
        self.powers=np.r_[0,3:self.order+1]
        self.direct,self.i,self.ref,*_=build(*self.opt,n=53)
        nodes=np.linspace(1.35,3.4,len(self.powers))
        mat=np.stack([self.direct(r) for r in nodes])
        self.n=mat.shape[1]
        coeff=np.linalg.solve(np.stack([self.row(r) for r in nodes]),mat.reshape(len(nodes),-1))
        del mat
        self.coeff=[]
        for block in coeff:
            block[abs(block)<1.e-12]=0.
            self.coeff.append(csr_matrix(block.reshape(self.n,self.n)))
        self.err=np.max(abs(self.direct(2.0)-self.ham(2.).toarray()))
        assert self.err<1.e-5
        print(tag,self.n,'reconstruction MHz',self.err,flush=True)
    def row(self,r):
        return (2./r)**self.powers
    def ham(self,r):
        return sum(a*b for a,b in zip(self.coeff,self.row(r)))
    def shift(self,rc,k=40):
        n,p=self.n,self.order
        mats=[a*b for a,b in zip(self.coeff,self.row(rc))]
        lu=lu_factor(sum(mats).toarray(order='F'),check_finite=False,overwrite_a=True)
        # Multiply polynomial by (1+x)^p. C_j=sum_h a_h binom(p-h,j).
        def op(vector):
            v=vector.reshape(p,n)
            out=np.zeros(n)
            for h,mat in zip(self.powers,mats):
                if p==h:continue
                out+=mat@sum(binom(p-h,j)*v[j-1] for j in range(1,p-h+1))
            return np.r_[-lu_solve(lu,out,check_finite=False),vector[:-n]]
        arr=LinearOperator((p*n,p*n),matvec=op,dtype=float)
        evals,vec=eigs(arr,k=k,which='LM',tol=2.e-11,maxiter=1600,
                        v0=np.random.default_rng(53).normal(size=n*p))
        span=rc/np.min(np.abs(evals))
        hits=[]
        for j,lam in enumerate(evals):
            if abs(lam.imag)>1.e-7 or abs(lam.real)<1.e-9:continue
            r=rc*(1+1/lam.real)
            if r<1.32 or r>3.55:continue
            v=vec[:n,j].real
            v=v/np.linalg.norm(v)
            av=[a@v for a in self.coeff]
            residual=np.linalg.norm(sum(y*b for y,b in zip(av,self.row(r))))
            assert residual<1e-4,(r,residual)
            w=v[self.i]**2
            slope=sum(-h/r*b*(v@y) for y,b,h in zip(av,self.row(r),self.powers))
            g=F*np.sqrt(2*w)
            hits.append(dict(model=self.tag,R_um=r,weight=w,Omega_sym_MHz=g,pi_time_us=.5/g if g else np.inf,
                       slope_MHz_per_um=slope,halfwidth_nm=1.e3*g/abs(slope),residual_MHz=residual))
        return span,hits

def search(tag):
    t=perf_counter()
    s=Potential(tag)
    roots=[]
    scans=[]
    def scan(r,k):
        span,hits=s.shift(r,k)
        for q in hits:
            if not any(abs(rec['R_um']-q['R_um'])<1.e-8 for rec in roots):roots.append(q)
        scans.append(dict(model=tag,R0_um=r,k=k,span_um=span,n_found=len(hits),reconstruction_MHz=s.err))
        print(tag,'shift',round(r,4),round(span,4),len(hits),'total',len(roots),flush=True)
        return span
    for r in [2.,2.5,3.,1.65,1.44,3.35]:
        scan(r,38)
    for it in range(20):
        grid=np.linspace(1.33,3.54,2211)
        coverage=np.max([q['span_um']*.85-abs(grid-q['R0_um']) for q in scans],axis=0)
        if np.min(coverage)>0:break
        scan(float(grid[coverage.argmin()]),56)
    assert min(coverage)>0
    roots.sort(key=lambda q:q['R_um'])
    if roots:save(OUT/(tag+'_roots.csv'),roots)
    save(OUT/(tag+'_shifts.csv'),scans)
    print(tag,'sec',round(perf_counter()-t,1),'strongest',[(round(float(r['R_um']),6),round(float(r['Omega_sym_MHz']),5))
        for r in sorted(roots,key=lambda q:-q['weight'])[:9]],flush=True)
    print(tag,'above1.8',[(round(float(r['R_um']),6),round(float(r['Omega_sym_MHz']),6))
        for r in sorted(roots,key=lambda q:-q['weight']) if r['R_um']>1.8][:6],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or ['Q25','D25','Q60s','Q6']:search(tag)
