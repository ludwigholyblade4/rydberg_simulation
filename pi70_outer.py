"""Find representative crossings around 3 um, refine in the full M=1 basis."""
from pi70_window import *
from scipy.linalg import solve
def projected(s,r0):
    e,u=eigh(s.ham(r0),overwrite_a=True,check_finite=False)
    index=np.where(abs(e)<500)[0]
    v=u[:,index]
    c=np.stack([v.T@(a.reshape(s.n,s.n)@v) for a in s.coeff])
    return lambda r:np.einsum('i,ijk->jk',s.row(r),c),v

def refine(s,h,v,r):
    y,t=eigh(h(r))
    x=v@t[:,abs(y).argmin()]
    for step in range(12):
        a=s.ham(r)
        x=solve(a,x,assume_a='sym',check_finite=False)
        x=x/np.linalg.norm(x)
        u=a@x
        energy=x@u
        slope=x@(((-s.powers/r*s.row(r))@s.coeff).reshape(s.n,s.n)@x)
        if abs(energy)<2.e-6 and np.linalg.norm(u)<1.e-4:break
        r-=energy/slope
    if np.linalg.norm(u)>1.e-4:return None
    w=x[s.i]**2
    return dict(model=s.tag,R_um=r,weight=w,detuning_MHz=energy,Omega_sym_MHz=F*np.sqrt(2*w),
              slope_MHz_per_um=slope,halfwidth_nm=1000*F*np.sqrt(2*w)/abs(slope),residual_MHz=np.linalg.norm(u))

def run():
    s=Static('QQ_n5l5')
    h,v=projected(s,3.06)
    guesses=[]
    prev=None
    for r in np.arange(2970,3211)*.001:
        e=eigh(h(r),eigvals_only=True)
        if prev is not None:
            for j in np.where(prev*e<=0)[0]:
                guess=brentq(lambda z:eigh(h(z),eigvals_only=True)[j],r-.001,r)
                val,st=eigh(h(guess))
                guesses.append((guess,float(abs(v[s.i]@st[:,j])**2)))
        prev=e
    print('projected candidates only',guesses,flush=True)
    seeds=[max(guesses),min(guesses,key=lambda x:abs(x[0]-3)),max(guesses,key=lambda x:x[1])]
    results=[]
    for r,w in dict.fromkeys(seeds):
        q=refine(s,h,v,r)
        print(q,flush=True)
        if q:
            results.append(q)
            save(s.tag+'_roots.csv',results)
    cert=certify(s,3.2,4.2,10*F+.01,2)
    save(s.tag+'_proof.csv',cert)
    for r in [3.,3.1,3.2,3.3,3.4]:
        q,w,_,e=s.near(r)
        print('check',r,q,w,e,flush=True)
    if results:
        r=max(x['R_um'] for x in results)
        m=s.direct(r)
        e,v=eigsh(m,k=4,sigma=1.e-5,v0=s.v)
        j=abs(e).argmin()
        print('Direct',r,e[j],v[s.i,j]**2,flush=True)
        assert abs(e[j])<1.e-4
        save('direct_root.csv',[dict(model=s.tag,R_um=r,detuning_MHz=e[j],weight=v[s.i,j]**2)])
if __name__=='__main__':run()
