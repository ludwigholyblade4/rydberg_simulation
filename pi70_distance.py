"""Static distance screen, always parallel. No velocities, pulses or gate dynamics."""
from pi70_screen import *
from scipy.sparse.linalg import eigsh

def scan(tag):
    opt=options[tag]
    matrix,i,*_=build(*opt)
    powers=np.r_[0,3:opt[3]+1]
    grid=np.linspace(1.92,3.45,len(powers))
    # For a fixed orientation the PairInteraction Hamiltonian is a finite
    # polynomial in 1/R. Recombine its exact terms without recalculating multipoles.
    def row(r):return (D/r)**powers
    terms=np.stack([matrix(r) for r in grid])
    size=terms.shape[1]
    coeff=(np.linalg.inv(np.stack([row(r) for r in grid]))@terms.reshape(len(grid),-1))
    def ham(r):
        return (row(r)@coeff).reshape(size,size)
    ref=matrix(D)
    assert np.max(abs(ref-ham(D)))<1e-5
    v0=np.random.default_rng(70).normal(size=size)
    def near(r):
        h=ham(r)
        ev,q=eigsh(h,k=8,sigma=1.e-5,v0=v0,tol=1e-11)
        assert np.max(abs(h@q-q*ev))<1e-4
        return ev,abs(q[i])**2
    rows=[]
    for r in np.arange(2320,2971,2)*.001:
        e,w=near(r)
        j=abs(e).argmin()
        if abs(e).max()<10*F:raise ArithmeticError('Increase k')
        rows.append(dict(R_um=r,nearest_MHz=e[j],nearest_ratio=abs(e[j])/F,
             nearest_w=w[j],weight_1x=w[abs(e)<F].sum(),weight_5x=w[abs(e)<5*F].sum(),
             weight_10x=w[abs(e)<10*F].sum()))
    save(tag+'_distance.csv',rows)
    # Identify sign changes of the nearest level. Confirm the actual zero
    # and record the projection there. Not an exhaustive root count.
    crossings=[]
    for a,b in zip(rows,rows[1:]):
        if a['nearest_MHz']*b['nearest_MHz']>0:continue
        def func(r):
            e,w=near(r)
            return e[abs(e).argmin()]
        if max(abs(a['nearest_MHz']),abs(b['nearest_MHz']))>20:continue
        r=brentq(func,a['R_um'],b['R_um'],xtol=1.e-9)
        e,w=near(r)
        j=np.argmin(abs(e))
        if abs(e[j])<1e-4:
            crossings.append(dict(R_um=r,detuning_MHz=e[j],weight=w[j],relative_Rabi=np.sqrt(2*w[j])))
    if crossings:save(tag+'_crossings.csv',crossings)
    print(tag,[(round(x['R_um'],5),round(float(x['weight']),6)) for x in crossings],flush=True)
if __name__=='__main__':
    for tag in ['DD','QQ_n4l4']:scan(tag)
