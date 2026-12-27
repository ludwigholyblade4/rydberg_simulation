"""70S pair-state diagnostic with separation parallel to bias field."""
from cz70_atom import OUT,save,np,Rubidium87
from arc import PairStateInteractions
from scipy.linalg import eigh
from scipy.optimize import brentq
from thermal_scan import Trap, normals

def spectrum(n,l,window):
    pair=PairStateInteractions(Rubidium87(),70,0,.5,70,0,.5,.5,.5,interactionsUpTo=1)
    pair.defineBasis(0.,0.,n,l,window*1e9,Bz=.00108)
    i=pair.originalPairStateIndex
    h=pair.matDiagonal.toarray()
    h-=h[i,i]*np.eye(len(h))
    v=pair.matR[0].toarray()*1e18
    j=np.array([q[3]+q[7] for q in pair.basisStates])
    assert np.all(j==1)
    print('size',len(h), n,l,window,flush=True)
    def get(r,full=False):
        f,u=eigh(h+v/r**3,subset_by_value=None if full else (-.15,.15),driver='evr')
        return f*1000,abs(u[i])**2
    f,w=get(2.5,True)
    idx=np.argsort(abs(f))
    print('closest',[(round(float(f[b]),6),round(float(w[b]),9)) for b in idx[:10]],flush=True)
    out=[dict(n_range=n,l_max=l,window_GHz=window,n_basis=len(h),detuning_MHz=f[b],
              weight=w[b]) for b in idx]
    save(OUT/f'parallel_states_{n}_{l}_{window}.csv',out)
    np.savez_compressed(OUT/f'parallel_{n}_{l}_{window}.npz',diag=h.diagonal(),vd=v,i=i)
    return out

def thermal():
    trap=Trap()
    t=.335142863/2
    w=trap.widths(10)
    g=normals(19,70707,dim=3)
    dx,dy,dz=g*np.sqrt(2*(w[:3]**2+(t*w[3:])**2))[:,None]
    dx+=2.5
    radius=np.sqrt(dx**2+dy**2+dz**2)
    angle=np.degrees(np.arctan2(np.hypot(dy,dz),dx))
    vals=[]
    for key,arr in [('R_um',radius),('angle_deg',angle),('relative_z_um',dz)]:
        vals.append(dict(quantity=key,mean=arr.mean(),std=arr.std(),p05=np.percentile(arr,5),
                         p50=np.percentile(arr,50),p95=np.percentile(arr,95)))
    print(vals,flush=True)
    save(OUT/'parallel_motion.csv',vals)
if __name__=='__main__':
    thermal()
    for x in [(3,3,25),(2,2,15),(3,3,30),(4,3,25)]:
        spectrum(*x)
