"""Independent finite-R checks. Truncated ARC pair matrices, not a gate Hamiltonian."""
from cz70_atom import OUT,save,json,np,Rubidium87
from arc import PairStateInteractions

def pair_check(angle,ng,lmax,energy):
    rb=Rubidium87()
    sys=PairStateInteractions(rb,70,0,.5,70,0,.5,.5,.5,interactionsUpTo=1)
    sys.defineBasis(np.deg2rad(angle),0.,ng,lmax,energy*1e9,Bz=.00108)
    index=sys.originalPairStateIndex
    print('basis',angle,ng,lmax,energy,len(sys.basisStates),sys.basisStates[index],flush=True)
    distances=[2.5] if len(sys.basisStates)>2000 else [2.3,2.5,2.8,3.,3.2,4.,7.,10.]
    h=sys.matDiagonal.toarray()
    zero=h[index,index]
    vd=sys.matR[0].toarray()*1e18
    assert np.allclose(vd,vd.T.conj())
    out=[]
    for r in distances:
        values,vectors=np.linalg.eigh(h+vd/r**3)
        freq=(values-zero)*1e3
        pr=abs(vectors[index])**2
        j=pr.argmax()
        mask=pr>1e-14
        beff=1/np.sqrt(np.sum(pr[mask]/freq[mask]**2))
        disp=1/np.sum(pr[mask]/freq[mask])
        out.append(dict(deg=angle,delta_n=ng,lmax=lmax,window_GHz=energy,
                    size=len(pr),um=r,dominant_MHz=freq[j],weight=pr[j],
                    B_rms_MHz=beff,B_disp_MHz=disp,near_10MHz=pr[np.abs(freq)<10].sum()))
    return out
if __name__=='__main__':
    rows=[]
    for args in [(0,1,1,8),(0,2,2,15),(90,1,1,8),(90,2,2,15),(0,3,3,25),(90,3,3,25)]:
        rows+=pair_check(*args)
        save(OUT/'pair_check.csv',rows)
        print(rows[-1],flush=True)
