"""Check de Leseleuc Fig. 6.6 scales against 70S in the same DD approximation."""
from pi70_spacing import *
def compare(n,field):
    b=pi.BasisAtom('Rb',n=(n-3,n+3),l=(0,3),mode='exact')
    a=pi.SystemAtom(b).set_magnetic_field([0,0,field],unit='gauss')
    a.set_diamagnetism_enabled(True).diagonalize()
    k=pi.KetAtom('Rb',n=n,l=0,j=.5,m=.5)
    ref=2*a.get_corresponding_energy(k,'MHz')
    def matrices(sym):
        p=pi.BasisPair([a,a],m=(1,1),energy=(ref-25000,ref+25000),energy_unit='MHz',
                      parity_under_inversion='odd' if sym else None,
                      parity_under_permutation='odd' if sym else None)
        i=np.argmax(abs(p.get_amplitudes((k,k))))
        s=pi.SystemPair(p).set_interaction_order(3)
        def h(r):
            s.set_distance(float(r),angle_degree=0.,unit='micrometer')
            mat=s.get_hamiltonian('MHz').toarray()
            mat.flat[::len(mat)+1]-=ref
            return mat
        h0=h(1.e5)
        assert np.max(abs(h0-np.diag(h0.diagonal())))<1.e-5
        return h0,(h(5.)-h0)*125,i
    h0,c,i=matrices(True)
    un,d,j=matrices(False)
    defect=un.diagonal()
    allowed=(abs(d[j])>.1)&(abs(defect)>1)
    single=np.abs(d[j,allowed])
    gaps=defect[allowed]
    c6=-np.sum(single**2/gaps)
    channels=sorted(zip(gaps,single),key=lambda p:-p[1])
    save('dipoles_%s_%s.csv'%(n,field),[dict(defect_MHz=a,C3_MHz_um3=b) for a,b in channels])
    result=[]
    for r in [2.5,2.87,3.,3.1,3.2,3.3,3.4,3.5,3.6,4.,5.,5.74,6.,7.,8.,10.]:
        e,u=eigh(h0+c/r**3)
        w=abs(u[i])**2
        l=abs(e).argmin()
        m=w.argmax()
        ratios=single/abs(gaps)/r**3
        data=dict(n=n,field_G=field,R_um=r,size=len(e),main_MHz=e[m],main_w=w[m],main_ampl=np.sqrt(w[m]),
           nearest_MHz=e[l],nearest_w=w[l],max_single_ratio=ratios.max(),Jmax_MHz=single.max()/r**3,
           mixing_estimate=np.sum(ratios**2),C6_MHz_um6=c6,pert_shift_MHz=c6/r**6,
           B_eff_MHz=np.sum(w/e**2)**(-.5))
        result.append(data)
        if r in (2.5,3.,3.5,5.,5.74):
            print(n,field,r,*[round(float(data[q]),6) for q in ['main_MHz','main_w','main_ampl','max_single_ratio','mixing_estimate','C6_MHz_um6','pert_shift_MHz']],flush=True)
    return result
if __name__=='__main__':
    save('thesis.csv',compare(60,0.)+compare(70,0.)+compare(70,B))
