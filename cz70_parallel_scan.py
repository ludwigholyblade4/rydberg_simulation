"""Solve for exact resonant distances in each truncated dipole basis, at theta=0."""
from cz70_atom import OUT,np,save
from scipy.linalg import eigh,eigvals

def scan(file):
    data=np.load(file)
    i=int(data['i'])
    d=data['diag']
    v=data['vd']
    h=np.diag(d)
    # det(h*R^3+v)=0. Remove the infinite/complex generalized eigenvalues.
    lam=eigvals(-v,h)
    rs=sorted(x.real**(1/3) for x in lam if 2.0**3<x.real<3.4**3 and abs(x.imag)<1e-7)
    def near(r):
        f,w=eigh(h+v/r**3,subset_by_value=(-.15,.15),driver='evr')
        return f*1e3,abs(w[i])**2
    rows=[]
    for r in rs:
        f,w=near(r)
        k=np.argmin(abs(f))
        assert abs(f[k])<1.e-4
        if w[k]<1.e-8:continue
        vals=[]
        for sign in (-1,1):
            df,p=near(r+sign*1.e-5)
            vals.append(df[np.argmin(abs(df))])
        rows.append(dict(model=file.stem,dimension=len(h),R_um=r,detuning_MHz=f[k],weight=w[k],
                       slope_MHz_um=(vals[1]-vals[0])/(2.e-5)))
    print(file.stem,len(h),[(round(r['R_um'],6),round(r['weight'],5)) for r in rows],flush=True)
    if file.stem=='parallel_3_3_25':
        table=[]
        for r in np.unique(np.round(np.r_[np.arange(2.25,2.801,.005),[row['R_um'] for row in rows]],8)):
            f,w=near(r)
            mask=w>1.e-8
            if not mask.any():continue
            f,w=f[mask],w[mask]
            k=np.argmin(abs(f))
            table.append(dict(R_um=r,closest_MHz=f[k],weight=w[k],within_10MHz=w[abs(f)<10].sum()))
        save(OUT/'parallel_distance.csv',table)
    return rows

if __name__=='__main__':
    rows=[]
    for path in sorted(OUT.glob('parallel_*_*_*.npz')):
        rows+=scan(path)
    if rows:save(OUT/'parallel_roots.csv',rows)
