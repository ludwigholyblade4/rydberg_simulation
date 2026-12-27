"""Conditional coherent comparison at the center and nearby crossings, no averaging."""
import os
if __name__=='__main__':os.environ['CZ108_LEVEL']='70'
from cz70_pair_drive import *
from scipy.linalg import eigh

def diagnostics():
    assert LEVEL==70
    roots=read(OUT/'parallel_roots.csv')
    rows=[]
    for file in sorted(OUT.glob('parallel_*_*_*.npz')):
        r0=min((float(row['R_um']) for row in roots if row['model']==file.stem),key=lambda r:abs(r-2.5))
        d=np.load(file)
        i=int(d['i'])
        rs=np.array([2.5,r0])
        spec=[eigh(np.diag(d['diag'])+d['vd']/r**3) for r in rs]
        freq=np.array([q[0]*1000 for q in spec])
        amp=np.array([abs(q[1][i]) for q in spec])
        np.testing.assert_allclose((amp**2).sum(axis=1),1.,atol=1.e-10)
        assert abs(freq[1]).min()<1e-6
        assert not np.any(abs(freq[0])<10)
        for name in ['original','edge60']:
            p,s=compare(freq,amp,name,1280,rs)
            p2,s2=compare(freq,amp,name,2560,rs)
            for j,r in enumerate(rs):
                k=np.argmin(abs(freq[j]))
                rows.append(dict(model=file.stem,name=name,R_um=r,MHz=freq[j,k],weight=amp[j,k]**2,
                    delta_ppm=p2[j]-s2[j],step_difference_ppm=(p2[j]-s2[j])-(p[j]-s[j])))
    save(OUT/'parallel_check.csv',rows)
if __name__=='__main__':diagnostics()
