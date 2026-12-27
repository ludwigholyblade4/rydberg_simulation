"""Convergence and coupling weights for the largest perpendicular basis."""
import os
if __name__=='__main__': os.environ['CZ108_LEVEL']='70'
from cz70_pair_drive import *
from gate import evolve

def verify():
    assert LEVEL==70
    a=np.load(OUT/'check_perpendicular.npz')
    rs,freq,amp=a['um'],a['freq_MHz'],a['amp']
    np.testing.assert_allclose((amp**2).sum(axis=1),1.,atol=1e-9)
    rows=[]
    for name in ['original','edge60']:
        edge,pulse,z=params(name)
        data={}
        for n in [1280,2560,5120]:
            p,s=compare(freq,amp,name,n,rs)
            data[n]=p-s
        single,scalar=star(C/rs[:,None]**6,np.ones((len(rs),1)),name,1280)
        for j,r in enumerate(rs):
            _,_,sa,sb,ab=evolve(pulse,setting(edge).f,C/r**6,1280,edge=edge)
            assert abs(single-sa[-1,0])<1e-5 and abs(scalar[j]-ab[-1,0])<1.2e-5
            w=amp[j]**2
            sel=np.abs(freq[j])<10.
            idx=np.argmax(w*sel)
            row=dict(name=name,um=r,weight_10MHz=w[sel].sum(),
                  largest_nearby_MHz=freq[j,idx] if sel.any() else None,
                  largest_nearby_weight=w[idx] if sel.any() else 0.,
                  delta_1280_ppm=data[1280][j],delta_2560_ppm=data[2560][j],
                  delta_5120_ppm=data[5120][j])
            rows.append(row)
            print(row)
    save(OUT/'perpendicular_check.csv',rows)
if __name__=='__main__':verify()
