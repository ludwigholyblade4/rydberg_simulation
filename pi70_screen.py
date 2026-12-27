"""Static PairInteraction screen only. No CZ/Pulse imports and no time evolution.
MHz throughout, positive frequencies above the two isolated field-dressed atoms.
"""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import json,csv
from pathlib import Path
import numpy as np
import pairinteraction as pi
from scipy.linalg import eigh
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'pi70_screen'
CFG=json.loads((ROOT/'cz108_70S/config.json').read_text(encoding='utf8'))
F=CFG['rabi_MHz']
D=CFG['site_um']
B=CFG['B_G']

def save(path,records):
    with (OUT/path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def build(dn,l,win,order,dia=True,sector=True,*,n=70):
    b=pi.BasisAtom('Rb',n=(n-dn,n+dn),l=(0,l),mode='exact')
    a=pi.SystemAtom(b).set_magnetic_field([0,0,B],unit='gauss')
    a.set_diamagnetism_enabled(dia).diagonalize()
    k=pi.KetAtom('Rb',n=n,l=0,j=.5,m=.5)
    ref=2*a.get_corresponding_energy(k,'MHz')
    # Library parity signs; verify with the actual target projection and the unfiltered basis.
    p=pi.BasisPair([a,a],m=(1,1),energy=(ref-win*1000,ref+win*1000),energy_unit='MHz',
                   parity_under_inversion='odd' if sector else None,
                   parity_under_permutation='odd' if sector and order==3 else None)
    ov=np.abs(p.get_amplitudes((k,k)))
    i=int(ov.argmax())
    assert ov[i]>.9999
    s=pi.SystemPair(p).set_interaction_order(order)
    def matrix(r):
        s.set_distance(float(r),angle_degree=0.,unit='micrometer')
        h=s.get_hamiltonian('MHz').toarray()
        h.flat[::len(h)+1]-=ref
        assert abs(h[i,i])<.01
        return h
    return matrix,i,ref,s,p,k

def record(tag,r,e,w,rank=0):
    j=int(w.argmax())
    other=np.arange(len(e))!=j
    near=int(np.argmin(abs(e)))
    close=int(np.argmin(np.where(other,abs(e-e[j]),np.inf)))
    linked=int(np.argmin(np.where(other&(w>1e-12),abs(e-e[j]),np.inf)))
    return dict(model=tag,R_um=r,size=len(e),nearest_MHz=e[near],nearest_w=w[near],
        nearest_over_Omega=abs(e[near])/F,nearest_over_sym_Omega=abs(e[near])/(F*np.sqrt(2*w[near])) if w[near]>0 else '',
        main_MHz=e[j],main_w=w[j],main_gap_MHz=abs(e[close]-e[j]),
        main_gap_over_Omega=abs(e[close]-e[j])/F,main_neighbor_w=w[close],
        linked_gap_MHz=abs(e[linked]-e[j]),linked_neighbor_w=w[linked],
        weight_1x=w[abs(e)<F].sum(),weight_5x=w[abs(e)<5*F].sum(),weight_10x=w[abs(e)<10*F].sum())

def single(tag,args,verify=False):
    matrix,i,ref,s,p,k=build(*args)
    h=matrix(D)
    e,u=eigh(h)
    w=abs(u[i])**2
    assert abs(w.sum()-1)<1.e-8
    q=record(tag,D,e,w)
    if verify:
        s.diagonalize()
        check=s.get_eigenenergies('MHz')-ref
        np.testing.assert_allclose(e,check,rtol=0,atol=1.e-4)
        ov=s.get_eigenbasis().get_overlaps((k,k))
        assert abs(e[np.argmax(w)]-check[np.argmax(ov)])<1e-4
        assert abs(ov[np.argmin(abs(e))]-q['nearest_w'])<.0001
    j=w.argmax()
    save(tag+'.csv',[dict(delta_laser_MHz=x,laser_ratio=abs(x)/F,weight=y,
                     gap_main_MHz=abs(x-e[j]),gap_main_ratio=abs(x-e[j])/F)
                     for x,y in zip(e,w)])
    print(tag,len(h),*[round(q[z],6) for z in ('nearest_MHz','nearest_w','main_MHz','main_w','main_gap_MHz','main_neighbor_w')],flush=True)
    return q

options={
    'DD_small':(2,2,15,3),
    'DD_no_dia':(3,3,25,3,False),
    'DD':(3,3,25,3),
    'DD_full':(3,3,25,3,True,False),
    'DD_30':(3,3,30,3),
    'DD_n4':(4,3,25,3),
    'DD_l4':(3,4,25,3),
    'DD_n4l4':(4,4,25,3),
    'DQ':(3,3,25,4),
    'QQ':(3,3,25,5),
    'QQ_full':(3,3,25,5,True,False),
    'QQ_n4':(4,3,25,5),
    'QQ_l4':(3,4,25,5),
    'QQ_n4l4':(4,4,25,5),
    'QQ_n5l4':(5,4,25,5),
    'QQ_n4l5':(4,5,25,5),
    'QQ_n4l4_30':(4,4,30,5)
}
def run():
    OUT.mkdir(exist_ok=True)
    cfg=dict(pi=pi.__version__,rabi_MHz=F,site_um=D,field_G=B,species='Rb',n=70,l=0,j=.5,m=.5,
             angle_deg=0,projection=1,options=options)
    (OUT/'settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    data=[]
    for tag,args in options.items():
        data.append(single(tag,args,tag in ['DD','QQ']))
        save('models.csv',data)

if __name__=='__main__':run()
