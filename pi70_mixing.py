"""Native PairInteraction eigenbasis projections for a parallel 70S pair.
No pulse propagation. Frequencies in MHz, lengths in micrometres.
"""
from pi70_spacing import build, options, F, B, ROOT, CFG, np, csv, pi
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import sys, gc, json

OUT=ROOT/'pi70_mixing'
OUT.mkdir(exist_ok=True)
RAW=OUT/'native'
RAW.mkdir(exist_ok=True)
PRIOR=ROOT/'pi70_spacing'

def read(path):
    with path.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def save(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
def root(tag,index=-1):
    return float(read(PRIOR/(tag+'_roots.csv'))[index]['R_um'])

JOBS={
    'QQ_n5l5':[3.,3.7,2.5,root('QQ_n5l5',0),root('QQ_n5l5',1),3.2,3.4,3.6,3.8,3.5,3.1,3.3],
    'DD_n5l7':[3.7,3.,root('DD_n5l7'),2.5,3.2,3.4,3.6,3.8,3.5,3.1,3.3],
    'QQ_n4l4':[root('QQ_n4l4'),2.5,3.,3.7],
    'DD':[root('DD'),2.5,3.,3.7],
    'QQ_n5l4':[root('QQ_n5l4'),3.,3.7]
}
def stem(tag,r):return RAW/f'{tag}_{r:.10f}'
def split_labels(state,amp,n=10):
    # Each KetPair consists of two isolated field eigenstates. Use their
    # principal bare components only for labelling, never for projecting.
    pieces=[]
    for j in np.argsort(-abs(amp))[:n]:
        k=state.get_ket(int(j))
        a,b=[atom.get_corresponding_ket().get_label() for atom in k.state_atoms]
        pieces.append(dict(rank=len(pieces)+1,atom1=a,atom2=b,component_amplitude=amp[j],
                           component_w=abs(amp[j])**2))
    return pieces

def native(tag,r,source,*,order=None,destination=None):
    t=perf_counter()
    i,ref,p,k=source
    target=p.get_state(int(i))
    system=pi.SystemPair(p).set_interaction_order(options[tag][3] if order is None else order)
    system.set_distance(float(r),angle_degree=0.,unit='micrometer')
    system.diagonalize(diagonalizer='lapacke_evd',rtol=1.e-13)
    basis=system.get_eigenbasis()
    e=np.asarray(system.get_eigenenergies('MHz'))-ref
    amp=basis.get_amplitudes(target)
    w=basis.get_overlaps(target)
    bare=basis.get_overlaps((k,k))
    assert np.allclose(np.abs(amp)**2,w,rtol=1.e-11,atol=1.e-18)
    assert abs(w.sum()-1)<1.e-7 and np.all(np.diff(e)>=0)
    assert abs(bare.sum()-p.get_overlaps((k,k)).sum())<1.e-7
    g=F*np.sqrt(2*w)
    k_near=int(np.argmin(abs(e)))
    k_main=int(np.argmax(w))
    k_peak=int(np.argmax(g/np.maximum(abs(e),1.e-9)))
    k_band=int(np.argmax(np.where(abs(e)<F,w,-1))) if np.any(abs(e)<F) else None
    groups={'closest':k_near,'main':k_main,'largest_g_over_Delta':k_peak,'brightest_in_1x':k_band}
    selected=[]
    for j in dict.fromkeys(groups.values()):
        if j is None:continue
        state=basis.get_state(j)
        coeff=state.get_coefficients()
        assert abs(np.sum(abs(coeff)**2)-1)<1.e-7
        assert abs(abs(np.vdot(coeff,target.get_coefficients()))**2-w[j])<1.e-8
        roles='+'.join(name for name,index in groups.items() if index==j)
        for info in split_labels(state,coeff):
            selected.append(dict(model=tag,R_um=r,role=roles,index=j,delta_MHz=e[j],rr_w=w[j],g_MHz=g[j],**info))
    dest=stem(tag,r) if destination is None else destination
    save(Path(str(dest)+'_components.csv'),selected)
    np.savez(str(dest)+'.npz',tag=tag,r=r,delta=e,amp=amp,w=w,bare=bare,ref=ref,
             target_bare_overlap=float(p.get_overlaps((k,k))[i]),frequency=F,magnetic_field=B,version=pi.__version__)
    print(tag,round(r,8),len(e),'nearest',e[k_near],w[k_near],'peak',e[k_peak],g[k_peak],'sum',w.sum(),
          'sec',round(perf_counter()-t,1),flush=True)
def chunk(items):
    tag,distances=items
    missing=[r for r in distances if not Path(str(stem(tag,r))+'.npz').exists()]
    if not missing:return
    _,i,ref,_,p,k=build(*options[tag])
    for r in missing:
        native(tag,r,(i,ref,p,k))
        gc.collect()

if __name__=='__main__':
    tags=sys.argv[1:] or list(JOBS)
    tasks=[(tag,JOBS[tag][start::2]) for start in range(2) for tag in tags]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(chunk,tasks))
