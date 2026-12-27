"""Independent eigensystem, crossing, file and 3D quantile checks."""
from pi53_results import *
from pi70_labels import label_table
import csv
from collections import Counter
from scipy.stats import qmc
from scipy.special import ndtri

def attach_labels():
    rows=read(OUT/'components.csv')
    records=[]
    for tag in JOBS:
        labels=label_table(tag,n=53,args=MODELS[tag])
        used=set()
        for row in rows:
            if row['model']!=tag:continue
            for atom in ('atom1','atom2'):
                name=row[atom]
                assert name in labels
                used.add(name)
                row[atom+'_min_label_w']=min(q[1] for q in labels[name])
                row[atom+'_unique_majority']=len(labels[name])==1 and labels[name][0][1]>.5
        for name in sorted(used):
            for j,w,other,v in labels[name]:
                records.append(dict(model=tag,label=name,atomic_index=j,largest_w=w,next_label=other,next_w=v))
    save(OUT/'components.csv',rows)
    save(OUT/'atom_labels.csv',records)
    print(len(rows),'components;',sum(not (r['atom1_unique_majority'] and r['atom2_unique_majority']) for r in rows),
          'ambiguous labels')
def verify():
    rows=read(OUT/'summary.csv')
    key=lambda q:(q['model'],float(q['R_um']))
    assert set(map(key,rows))=={(tag,r) for tag in JOBS for r in JOBS[tag]+checkpoints(tag)}
    counts=Counter()
    ranks={}
    for row in rows:
        tag,r=key(row)
        x=read_native(tag,r)
        d,w=x['delta'],x['w']
        np.testing.assert_allclose(abs(x['amp'])**2,w,atol=1.e-18,rtol=1.e-10)
        assert abs(w.sum()-1)<1.e-8 and np.all(np.diff(d)>=0)
        assert abs(d[w.argmax()]-float(row['main_MHz']))<1.e-8
        if row['refined_zero']=='False':
            beff=1/np.sqrt(np.sum(w/d**2))
            assert abs(float(row['B_spectral_MHz'])-beff)<1.e-7
            assert abs(float(row['g_over_delta_max'])-np.max(F*np.sqrt(2*w)/abs(d)))<1.e-7
        else:
            assert min(abs(d))<1.e-4 and not row['B_spectral_MHz']
    with (OUT/'all_levels.csv').open(encoding='utf-8-sig') as f:
        for q in csv.DictReader(f):
            k=key(q)
            counts[k]+=1
            assert int(q['rank'])==counts[k]
            assert abs(float(q['coupling_MHz'])-F*np.sqrt(2*float(q['rr_weight'])))<1.e-11
            assert 0<=float(q['amplitude_envelope'])<=ranks.get(k,1.)
            ranks[k]=float(q['amplitude_envelope'])
    assert counts=={key(q):int(q['n']) for q in rows}
    events=read(OUT/'roots.csv')
    for q in events:
        assert float(q['residual_MHz'])<1.e-4
        if q['native_w']:
            assert abs(float(q['native_delta_MHz']))<1.e-4
            assert np.isclose(float(q['native_w']),float(q['weight']),rtol=.001,atol=1.e-15)
    checks=read(OUT/'inertia_checks.csv')
    assert all(q['agrees']=='True' for q in checks),[q for q in checks if q['agrees']!='True']
    for tag in JOBS:
        grid=np.linspace(1.33,3.54,2211)
        shifts=read(OUT/(tag+'_shifts.csv'))
        assert np.all(np.max([.85*float(q['span_um'])-abs(grid-float(q['R0_um'])) for q in shifts],axis=0)>0)
    # Re-diagonalize a fresh absolute-frequency matrix using SciPy instead of PI.
    mat,i,ref,s,p,k=build(*MODELS['Q25'],n=53)
    for r in [2.,2.5]:
        e,u=eigh(mat(r))
        z=read_native('Q25',r)
        np.testing.assert_allclose(e,z['delta'],atol=1.e-5,rtol=0.)
        np.testing.assert_allclose(abs(u[i])**2,z['w'],atol=1.e-7,rtol=0.)
        print(r,'full spectrum max differences',max(abs(e-z['delta'])),max(abs(abs(u[i])**2-z['w'])))
    x,y,z=ndtri(qmc.Sobol(3,scramble=True,seed=53).random_base2(19)).T*widths(config=CFG,time_us=T/2)[:,None]
    for row in read(OUT/'thermal_spectra.csv'):
        d=float(row['d_um'])
        qs=np.percentile(np.sqrt((x+d)**2+y*y+z*z),[5,50,95])
        np.testing.assert_allclose(qs,[float(row[k]) for k in ('p05','p50','p95')],atol=.0015,rtol=0)
        assert float(row['direct_difference_MHz'])<.001
    print('Checked',len(rows),'native spectra,',sum(counts.values()),'lines,',len(events),'root records,',
          len(checks),'signed crossing counts;',sum(q['native_w']!='' for q in events),'direct root checks')
if __name__=='__main__':
    attach_labels()
    verify()
