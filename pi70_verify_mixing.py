"""Check the actual saved projections, couplings, rankings and root diagnostics."""
from pi70_joint import *
from pi70_mixing import build,options
from scipy.linalg import eigh
from collections import Counter, defaultdict

def validate():
    # Independent diagonalization of one reference matrix including all eigenstates.
    mat,i,ref,s,p,k=build(*options['DD'])
    e,u=eigh(mat(3.0))
    zz=get_native('DD',3.0)
    np.testing.assert_allclose(zz['delta'],e,atol=1.e-5,rtol=0)
    np.testing.assert_allclose(zz['w'],abs(u[i])**2,atol=1.e-8,rtol=0)
    np.testing.assert_allclose(zz['bare'],abs(u.T@p.get_amplitudes((k,k)))**2,atol=1.e-8,rtol=0)
    # Limiting cases. A zero with a vanishing coupling stays dark. A weak
    # resonant line must have a much smaller envelope than a strong one.
    g,q,t,a=metrics(np.array([0.,0.,0.,80.]),np.array([0.,1.e-10,.10,.10]))
    assert a[0]==0 and a[1]<1.e-4 and a[2]==1 and a[3]<.03 and np.isinf(q[1])
    key=lambda r:(r['model'],float(r['R_um']))
    spectra={key(row):row for row in read(OUT/'summary.csv')}
    assert set(spectra)=={(tag,r) for tag,values in JOBS.items() for r in values}
    tallies=Counter()
    max_sum_err=0
    for (tag,r),row in spectra.items():
        z=get_native(tag,r)
        d=z['delta']
        w=z['w']
        g=F*np.sqrt(2*w)
        assert d.size==int(row['n']) and np.all(np.isfinite(d)) and np.all(w>=0)
        np.testing.assert_allclose(abs(z['amp'])**2,w,atol=1e-16,rtol=1.e-11)
        max_sum_err=max(max_sum_err,abs(w.sum()-1))
        np.testing.assert_allclose(np.linalg.norm(g),np.sqrt(2)*F,rtol=1e-8)
        assert abs(w.max()-float(row['main_w']))<1.e-10
        assert abs(d[np.argmin(abs(d))]-float(row['closest_MHz']))<1.e-9
        if row['refined_zero']=='False':
            assert abs(d).min()>ZEROTOL and row['B_eff_MHz']
            expected=np.sum(w/d**2)**(-.5)
            assert abs(float(row['B_eff_MHz'])-expected)<1.e-7
            np.testing.assert_allclose(float(row['all_line_rms_ratio']),np.sqrt(2)*F/expected,rtol=1.e-8)
            assert abs(float(row['top_g_over_delta'])-np.max(g/abs(d)))<1.e-10
        else:
            assert abs(d).min()<ZEROTOL and not row['B_eff_MHz']
    assert max_sum_err<1.e-8
    old=read(OUT/'comparison.csv')
    assert len(old)==sum(1 for q in read(PRIOR/'points.csv') if key(q) in spectra)
    diffs={col:max(float(row[col]) for row in old) for col in old[0] if col.endswith('_abs_difference')}
    for k,val in diffs.items():
        assert val<(1.e-6 if '_w_' in k else 1.e-3),(k,val)
    with (OUT/'all_levels.csv').open(encoding='utf-8-sig') as f:
        last=defaultdict(lambda:2.)
        ids=defaultdict(set)
        for q in csv.DictReader(f):
            k=key(q)
            idx=int(q['index'])
            assert idx not in ids[k]
            ids[k].add(idx)
            w=float(q['rr_weight'])
            g=float(q['coupling_MHz'])
            assert np.isclose(g,F*np.sqrt(2*w),rtol=1.e-11,atol=1.e-14)
            a=float(q['amplitude_envelope'])
            assert 0<=a<=last[k] and a<=np.pi*T*g+1.e-12
            last[k]=a
            tallies[k]+=1
            assert int(q['rank'])==tallies[k]
    assert tallies=={k:int(row['n']) for k,row in spectra.items()}
    comp=read(OUT/'components.csv')
    groups=defaultdict(list)
    for q in comp:
        groups[key(q),int(q['index'])].append(float(q['component_w']))
        assert float(q['component_w'])>=0 and q['atom1_unique_majority'] and q['atom2_unique_majority']
    assert all(len(v)==10 and sum(v)<=1+1.e-8 and v==sorted(v,reverse=True) for v in groups.values())
    windows=read(OUT/'local_windows.csv')
    assert len(windows)==len(read(PRIOR/'roots.csv'))
    for row in windows:
        assert abs(2*float(row['pi_time_us'])*float(row['Omega_sym_MHz'])-1)<1.e-7
        assert all(0<=float(v)<=1 for k,v in row.items() if k.startswith('Pr_'))
    print('Verified',len(spectra),'native eigensystems,',sum(tallies.values()),'levels,',len(groups),'component lists,',
          len(old),'independent prior comparisons and',len(windows),'individual windows.')
    print('Max normalization error',max_sum_err,'Max differences',diffs)
if __name__=='__main__':validate()
