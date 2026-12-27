"""Regression checks for 53S at 2.2 um. Run once the channel tables exist."""
import json
from dataclasses import asdict
from cz53_22 import (c,N,OUT,D,NAMES,FIXED,old,control,design,setup,solve,
                    distribution,simpson,sparse,grid,np)
from cz53_22_results import TAGS,HAAR,LOSS,values,baseline

def read(tab):
    return c.read(OUT/(tab+'.csv'))

def test_unchanged_physics_and_old_controls():
    cfg=json.loads((OUT/'config.json').read_text(encoding='utf-8'))
    prev=json.loads((c.OUT/'config.json').read_text(encoding='utf-8-sig'))
    assert {k for k in prev if prev[k]!=cfg[k]}=={'site_um','blockade_MHz'}
    assert D==cfg['site_um']==2.2 and abs(cfg['blockade_MHz']-28800/2.2**6)<1e-10
    for tag in FIXED:
        e,p,z=old(tag)
        assert (e,p,z)==control(tag)[:3]
        a,b=asdict(setup(e)),asdict(c.setting(e))
        assert {k for k in a if a[k]!=b[k]}=={'distance','blockade'}
        original=c.wave(c.setting(e),p,1200)
        for f,g in zip(c.wave(setup(e),control(tag)[1],1200),original):
            np.testing.assert_array_equal(f,g)
        assert abs(1000*original[0][-1]-design(tag)['duration_ns'])<1e-9
    edge,p,z,zn=control('edge60_fit')
    assert edge==.06 and p!=control('edge60')[1] and z==zn
    assert c.coherent(setup(edge),p,960)['fidelity']>.99999

def test_quadrature_and_moments():
    for tag in NAMES:
        T=design(tag)['duration_ns']*.001
        r,xy,xyz=distribution(D,T)
        sig2=2*(c.W[:3]**2+(.5*T*c.W[3:])**2)
        for pdf,n in ((xy,2),(xyz,3)):
            assert abs(simpson(pdf,x=r)-1)<1e-8
            assert abs(simpson(pdf*r*r,x=r)-D**2-sig2[:n].sum())<1e-7
        assert .0087<simpson(xyz[r>=3.],x=r[r>=3.])<.0090
        for mode in ['quiet','total','doppler']:
            x,v=values(tag,mode)
            np.testing.assert_array_equal(x,grid() if mode=='quiet' else sparse())
            assert np.all(np.isfinite(v)) and np.min(v[:,1:])>-.0001
            np.testing.assert_allclose(v[:,0],v[:,1:4].sum(1)+.8*v[:,4:].sum(1),atol=1e-5,rtol=0)
        assert min(float(q['fraction']) for q in read(tag+'_noise'))>.999999

def test_direct_nominal_channel_and_old_reference():
    for tag in NAMES:
        x,q=values(tag,'quiet')
        np.testing.assert_allclose(solve((tag,D,'quiet',None))[0],q[x==D][0],atol=1e-5,rtol=0.)
        assert abs(float(read(tag+'_convergence')[0]['diff_ppm']))<2.
    ref=read('baseline_check')
    assert set(r['name'] for r in ref)==set(FIXED)
    for chk in ref:
        tag=chk['name']
        base,s=baseline(tag)
        assert float(s['error_ppm'])==float(chk['reference_ppm'])
        assert max(abs(float(v)) for k,v in chk.items() if k.startswith('diff_'))<.5
        # Paired checks on sampled channels before spatial averaging.
        for mode in ['quiet','total']:
            x,v=values(tag,mode)
            y,u=values(tag,mode,base)
            _,ii,jj=np.intersect1d(x,y,return_indices=True)
            assert len(ii)>25
            np.testing.assert_allclose(v[ii],u[jj],atol=1e-4,rtol=0)

def test_type_shares_and_total():
    data=read('summary')
    assert [v['name'] for v in data]==TAGS
    for row in data:
        tag=row['name']
        def group(tab):
            return [a for a in read(tab) if a['name']==tag]
        def add(tab,key):
            return sum(float(q[key]) for q in group(tab))
        total=1e4*(100-float(row['F_pct']))
        assert abs(float(row['error_ppm'])-total)<1e-5
        assert abs(total-sum(float(row[k]) for k in HAAR))<1e-5
        assert abs(float(row['Pauli_Haar_ppm'])-.8*float(row['Pauli_probability_ppm']))<1e-5
        assert abs(sum(float(row[k]) for k in ['BBR_ppm','residual_R_ppm','recapture_ppm'])-float(row['loss_ppm']))<1e-5
        assert set(a['source'] for a in group('budget'))=={'control','intermediate','rydberg','xy','axial',
                    'doppler','ir_static','field','phase420','phase1013','recapture'}
        for key in ['error_ppm',*LOSS,'Pauli_Haar_ppm']:
            assert abs(add('budget',key)-float(row[key]))<1e-5
        assert abs(add('budget','share_pct')-100)<1e-7
        for tab in ['types','types_detail']:
            assert abs(add(tab,'share_of_infidelity_pct')-100)<1e-7
            assert abs(add(tab,'share_of_events_pct')-100)<1e-7
            assert abs(add(tab,'infidelity_ppm')-total)<1e-5
            assert abs(add(tab,'probability_ppm')-sum(float(row[k]) for k in LOSS))<1e-5
        p=group('pauli_ppm')[0]
        assert abs(sum(float(p[k]) for k in c.LABELS)+float(row['loss_ppm'])+float(row['leakage_ppm'])-1e6)<1e-5
        assert abs(sum(float(p[k]) for k in c.LABELS[1:])-float(row['Pauli_probability_ppm']))<1e-5
        assert all(abs(float(p[k])-float(p[k[::-1]]))<1.e-6 for k in c.LABELS)
