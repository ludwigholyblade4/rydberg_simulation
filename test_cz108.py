"""Checks for loss, branching, Pauli normalization, geometry and the two controls."""
from cz108_results import *

def input_channel(mat):
    cols=np.zeros((64,4),complex)
    cols[CODE]=mat
    return np.einsum('bi,bj->bij',cols.T[I],cols.T[J].conj())

def test_ideal_and_all_pauli():
    z=1.23
    for op,key in zip(PM,LABELS):
        row=packed(resolve(input_channel(np.diag(target(z))@op),z))
        expected=0. if key=='II' else 1.e6
        assert abs(row['Pauli']-expected)<1.e-7
        if expected: assert abs(row[key]-expected)<1.e-7
        assert abs(row['infidelity']-.8*expected)<1.e-7
        assert abs(row['leakage'])+abs(row['loss'])<1.e-7

def test_separate_sinks():
    for i,k in [(7,'leakage'),(5,'residual_R'),(6,'residual_R'),(7*8+5,'residual_R'),(None,'BBR')]:
        rho=np.zeros((10,64,64),complex)
        if i is not None: rho[DIAG,i,i]=1.
        row=packed(resolve(rho,.3))
        assert abs(row[k]-1.e6)<1.e-5
        assert abs(row['leakage']+row['loss']-1.e6)<1.e-5
        assert abs(row['Pauli'])<1.e-8
    rho=np.zeros((10,64,64),complex)
    rho[DIAG,2,2]=1.
    row=packed(resolve(rho,0.))
    assert abs(row['leakage']-1e6*BE[2])<1.e-6
    assert abs(1/T0+(BB/TR)-1/TR)<1.e-14
    assert abs(BR_LEAK.sum()+BB-1)<1e-12

def test_workpoint_and_calibration():
    s=setting()
    assert s.nominal==s.lock==10.8 and s.delta==7800 and (s.blue,s.ir)==(237,303)
    assert s.distance==D==2.5 and abs(s.blockade-117.9648)<1.e-8
    assert 72.50<s.tau_r<72.52
    assert abs(SD*1e3-43.206)<.001 and abs(W[2]-.53356)<.0001
    assert SIG_IR==.005 and SIG_B==.001
    assert weights(FB,BLUES[1]).sum()>weights(FB,BLUES[0]).sum()
    assert abs(np.sqrt(weights(FB,BLUES[1]).sum())-.011669)<1e-6
    edge,p,_=params('original')
    assert edge==0 and p==Pulse()
    for name in NAMES:
        edge,p,z=params(name)
        assert abs(coherent(setting(edge),p,960)['z_rad']-z)<1.e-10
        q=solve(name)
        np.testing.assert_allclose(q,curve(name,'quiet')(D),atol=1e-5)
        v=read(OUT/(name+'_waveform.csv'))
        assert len(v)==1200 and abs(float(v[-1]['dt_ns'])*1200-time(name)*1e3)<1.e-8
        assert abs(sum(float(i['dt_ns'])*float(i['Omega_over_2pi_MHz']) for i in v)*.001-p.cycles)<1.e-6
        assert np.allclose([float(i['cos_phase_rad']) for i in v],p.phase(np.array([float(i['u_rad']) for i in v])))

def test_results_and_geometry():
    main=read(OUT/'summary.csv')
    assert [r['name'] for r in main]==['original','edge60','initial20']
    assert float(main[1]['F_pct'])>float(main[2]['F_pct'])>float(main[0]['F_pct'])
    for row in main:
        name=row['name']
        b=[r for r in read(OUT/'budget.csv') if r['name']==name]
        p=next(r for r in read(OUT/'pauli_ppm.csv') if r['name']==name)
        assert abs(sum(float(p[k]) for k in LABELS)+float(row['loss_ppm'])+float(row['leakage_ppm'])-1e6)<1e-5
        for k in ['loss_ppm','leakage_ppm','Pauli_Haar_ppm','error_ppm']:
            assert abs(sum(float(r[k]) for r in b)-float(row[k]))<1e-5
        assert abs(sum(float(row[k]) for k in ['loss_ppm','leakage_ppm','Pauli_Haar_ppm'])-
                   1.e4*(100-float(row['F_pct'])))<1.e-5
        assert abs(float(p['IZ'])-float(p['ZI']))<1.e-6
        assert abs(float(row['Pauli_Haar_ppm'])-.8*float(row['Pauli_probability_ppm']))<1.e-6
        r,f=distribution(name)
        assert abs(simpson(f*r,x=r)-2.6117)<.001
        assert abs(simpson(f[r>=3],x=r[r>=3])-.0403)<.0002
        assert float(row['recapture_ppm'])<.01
        assert all(float(a['fraction'])>.999999 for a in read(OUT/(name+'_noise.csv')))
        assert len(read(OUT/(name+'_total.csv')))==len(radii())
    assert max(abs(float(a['difference_ppm'])) for a in read(OUT/'convergence.csv'))<6
