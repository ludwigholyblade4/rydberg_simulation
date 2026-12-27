"""Regression tests for 70S and the unchanged 53S reference."""
import os,sys,subprocess
from run8 import ROOT,json,np
from laser_analysis import read

A=ROOT/'cz108_70S'
REF=ROOT/'cz108'

def rows(path):
    return {r['name']:r for r in read(path)}

def test_level_and_conditions():
    cfg=json.loads((A/'config.json').read_text())
    old=json.loads((REF/'config.json').read_text())
    assert cfg['principal_n']==70 and old.get('principal_n',53)==53
    for k in ['T_radial_uK','T_axial_uK','trap','drive_wavelength_nm','excitation_axis',
              'axis','axis_tweezer','site_um','B_G','B_RMS_mG','rabi_MHz','delta_MHz',
              'IR_power_rms','IR_slope_MHz','phase_image','phase_min_Hz','phase_max_Hz',
              'phase_rms_mrad','room_K','steps']:
        assert cfg[k]==old[k]
    assert 146<cfg['tau_room_us']<147 and 3500<cfg['blockade_MHz']<3600
    atom=json.loads((A/'atom.json').read_text())
    assert abs(cfg['tau_room_us']-atom['lifetime_check_us'])<.4
    assert abs(cfg['blockade_MHz']*cfg['site_um']**6+atom['C6_over_h_MHz_um6'])<1e-7
    assert abs(atom['IR_intensity_ratio']*atom['IR_dipole_ratio']**2-1)<1e-10
    assert 1.50<cfg['slope_MHz_G']<1.51
    assert all(i['path'].find('53S')<0 for i in read(A/'transitions.csv'))
    reference=rows(REF/'design.csv')
    actual=rows(A/'design.csv')
    for prev,new in [('original','original'),('initial20','initial20'),('edge60','same60')]:
        for k in ['amplitude','ratio','phi0','linear','cycles','sign','edge_ns','duration_ns']:
            assert float(reference[prev][k])==float(actual[new][k])
    assert float(actual['edge60']['fidelity'])>float(actual['same60']['fidelity'])

def test_70s_budget():
    results=rows(A/'summary.csv')
    assert set(results)=={'original','edge60','same60','initial20'}
    values=rows(A/'pauli_ppm.csv')
    for key,row in results.items():
        b=[r for r in read(A/'budget.csv') if r['name']==key]
        assert len(b)==11
        for col in ['loss_ppm','leakage_ppm','Pauli_Haar_ppm','error_ppm']:
            assert abs(sum(float(r[col]) for r in b)-float(row[col]))<1.e-6
        p=sum(float(v) for k,v in values[key].items() if k not in ('II','name'))
        assert abs(p-float(row['Pauli_probability_ppm']))<1.e-6
        assert abs(p+float(values[key]['II'])+float(row['loss_ppm'])+float(row['leakage_ppm'])-1.e6)<1.e-5
        assert abs(float(row['error_ppm'])-1e4*(100-float(row['F_pct'])))<1.e-6
        assert abs(float(row['error_ppm'])-float(row['loss_ppm'])-float(row['leakage_ppm'])-.8*p)<1.e-5
        assert len(read(A/(key+'_total.csv')))==110
    assert max(abs(float(r['difference_ppm'])) for r in read(A/'convergence.csv'))<3.

def test_70s_replay_and_separate_output():
    code="""
from cz108_results import *
assert LEVEL==70 and OUT.name=='cz108_70S'
assert abs(setting().split-split(B))<1e-9
assert abs(setting().hfs-ATOM['RHFS_MHz'])<1e-10
for name in ['original','edge60']:
    edge,p,z=params(name)
    assert abs(coherent(setting(edge),p,960)['z_rad']-z)<1e-10
    np.testing.assert_allclose(solve(name),curve(name,'quiet')(D),atol=1e-5)
    x=np.genfromtxt(OUT/(name+'_waveform.csv'),delimiter=',',names=True,encoding='utf-8-sig')
    np.testing.assert_allclose(p.phase(x['u_rad']),x['cos_phase_rad'])
    assert abs(sum(x['Omega_over_2pi_MHz']*x['dt_ns']*.001)-p.cycles)<1e-6
    assert np.allclose(x['phase_rate_MHz'],x['compensation_MHz']+x['chirp_MHz'])
    v=sum(by_source(name).values())
    f=(1-lost(name))*packed(v)['F_pct']
    assert abs(f-float(next(r['F_pct'] for r in read(OUT/'summary.csv') if r['name']==name)))<1e-9
"""
    subprocess.run([sys.executable,'-X','utf8','-c',code],cwd=ROOT,
                   env=os.environ|{'CZ108_LEVEL':'70'},check=True)


def test_70s_transfer_and_pair_diagnostics():
    for item in read(A/'compare_summary.csv'):
        gain=sum(float(r['reduction_ppm']) for r in read(A/'compare_budget.csv')
                 if r['waveform']==item['waveform'])
        assert abs(gain-float(item['gain_ppm']))<1.e-5
    check=read(A/'pair_check.csv')
    centers=[q for q in check if float(q['um'])==2.5]
    assert {int(q['deg']) for q in centers}=={0,90}
    assert len(centers)==6
    assert all(0<float(q['weight'])<1 for q in centers)
    for source in read(A/'slope_check.csv'):
        match=rows(A/'summary.csv')[source['name']]
        assert abs(float(source['approx_F_pct'])+float(source['delta_vs_fixed_slope_ppm'])/1e4-float(match['F_pct']))<1e-8
    for name in ['original','edge60']:
        candidates=[q for q in read(A/'pair_drive.csv') if q['name']==name and float(q['um'])==2.5]
        assert len(candidates)>=3
        assert all(abs(float(q['delta_ppm'])-float(q['pair_ppm'])+float(q['scalar_ppm']))<1e-6 for q in candidates)
