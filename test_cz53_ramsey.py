"""Verify the single Ramsey noise budget, thermal sampling and chart numbers."""
from cz53_ramsey import *
from cz53_ramsey_plot import rows,key,SOURCES
import pytest

@pytest.mark.parametrize("T2",RAMSEY)
def test_ramsey_accounting(T2):
    variance=infer(T2)**2+np.mean(doppler(REF)**2)
    assert abs(T2/(2*TR)+2*np.pi**2*variance*T2**2-1)<1e-12
    assert infer(T2)>0

@pytest.mark.parametrize('T',TEMPS)
def test_same_temperature_and_loss(T):
    geo=rows('geometry',T)
    assert len(geo)==3
    for r in geo:
        for trap,site in zip(TRAPS,['SLM','AOD']):
            assert float(r[site+'_radial_uK'])==float(r[site+'_axial_uK'])==T
            assert np.isclose(float(r['sz_'+site+'_um']),trap.widths(T)[2])
            assert np.isclose(float(r['Doppler_'+site+'_kHz']),trap.widths(T)[3]*KB_EFF*1000)
        assert float(r['outside_pairs'])==0
        a,b=[float(r[k+'_escape_ppm'])*1e-6 for k in ('SLM','AOD')]
        expected=(a+b-a*b)*1e6
        assert abs(expected-float(r['pair_escape_ppm']))<1e-7
        # Independent escape estimate by direct ballistic sample counting.
        assert abs(expected-float(r['raw_pair_escape_ppm']))<max(1,5*np.sqrt(expected*1.e6/(24*2**18)))

@pytest.mark.parametrize('T',TEMPS)
def test_sources_and_probabilities(T):
    b={key(r):r for r in rows('summary',T)}
    pp={key(r):r for r in rows('pauli_ppm',T)}
    assert len(b)==6
    for n in NAMES:
        assert float(b[n,1.03]['F_pct'])<float(b[n,1.39]['F_pct'])
        for t in RAMSEY:
            item=b[n,t]
            assert abs(float(item['sigma_common_kHz'])-1000*infer(t))<1e-10
            budget=[r for r in rows('budget',T) if key(r)==(n,t)]
            assert len(budget)==8 and {r['source'] for r in budget}==set(SOURCES)
            assert set(SOURCES)=={'control','intermediate','rydberg','xy','axial','doppler','ramsey','recapture'}
            assert abs(sum(float(r['error_ppm']) for r in budget)-float(item['error_ppm']))<1e-5
            probs=np.array([float(pp[n,t][k]) for k in c.LABELS])
            assert min(probs)>=0
            lost=float(item['loss_ppm'])+float(item['leakage_ppm'])
            assert abs(lost+probs.sum()-1e6)<1e-5
            assert abs(lost+.8*sum(probs[1:])-float(item['error_ppm']))<1e-5
            assert np.isclose(float(item['F_pct']),float(item['F_internal_pct'])*(1-float(item['recapture_ppm'])*1e-6))
            assert float(item['virtual_z_rad'])==-load(n)[1]
            assert abs(float(item['original_grid_delta_ppm']))<20

def test_cold_limit_and_grid():
    for name in NAMES:
        resp=Response(name,DEST)
        assert len(resp.det.x)>=100 and len(resp.quiet.x)>=170
        assert max(abs(x['delta_ppm']) for x in resp.check(name) if x['r_um']==3.092)<30
        b=[r for r in c.read(DEST/'summary.csv') if r['name']==name]
        for t in RAMSEY:
            vals=[float(r['F_pct']) for r in b if float(r['T2_reference_us'])==t]
            assert np.all(np.diff(vals)>0)
