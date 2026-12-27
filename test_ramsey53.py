"""Compare the Ramsey pipeline with direct energies and direct optical quadrature."""
import pytest
from ramsey53 import *
from PIL import Image

def test_timing():
    assert RIN==.005 and np.isclose(TP,.0784)
    assert abs(area(TP)-.25)<.0011
    assert np.allclose(OFF,TIME+2*TP)
    rows=c.read(DEST/'sequence_1us.csv')
    b,ir,w=np.array([[float(v[k]) for v in rows] for k in
                     ['blue_power','ir_relative_power','trap_relative_power']])
    assert np.all(ir==1)
    assert np.array_equal(np.where(np.diff(w)!=0)[0],np.array([24,24+1250+196]))
    assert np.allclose(b[25:123],b[1373:1471])
    assert np.count_nonzero(b>0)==196 and not (b*w).any()
    assert np.max(b[123:1373])==0.

def test_dressed_state():
    # The small 6P component replaces an equal weight of the bare Rydberg
    # amplitude, so only the difference in decay rates is added to 1/TR.
    approx=np.sum(II**2/DET**2)/4*(1/.110-1/TR)
    assert abs(1/T1-1/TR-approx)<1e-6
    h=e.single(setup(),np.zeros(1),np.zeros(1))[0,2:,2:]
    _,z=np.linalg.eigh(h)
    p=np.sum(abs(z[:3,np.argmax(abs(z[3]))])**2)
    assert abs(1/T1-((1-p)/TR+p/.110))<1e-9
    assert abs(K+SHIFT_I)<.001
    assert abs(ideal(abs(K)*RIN)-53.412)<.001
    assert np.isclose(K_B,1.42903,atol=1.e-5)
    x=np.linspace(-.35,.35,15)
    r=np.linspace(.011,-.012,15)
    a,_,d=pulse(x,r,n=384)
    assert np.all(abs(a)>.95)
    assert max(d)<2.5e-4

def test_no_background():
    # With all technical sources switched off, no motion and no dissipation,
    # there must be no contrast decay, including after both finite pulses.
    y=unit(abs(response(0.,0.,0.,False)[0]))
    np.testing.assert_allclose(y,1.,atol=1.e-11,rtol=0)
    cfg=json.loads((DEST/'parameters.json').read_text(encoding='utf8'))
    assert cfg['extra_background_kHz']==0 and not cfg['fit_to_measured_T2']
    assert cfg['IR_RIN']==.005 and cfg['B_rms_mG']==1.
    assert np.isclose(cfg['blue_RIN'],.0029)
    assert np.isclose(PHASE_RMS*1.e3,11.67,atol=.001)
    for t in SITES.values():
        assert np.isclose(t.u,220.) and np.isclose(t.depth,4.5840562)
    assert len(c.read(DEST/'summary.csv'))==6

def test_independent_noise_quadrature():
    # Compare direct quadrature off the interpolation grid. Integrate over
    # both power errors and magnetic field, with a fixed signed Doppler shift.
    delta=-.0587
    times=np.array([0,19,79,145,275,368])
    nodes,weights=hermgauss(5)
    nodes=nodes*np.sqrt(2)
    weights/=np.sqrt(np.pi)
    u,v=np.meshgrid(nodes*RIN,nodes*BLUE_RIN)
    direct=0.
    for db,w in zip(nodes*B_RMS,weights):
        z,ev,_=pulse(delta,u.ravel(),n=384,blue=v.ravel(),db=db)
        direct+=w*(np.outer(weights,weights).ravel()*z)@np.exp(-1j*TAU*ev[:,None]*TIME[times])
    pred=np.polynomial.polynomial.polyval(delta,response()[:,times])*np.exp(-1j*TAU*delta*TIME[times])
    np.testing.assert_allclose(unit(abs(direct)),unit(abs(pred)),atol=1.e-6,rtol=0)

def test_phase_spectrum():
    # No constant low-frequency phase can affect the phase difference.
    x=phase_filter()
    assert 0.<x.min()<=x.max()<=1. and 1.-x.min()<4*PHASE_RMS**2
    np.testing.assert_allclose(x,phase_filter(1000.,384),rtol=0,atol=1.e-8)
    assert np.ptp(x)>1.e-7

@pytest.mark.parametrize('site',list(SITES))
def test_recapture_and_doppler(site):
    trap=SITES[site]
    T=20
    live,base,_,k=sample(trap,T,318,16)
    atom=normals(16,318,dim=6)*trap.widths(T)[:,None]
    atom=atom[:,trap.energy(atom,0)<0]
    assert k==atom.shape[1] and np.isclose(k,base.sum())
    for i in [0,19,42,77,141,173,288,360,400]:
        ok=trap.energy(atom,OFF[i])<0
        assert np.isclose(live[i].sum(),ok.sum(),atol=1e-6,rtol=0)
        exact=np.cos(TAU*TIME[i]*KB_EFF*atom[3,ok]).sum()/k
        assert abs(live[i]@np.cos(TAU*TIME[i]*FREQ)/k-exact)<1e-9
    for T in TEMPS:
        m,p,meta=motion(site+'_'+str(T))
        assert meta['temperature']==T
        assert np.all((p>=0)&(p<=1+1e-12))
        assert p[-1]<p[0] and np.isclose(m[1,0,0],1.)
        if T==5:
            theory=np.exp(-2*np.pi**2*(TIME*trap.widths(T)[3]*KB_EFF)**2)
            np.testing.assert_allclose(theory,m[1,0].real,atol=3e-5)

@pytest.mark.parametrize('T',TEMPS)
def test_figures_and_curves(T):
    from ramsey53_plot import read
    d,y=read(T)
    assert set(d)==set(SITES)
    np.testing.assert_allclose(y['SLM']['survival'],y['AOD']['survival'],rtol=0.,atol=3.e-5)
    np.testing.assert_allclose(y['SLM']['raw'],y['AOD']['raw'],rtol=0.,atol=3.e-5)
    for s in SITES:
        row=d[s]
        assert float(row['depth_uK'])==220.
        m,p,meta=motion(f'{s}_{T}')
        assert np.isclose(meta['depth_uK'],220.)
        np.testing.assert_allclose(p,y[s]['survival'],atol=1.e-12)
        np.testing.assert_allclose(contrast(m[0],response()),y[s]['raw'],rtol=0,atol=1.e-12)
        corrected=y[s]['raw']*p[0]/p
        np.testing.assert_allclose(corrected,y[s]['conditional'],rtol=0,atol=1.e-12)
        np.testing.assert_allclose(contrast(m[1],response()),y[s]['no_escape'],rtol=0,atol=1.e-12)
        assert abs(crossing(corrected)-float(row['conditional_us']))<1.e-7
        for k in ['raw','conditional','no_escape','no_loss','thermal_only']:
            assert abs(crossing(y[s][k])-float(row[k+'_us']))<1e-7
            assert abs(y[s][k][0]-1)<1e-12
        assert float(row['raw_us'])<float(row['no_loss_us'])<float(row['thermal_only_us'])
        assert np.isclose(float(row['raw_us']),{20:3.5514,10:4.9931,5:6.9672}[T],atol=.0002)
        variants={r['scenario']:float(r['change_from_full_ns']) for r in c.read(DEST/'sensitivity.csv')
                  if r['key']==f'{s}_{T}'}
        assert variants['full']==0
        assert 0<variants['without_phase']<.01
        assert 0<variants['without_B']<variants['without_1014_RIN']<variants['thermal_and_decay']
        assert abs(variants['without_420_RIN'])<.01
    with Image.open(DEST/f'Ramsey_{T}uK.png') as im:
        assert im.width>2000 and im.height>1500
        im.verify()
