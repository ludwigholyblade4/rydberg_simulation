"""Compare the Ramsey pipeline with direct energies and direct optical quadrature."""
import pytest
from ramsey53 import *
from cz53_ramsey import infer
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
    assert np.isclose(cm_time(abs(K)*RIN),53.316,atol=1e-3)
    x=np.linspace(-.93,.93,15)
    r=np.linspace(.011,-.012,15)
    a,_,d=pulse(x,r,n=384)
    np.testing.assert_allclose(a,polyval2d(S*x+K*r,r,model()),atol=4e-5)
    assert max(d)<2.5e-4

def test_independent_noise_quadrature():
    # Integrate pulses and the actual non-Hermitian dark eigenmode at
    # independent static frequency and intensity nodes, without Taylor moments.
    h,w=np.polynomial.hermite.hermgauss(14)
    u,i=np.meshgrid(h*np.sqrt(2)*.17,h*np.sqrt(2)*RIN)
    z,d,_=pulse(u.ravel(),i.ravel(),n=384)
    w=np.outer(w,w).ravel()/np.pi
    t=np.array([0.,.5,1.,1.4,2.])
    direct=abs((w*z)@np.exp(-1j*TAU*d[:,None]*t))
    width=np.hypot(S*.17,K*RIN)
    pred=common_coeff(width,RIN,model(),times=t)[0]
    np.testing.assert_allclose(unit(direct),unit(abs(pred))*np.exp(-t/(2*T1)),atol=2e-5)

@pytest.mark.parametrize('site',list(SITES))
def test_recapture_and_doppler(site):
    trap=SITES[site]
    T=20
    live,base,_,k=sample(trap,T,318,16)
    atom=normals(16,318,dim=6)*trap.widths(T)[:,None]
    atom=atom[:,trap.energy(atom,0)<0]
    assert k==atom.shape[1] and np.isclose(k,base.sum())
    for i in [0,19,42,77,141,173,288,360,400,402]:
        ok=trap.energy(atom,OFF[i])<0
        assert np.isclose(live[i].sum(),ok.sum(),atol=1e-6,rtol=0)
        exact=np.cos(TAU*TIME[i]*KB_EFF*atom[3,ok]).sum()/k
        assert abs(live[i]@np.cos(TAU*TIME[i]*FREQ)/k-exact)<4e-5
    for T in TEMPS:
        m,p,meta=motion(site+'_'+str(T))
        assert meta['temperature']==T
        assert np.all((p>=0)&(p<=1+1e-12))
        assert p[-1]<p[0] and np.isclose(m[1,0,0],1.)
        if T==5:
            theory=np.exp(-2*np.pi**2*(TIME*trap.widths(T)[3]*KB_EFF)**2)
            np.testing.assert_allclose(theory,m[1,0].real,atol=3e-5)

@pytest.mark.parametrize('t2',RAMSEY)
def test_dedup_and_reference(t2):
    sig=fit_noise(t2,('SLM_ref','AOD_ref'))
    assert np.isclose(replacement(sig)**2-sig**2,K**2*(RIN**2-RIN0**2))
    assert abs(crossing(outputs('SLM_10',replacement(sig))['common_only'])-cm_time(replacement(sig)))<1.e-6
    for r in c.read(DEST/'same_temperature_inverse.csv'):
        if float(r['reference_T2_us'])==t2:assert abs(float(r['raw_us'])-t2)<1e-7

@pytest.mark.parametrize('T',TEMPS)
def test_figures_and_curves(T):
    from ramsey53_plot import read,FIX
    d,y=read(T)
    assert len(d)==10
    for s in SITES:
        for t in RAMSEY:
            row=d[s,str(t),FIX]
            sig=replacement(infer(t))
            assert np.isclose(sig*1000,float(row['common_kHz']))
            assert np.isclose(float(row['common_ideal_us']),ideal(sig))
            assert np.isclose(float(row['common_only_us']),cm_time(sig))
            for k in ['raw','common_only','no_loss']:
                assert abs(crossing(y[s,t][k])-float(row[k+'_us']))<1e-7
                assert abs(y[s,t][k][0]-1)<1e-12
            assert float(row['raw_us'])<float(row['no_loss_us'])<float(row['common_only_us'])
    with Image.open(DEST/f'Ramsey_{T}uK.png') as im:
        assert im.width>2000 and im.height>1500
        im.verify()
