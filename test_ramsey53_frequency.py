"""Checks against the archived phase image and the original Ramsey simulation."""
from ramsey53_frequency import *
from PIL import Image

def test_trace_and_frequency_units():
    assert sha256(INPUT.read_bytes()).hexdigest()==TRACE_SHA256
    f,db=digitize(2)
    saved=c.read(OUT/'spectrum.csv')
    np.testing.assert_allclose([float(x['Snu_Hz2_per_Hz']) for x in saved],f**2*10**(db/10))
    chi,var,rms=integrate()
    assert np.isclose(rms[-1]**2,var[:,1].sum())
    # Independent high-resolution trapezoid in the low band.
    g=np.geomspace(1.,LOW_HZ,25001)
    independent=np.trapezoid(g**2*interpolate(g,(f,db)),g)
    np.testing.assert_allclose(var[:CUTOFF,1].sum(),independent,rtol=3.e-6)
    assert 22.1<np.sqrt(independent)<22.2
    assert np.all(chi>=0)

def test_filter_and_no_double_count():
    h=freq_response(np.array([1.]),192)[:,0]
    # A static offset accumulates an extra 2*pi rad per second per Hz.
    np.testing.assert_allclose((h-h[0]).real,TAU*TIME*1.e-6,atol=1.e-13,rtol=0.)
    x=factors(integrate()[0])
    np.testing.assert_allclose(x['full'],unit(phase_filter()),rtol=0,atol=1.e-8)
    np.testing.assert_allclose(x['full'],x['low_only']*x['without_low'],atol=1.e-15,rtol=0.)
    np.testing.assert_allclose(x['full'],x['only_420']**2,atol=1.e-15,rtol=0.)
    np.testing.assert_allclose(x['ssb_both'],x['full']**2,atol=1.e-15,rtol=0.)
    np.testing.assert_allclose(x['without_420_low']**2,x['full']*x['without_low'],atol=1.e-15,rtol=0.)

def test_frequency_runs():
    rows=c.read(OUT/'summary.csv')
    old={r['key']:r for r in c.read(DEST/'summary.csv')}
    allcurves=c.read(OUT/'curves.csv')
    assert len(rows)==len(TEMPS)*len(SITES)==len(old)
    for row in rows:
        key=row['key']
        curves=[d for d in allcurves if d['key']==key]
        assert len(curves)==len(TIME)
        for k in ('no_spectrum','without_low','full','conditional','without_420_low','ssb_both'):
            x=np.array([float(r[k]) for r in curves])
            assert abs(crossing(x)-float(row[k+'_us']))<1.e-9
        assert abs(float(row['full_us'])-float(old[key]['raw_us']))<1.e-8
        assert 0<float(row['without_420_low_minus_full_ps'])<float(row['without_low_minus_full_ps'])<2
        assert 0.<float(row['no_spectrum_minus_full_ps'])<6.
        assert 0.03<float(row['low_only_loss_at_1p2us_ppm'])<.032
    with Image.open(OUT/'Ramsey_frequency.png') as im:
        assert im.width>2000 and im.height>1500
        im.verify()
