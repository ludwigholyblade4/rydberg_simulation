from thermal_25 import TRAP, D, C, np, DEST, OUT, K, read, offsets, parameters, AT_2
from thermal_25_gate import NEW, controls, CONFIG, json, N, coherent
from thermal_gate import model
from thermal_scan import nonmotional
from scipy.constants import hbar


def test_center_and_geometry():
    assert D==2.5 and C==28800.
    assert abs(NEW.blockade-117.9648)<1e-9
    assert TRAP.wavelength==.850
    x=np.zeros((6,3))
    y=np.zeros_like(x)
    y[2,1]=.75
    y[5,2]=.1
    r,planar=offsets(x,y,.2)
    np.testing.assert_allclose(planar,D)
    np.testing.assert_allclose(r**2,[D*D,D*D+.75**2,D*D+.02**2])
    np.testing.assert_allclose(K*x[4],K*y[4])
    assert 375<TRAP.widths(5.)[2]*1e3<380


def test_recalibration():
    p,z,t,cost=controls()
    r=coherent(NEW,p,N)
    assert abs(z-r['z_rad'])<1e-9 and abs(t-r['duration_ns']*.001)<1e-9
    assert r['fidelity']>.99999
    assert abs(parameters('fixed')[0](D)[0]-model()(D)[0])<1e-12
    assert parameters('calibrated')[0](D)[0]>parameters('fixed')[0](D)[0]
    assert json.loads((OUT/'gate_config.json').read_text())['site_um']==2.


def test_recalculated_outputs():
    rows=read(DEST/'temperature.csv')
    assert len(rows)>=36
    old={float(r['temp_uK']):r for r in read(OUT/'temperature.csv')}
    for row in rows:
        q=lambda key:float(row[key])
        assert abs(q('radial_uK')-q('axial_uK'))<1e-12
        assert q('Rmean_um')>D and q('R95_um')>q('R50_um')
        loss=sum(q(k) for k in ('doppler_ppm','xy_ppm','axial_R_ppm','release_ppm'))
        assert abs(q('frozen_pct')-1e-4*loss-q('CZ_pct'))<1e-8
        assert q('CZ_pct')<=q('F_given_retrap_pct')+1e-9
        if q('radial_uK') in old and q('radial_uK')<=10:
            assert abs(q('T2_IRon_us')-float(old[q('radial_uK')]['T2_IRon_us']))<.001
        if q('radial_uK')==5:
            assert q('F_ignore_z_in_R_pct')>q('CZ_pct')
            assert 2.55<q('Rmean_um')<2.565
            assert 5.84<q('T2_IRon_us')<5.86


def test_time_and_interpolation():
    for row in read(DEST/'motion.csv'):
        if float(row['r_mid_um'])<=2.7:
            assert abs(float(row['change_at_30mm_s_ppm']))<1.
    for row in read(DEST/'validation.csv'):
        if float(row['r_um'])<=2.7:
            assert abs(float(row['lookup_ppm']))<1.
    for row in read(DEST/'quadrature.csv'):
        if float(row['temperature_uK'])<=5:
            assert abs(float(row['difference_ppm']))<10.
