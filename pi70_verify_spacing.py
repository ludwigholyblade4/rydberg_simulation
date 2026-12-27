"""Quick numerical and completeness checks of the saved spectra."""
from pi70_window import *
from pi70_plot_spacing import read
from pi70_thermal import cdf
from math import isclose

def verify():
    for degree in (3,5):
        powers=np.r_[0,3:degree+1]
        lo,hi=3.2,4.2
        for t in np.linspace(0,1,25):
            bb=np.array([comb(degree,i)*t**i*(1-t)**(degree-i) for i in range(degree+1)])
            np.testing.assert_allclose(bb@bernstein(powers,lo,hi),
                                      ((1-t)*D/hi+t*D/lo)**powers,atol=1e-13,rtol=0)
    rng=np.random.default_rng(47)
    for n in (7,31,62):
        x=rng.normal(size=(n,n))
        assert inertia(x+x.T)==np.sum(np.linalg.eigvalsh(x+x.T)<0)
    tags=TAGS+['QQ_n6l4','QQ_n7l3','QQ_n5l5','QQ_n5l4_30','DD_n5l5','DD_n5l6','DD_n5l7']
    data=[]
    for tag in tags:
        pts=read(tag+'_points')
        assert len(pts)==(14 if tag in TAGS else 8)
        for row in pts:
            assert float(row['check_MHz'])<1.e-5
            assert 0<=float(row['weight_1x'])<=float(row['weight_5x'])<=float(row['weight_10x'])<=1
            assert isclose(abs(float(row['nearest_MHz']))/F,float(row['nearest_over_Omega']))
            assert float(row['B_eff_MHz'])>=abs(float(row['nearest_MHz']))-1.e-6
            data.append(row)
    for tag in ('DD','QQ_n4l4','QQ_n5l4','QQ_n5l4_30','QQ_n5l5','DD_n5l7'):
        parts=read(tag+'_proof')
        start=float(parts[0]['R_lo_um'])
        for q in parts:
            assert q['certified']=='True' and float(q['gap_MHz'])>10*F
            assert abs(float(q['R_lo_um'])-start)<1e-9
            start=float(q['R_hi_um'])
        assert abs(start-4.2)<1e-9
        for pt in (r for r in data if r['model']==tag):
            if float(parts[0]['R_lo_um'])<=float(pt['R_um'])<=4.2:
                assert float(pt['nearest_over_Omega'])>10
    selected=[]
    for tag in ('DD','QQ_n4l4','QQ_n5l4','QQ_n5l4_30','QQ_n5l5','DD_n5l5','DD_n5l6','DD_n5l7'):
        roots=read(tag+'_roots')
        for q in roots:
            assert abs(float(q.get('detuning_MHz',0)))<1.e-4 and float(q.get('residual_MHz',0))<1.e-4
            assert isclose(float(q['Omega_sym_MHz']),F*np.sqrt(2*float(q['weight'])),rel_tol=1.e-8)
            selected.append({k:q[k] for k in ('model','R_um','weight','Omega_sym_MHz','slope_MHz_per_um','halfwidth_nm')})
    q=read('direct_root')[0]
    assert abs(float(q['detuning_MHz']))<1.e-4
    assert isclose(float(q['weight']),float(read('QQ_n5l5_roots')[0]['weight']),rel_tol=1.e-5)
    for row in read('thermal'):
        assert abs(cdf(float(row['p99']),float(row['d_um']))-.99)<1.e-8
        assert abs(float(row['p_3p5_to_4p2'])+float(row['p_below_3.5'])+float(row['p_above_hi'])-1)<1.e-8
    for tag in ('QQ_n5l5','DD_n5l7'):
        direct=read(tag+'_direct')
        assert len(direct)==2 and float(direct[0]['R_um'])==3.7
        assert float(direct[0]['nearest_over_Omega'])>10
        assert float(direct[1]['R_um'])==2.5 and float(direct[1]['main_w'])<.25
        for row in direct:
            row.update(n_negative='',check_MHz='')
            data.append(row)
    for row in read('thesis'):
        if float(row['field_G'])==B:
            for ref in read('DD_points'):
                if float(row['R_um'])==float(ref['R_um']):
                    for key in ('main_MHz','main_w','nearest_MHz','B_eff_MHz'):
                        assert abs(float(row[key])-float(ref[key]))<1.e-4
    save('points.csv',data)
    save('roots.csv',sorted(selected,key=lambda r:float(r['R_um'])))
    (OUT/'settings.json').write_text(json.dumps(dict(pairinteraction=pi.__version__,B_G=B,F_MHz=F,
        n=70,j=.5,m_j=.5,theta_deg=0,models={k:options[k] for k in tags},
        columns=['delta_n','l_max','absolute_window_GHz','interaction_order'],
        trap=CFG['trap'],T_radial_uK=CFG['T_radial_uK'],T_axial_uK=CFG['T_axial_uK']),indent=2),encoding='utf-8')
    print('Verified',len(tags),'models,',len(data),'spectra and',len(selected),'root records. Counts are not exhaustive.')
if __name__=='__main__':verify()
