"""Joint static screening and 10 microkelvin 3D geometry of 53S, R || B."""
from pi53 import *
from pi53_checkpoints import checkpoints
from pi70_thermal import widths,cdf
from pi70_resonances import probability
from scipy.optimize import brentq

def thermal():
    sx,sy,sz=widths(config=CFG,time_us=T/2)
    assert sx==sy
    out=[]
    for d in sorted(SITES+[3.4,3.7]):
        def prob(r):return cdf(r,d,sx=sx,sz=sz)
        quantiles=[brentq(lambda r:prob(r)-p,.5,6.) for p in (.01,.05,.50,.95,.99)]
        out.append(dict(d_um=d,sigma_x_um=sx,sigma_z_um=sz,p01=quantiles[0],p05=quantiles[1],
                    p50=quantiles[2],p95=quantiles[3],p99=quantiles[4],Pr_below_1p8=prob(1.8),
                    Pr_below_1p5=prob(1.5),Pr_above_3=1-prob(3.),Pr_below_1p32=prob(1.32)))
    save(OUT/'thermal.csv',out)
    return out

def roots_for(tag):
    return read(OUT/(tag+'_roots.csv'))

def process():
    summaries=[]
    lines=[]
    comp=[]
    shortlist=[]
    events=[]
    checks=[]
    for tag,sites in JOBS.items():
        current=roots_for(tag)
        events.extend(current)
        roots={float(row['R_um']):row for row in current}
        counts={}
        for r in sorted(sites+checkpoints(tag)):
            z=read_native(tag,r)
            d,w=z['delta'],z['w']
            g=F*np.sqrt(2*w)
            atroot=roots.get(r)
            rows,q=analyse(tag,r,z,atroot,duration=T)
            j=abs(d).argmin()
            q['g_over_delta_max']=None if atroot else max(g/abs(d))
            # The spectral scale is defined independently of the small-mixing
            # approximation. Keep the perturbative shift blank when unreliable.
            q['B_spectral_MHz']=None if atroot else 1/np.linalg.norm(np.sqrt(w)/d)
            q['main_share_in_inverse_B2']=None if atroot else (
                (w[w.argmax()]/d[w.argmax()]**2)/np.sum(w/d**2))
            q['in10_weight']=w[abs(d)<10*F].sum()
            q['in1_g_max_MHz']=max(g[abs(d)<F],default=0.)
            q['n_negative']=int(sum(d<0))
            q['closest_rank']=next(rec['rank'] for rec in rows if rec['is_closest'])
            q['num_1x']=int((abs(d)<F).sum())
            q['largest_ratio_is_main']=None if atroot else bool(np.argmax(g/abs(d))==w.argmax())
            if atroot:
                atroot.update(native_delta_MHz=d[j],native_w=w[j])
            else:counts[r]=q['n_negative']
            summaries.append(q)
            comp.extend(read(Path(str(stem(tag,r))+'_components.csv')))
            lines.extend(rows)
            shortlist.extend(rec for rec in rows if rec['rank']<=5 or rec['is_closest'] or rec['is_main']
                             or (abs(rec['delta_MHz'])<F and rec['rr_weight']>1.e-12))
        points=sorted(r for r in counts if 1.33<=r<=3.54)
        for a,b in zip(points,points[1:]):
            found=[q for r,q in roots.items() if a<r<b]
            expected=int(sum(-np.sign(float(q['slope_MHz_per_um'])) for q in found))
            checks.append(dict(model=tag,lo_um=a,hi_um=b,n_crossings=len(found),signed_change=expected,
                               inertia_change=counts[b]-counts[a],agrees=expected==counts[b]-counts[a]))
    for q in events:
        q.setdefault('native_delta_MHz','')
        q.setdefault('native_w','')
        q['pi_time_over_53S_gate']=float(q['pi_time_us'])/T
    sx,_,sz=widths(config=CFG,time_us=T/2)
    centers=np.array([float(q['R_um']) for q in events])
    half=np.array([float(q['halfwidth_nm']) for q in events])/1000
    for dist in (1.8,2.,2.1,2.2,2.5,3.):
        chances=probability(centers,half,dist,sx=sx,sz=sz)
        assert np.max(abs(chances-probability(centers,half,dist,160,sx=sx,sz=sz)))<1.e-13
        for q,p in zip(events,chances):q['geometry_at_'+str(dist)+'um']=p
    save(OUT/'summary.csv',summaries)
    save(OUT/'priority.csv',shortlist)
    save(OUT/'components.csv',comp)
    save(OUT/'all_levels.csv',lines)
    save(OUT/'roots.csv',events)
    save(OUT/'inertia_checks.csv',checks)
    (OUT/'settings.json').write_text(json.dumps(dict(n=53,species='Rb',l=0,j=.5,mj=.5,
        pairinteraction=pi.__version__,field_G=B,angle_deg=0,M=1,frequency_MHz=F,
        models={k:MODELS[k] for k in JOBS},columns=['dn','lmax','energy_halfwidth_GHz','interaction_order'],
        duration_us=T,reference='cz108/design.csv edge60',source='cz108/config.json',
        nominal_points=JOBS,root_search_um=[1.32,3.55],trap=CFG['trap'],
        T_radial_uK=CFG['T_radial_uK'],T_axial_uK=CFG['T_axial_uK']),indent=2),encoding='utf8')
    print(len(summaries),'spectra',len(lines),'levels',len(checks),'checks',sum(not c['agrees'] for c in checks),'mismatches')
    print('root records',len(events),'direct checks',sum(q['native_w']!='' for q in events))
if __name__=='__main__':
    thermal()
    process()
