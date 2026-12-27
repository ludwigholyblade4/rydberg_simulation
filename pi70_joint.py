"""Static spectrum ranking. A single-line constant-drive envelope is NOT a CZ error."""
from pi70_mixing import OUT, RAW, PRIOR, ROOT, np, F, B, pi, JOBS, read, save, stem, Path, json
import csv
from math import pi as PI

T=next(float(q['duration_ns']) for q in read(ROOT/'cz108_70S/design.csv') if q['name']=='edge60')/1000
ZEROTOL=1e-4  # MHz. Used only to identify previously refined roots.
def metrics(delta,weight,frequency=F,duration=T):
    # frequency and the two-level Rabi frequency g are in cycles/us. The
    # Hamiltonian in MHz has off-diagonal elements g/2. Use a dimensionless
    # isolated-line amplitude bound for a fixed carrier over [0,duration].
    g=frequency*np.sqrt(2*weight)
    d=np.abs(delta)
    ratio=np.divide(g,d,out=np.full_like(g,np.inf),where=d>0)
    ratio[g==0]=0
    max_osc=np.divide(g,np.hypot(d,g),out=np.zeros_like(g),where=g>0)
    pulse_area=PI*g*duration
    env=np.minimum(max_osc,pulse_area)
    tpi=np.divide(.5,g,out=np.full_like(g,np.inf),where=g>0)
    return g,ratio,tpi,env

def get_native(tag,r):
    path=Path(str(stem(tag,r))+'.npz')
    with np.load(path,allow_pickle=False) as z:
        assert z['tag']==tag and abs(float(z['r'])-r)<1.e-10
        assert abs(float(z['frequency'])-F)<1.e-10 and abs(float(z['magnetic_field'])-B)<1.e-10
        assert str(z['version'])==str(pi.__version__)
        return {k:z[k] for k in z.files}

def analyse(tag,r,z,refroot,*,duration=T):
    e,w,bare=z['delta'],z['w'],z['bare']
    g,ratio,tpi,env=metrics(e,w,duration=duration)
    j=int(np.argmin(abs(e)))
    m=int(np.argmax(w))
    p=int(np.argmax(env))
    band=abs(e)<F
    if refroot:
        assert abs(e[j])<ZEROTOL
        assert np.isclose(w[j],float(refroot['weight']),atol=1.e-12,rtol=.0001)
    # A zero has no meaningful perturbative B or dispersive shift.
    far=not refroot and np.all(abs(e)>ZEROTOL) and np.max(ratio)<.1
    beff=1/np.linalg.norm(np.sqrt(w)/e) if far else None
    shift=-np.sum(g*g/(4*e)) if far else None
    rows=[]
    for rank,h in enumerate(np.argsort(-env),1):
        key=dict(model=tag,R_um=r,rank=rank,index=int(h),delta_MHz=e[h],rr_weight=w[h],
                 coupling_MHz=g[h],g_over_delta_abs=ratio[h] if not (refroot and h==j) else None,
                 pi_time_us=tpi[h],amplitude_envelope=env[h],rr_amplitude=z['amp'][h],
                 bare_rr_weight=bare[h],is_closest=h==j,is_main=h==m)
        rows.append(key)
    within=band&(w>0)
    q=int(np.argmax(np.where(within,w,-1))) if np.any(within) else None
    summary=dict(model=tag,R_um=r,n=len(e),refined_zero=bool(refroot),sum_w=w.sum(),
        main_MHz=e[m],main_w=w[m],main_g_MHz=g[m],closest_MHz=e[j],closest_w=w[j],
        closest_g_MHz=g[j],closest_tpi_us=tpi[j],closest_envelope=env[j],
        top_MHz=e[p],top_w=w[p],top_g_MHz=g[p],top_envelope=env[p],
        top_g_over_delta=ratio[p] if not (refroot and p==j) else None,
        in1_count=int(band.sum()),in1_w=w[band].sum(),in1_collective_MHz=np.linalg.norm(g[band]),
        strongest_in1_MHz=e[q] if q is not None else None,strongest_in1_g_MHz=g[q] if q is not None else None,
        B_eff_MHz=beff,perturbative_shift_kHz=1000*shift if far else None,
        all_line_rms_ratio=np.linalg.norm(ratio) if far else None,
        target_bare_weight=float(z['target_bare_overlap']),max_bare_w_change=max(abs(bare-w)))
    return rows,summary

def summarize():
    root={(r['model'],round(float(r['R_um']),9)):r for r in read(PRIOR/'roots.csv')}
    previous={(r['model'],round(float(r['R_um']),9)):r for r in read(PRIOR/'points.csv')}
    summaries=[]
    notes=[]
    shortlist=[]
    allrows=[]
    comparisons=[]
    for tag,distances in JOBS.items():
        for r in sorted(distances):
            key=tag,round(r,9)
            z=get_native(tag,r)
            rows,q=analyse(tag,r,z,root.get(key))
            summaries.append(q)
            allrows.extend(rows)
            shortlist.extend(row for row in rows if row['rank']<=5 or row['is_closest'] or row['is_main']
                             or (abs(row['delta_MHz'])<F and row['rr_weight']>1.e-12))
            notes.extend(read(Path(str(stem(tag,r))+'_components.csv')))
            if key in previous:
                prev=previous[key]
                comparisons.append(dict(model=tag,R_um=r,**{f'{k}_abs_difference':abs(float(prev[old])-q[k])
                    for k,old in [('main_MHz','main_MHz'),('main_w','main_w'),('closest_MHz','nearest_MHz'),
                                  ('closest_w','nearest_w'),('B_eff_MHz','B_eff_MHz')]}))
    save(OUT/'summary.csv',summaries)
    save(OUT/'priority.csv',shortlist)
    save(OUT/'all_levels.csv',allrows)
    save(OUT/'components.csv',notes)
    save(OUT/'comparison.csv',comparisons)
    (OUT/'settings.json').write_text(json.dumps(dict(pairinteraction=pi.__version__,omega_over_2pi_MHz=F,
        field_G=B,theta_deg=0,reference_time_us=T,source='cz108_70S/design.csv: edge60',
        reference_state='product of two isolated field-dressed 70S1/2 +1/2 states',
        projection_M=1,detuning_definition='(E_alpha - 2 E_r)/h, carrier on isolated atom resonance',
        models={k:json.loads((PRIOR/'settings.json').read_text())['models'][k] for k in JOBS},
        job_um=JOBS,perturbative_max_ratio=.1),indent=2),encoding='utf-8')
    print(len(summaries),'spectra;',len(allrows),'lines;',len(comparisons),'comparisons')
if __name__=='__main__':summarize()
