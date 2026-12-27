"""Assemble source and event budgets for the two principal controls."""
from cz108_noise import *

def waveform(name,n=1200):
    edge,p,z=params(name)
    s=setting(edge)
    t,u,env,chirp=wave(s,p,n)
    freq=single(s,env,chirp)[:,5,5]
    dt=t[1]
    mid=.5*(u[1:]+u[:-1])
    ac=freq-chirp
    phase=p.phase(mid)
    total=phase+TAU*dt*(np.cumsum(ac)-ac/2)
    rows=[dict(t_mid_ns=1e3*(t[j]+dt/2),dt_ns=1e3*dt,env=env[j],
              Omega_over_2pi_MHz=env[j]*s.f,u_rad=mid[j],cos_phase_rad=phase[j],
              chirp_MHz=chirp[j],compensation_MHz=ac[j],total_phase_rad=total[j],
              phase_rate_MHz=freq[j]) for j in range(n)]
    save(OUT/(name+'_waveform.csv'),rows)
    # Nominal coherent path, no jumps, equal mixture of four basis inputs.
    w=np.eye(49,dtype=complex)[:,[0,1,7,8]]
    pop=[]
    for j,mat in enumerate(pieces(s,p,n,full=False)):
        w=mat@w
        a=np.mean(abs(w)**2,axis=1).reshape(7,7)
        def any_at(indices):
            return a[indices,:].sum()+a[:,indices].sum()-a[np.ix_(indices,indices)].sum()
        loc=a.sum(axis=0)+a.sum(axis=1)
        pop.append(dict(t_ns=1e3*t[j+1],any_R=any_at([5,6]),any_6P=any_at([2,3,4]),
                         any_lower=any_at([6]),N_R=loc[5:].sum(),N_6P=loc[2:5].sum(),
                         outside=1-a[:2,:2].sum()))
    save(OUT/(name+'_path.csv'),pop)
    return dict(name=name,**pop[-1],R_ns=sum(q['N_R'] for q in pop)*dt*1e3,
        P_ns=sum(q['N_6P'] for q in pop)*dt*1e3,
        chirp_min_MHz=min(chirp),chirp_max_MHz=max(chirp))

def by_source(name):
    x=noise(name)
    quiet=curve(name,'quiet')
    v0=quiet(D)
    assert np.allclose(x['both'],v0,atol=1.e-5)
    xy=integrate(name,quiet,False)
    full=integrate(name,quiet)
    dv=d_increment(name)
    y=integrate(name,curve(name,'total'))
    a=dict(control=x['coherent'],intermediate=x['e_only']-x['coherent'],
           rydberg=x['both']-x['e_only'],xy=xy-v0,axial=full-xy,doppler=dv,
           ir_static=y-full-dv,field=x['field'],phase420=x['phase420'],phase1013=x['phase1013'])
    v=sum(a.values())
    assert np.max(abs(v-y-x['field']-x['phase420']-x['phase1013']))<1e-6
    return a

def event(v,esc=0.):
    p=packed(v)
    return dict(error_ppm=v[0]+esc,loss_ppm=p['loss']+esc,leakage_ppm=v[3],Pauli_Haar_ppm=p['Pauli_Haar'],
            BBR_ppm=v[1],residual_R_ppm=v[2],recapture_ppm=esc,
            Pauli_probability_ppm=p['Pauli'],Z_only_ppm=p['Z_only'],
            contains_XY_ppm=p['Pauli']-p['Z_only'])

def make():
    main,details,pauli,profiles,sensitivity,maps=[],[],[],[],[],[]
    for name in ([*NAMES,'initial20'] if LEVEL==53 else [*NAMES,'initial20','same60']):
        x=noise(name)
        a=by_source(name)
        v=sum(a.values())
        l=lost(name)
        final=(1-l)*v
        recapture=l*1.e6
        assert np.min(final[1:])>-1.e-5
        b=event(final,recapture)
        assert abs(b['error_ppm']-b['Pauli_Haar_ppm']-b['loss_ppm']-b['leakage_ppm'])<1.e-5
        main.append(dict(name=name,F_pct=100-b['error_ppm']/1.e4,**b))
        for key,vec in a.items():
            details.append(dict(name=name,source=key,**event(vec)))
        details.append(dict(name=name,source='recapture',**event(-l*v,recapture)))
        pauli.append(dict(name=name,**dict(zip(LABELS,[1.e6-sum(final[1:])-recapture,*final[4:]]))))
        profiles.append(waveform(name))
        for label,diff in [('requested',0.),('IR_1overf',x['irRIN']-x['ir']),
                ('add_example_blue_and_local',x['local']+x['blueRIN']),
                ('IR_1overf_add_example_blue_and_local',x['irRIN']-x['ir']+x['local']+x['blueRIN']),
                ('phase_SSB',x['phase420']+x['phase1013'])]:
            extra=event(final+(1-l)*diff,recapture)
            sensitivity.append(dict(name=name,setting=label,F_pct=100-extra['error_ppm']/1e4,
                                  **extra))
        r,pdf=distribution(name)
        fn=curve(name,'total')
        m=r>=3
        tail=simpson(pdf[m]*fn(r[m])[:,0],x=r[m])
        maps.append(dict(name=name,mean_um=simpson(r*pdf,x=r),sd_um=np.sqrt(simpson((r-simpson(r*pdf,x=r))**2*pdf,x=r)),
                  Pr_over_3=simpson(pdf[m],x=r[m]),tail_error_ppm=tail,
                  before_weak_ppm=integrate(name,fn)[0]))
    for key,rows in [('summary',main),('budget',details),('pauli_ppm',pauli),('profiles',profiles),
                     ('sensitivity',sensitivity),('geometry',maps)]:save(OUT/(key+'.csv'),rows)
    comp=[]
    for r in (read(OUT/'alternatives_noise.csv') if LEVEL==53 else []):
        name=r['name']
        if name=='initial20':continue
        q=curve(name,'quiet')
        s=noise('edge60')
        score=integrate(name,q)+symmetrical(readv(r))-q(D)+s['field']+s['phase420']+s['phase1013']
        comp.append(dict(name=name,F_pct=packed(score)['F_pct'],duration_ns=time(name)*1.e3))
    if comp: save(OUT/'alternatives.csv',comp)
    cfg=dict(principal_n=LEVEL,T_radial_uK=10,T_axial_uK=10,trap=vars(TRAP),drive_wavelength_nm=[420,1013],excitation_axis='y',
              site_um=D,axis='x',axis_tweezer='z',blockade_MHz=V,C_MHz_um6=C,B_G=B,B_RMS_mG=SIG_B*1e3,
              split_MHz=split(B),slope_MHz_G=slope(B),offset_from_8p5G_MHz=transition(B)-transition(8.5),
              sigmaD_kHz=SD*1e3,rabi_MHz=setting().f,delta_MHz=setting().delta,IR_power_rms=SIG_IR,
              IR_slope_MHz=20.,IR_dressing_MHz=20.-EXTRA,phase_image=2,phase_min_Hz=FB[0],phase_max_Hz=FB[-1],
              phase_rms_mrad=np.sqrt(weights(FB,BLUES[1]).sum())*1.e3,
              room_K=300,tau_room_us=TR,tau_rad_us=T0,BBR_fraction=BB,arc=ATOM['arc'],
              decay_to_other_ground=BR_LEAK[2],steps=N)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    for r in main: print(r['name'],r['F_pct'])
    print(comp)

if __name__=='__main__':make()
