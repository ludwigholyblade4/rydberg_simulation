"""Three isothermal CZ budgets. All technical detuning noise enters through Ramsey.
Frequencies in MHz, times in us, lengths in um. Uses the existing scanned channels.
"""
from cz53_lab_results import (np,c,OUT,Response,TRAPS,DARK,KB_EFF,TR,D,SIG,STAGES,
    load,sample,gaussian,contract,score,event,readv,GRID,json,normals)
from thermal_scan import M,KB
from scipy.stats import qmc
from scipy.special import ndtri

DEST=OUT/'ramsey'
TEMPS=(20,10,5)
NAMES=('TO','edge60','thermal60')
RAMSEY=(1.03,1.39)
REF=STAGES['transfer']
SEED=81401

def doppler(temps):
    return np.array([KB_EFF*t.widths(T)[3] for t,T in zip(TRAPS,temps)])

def infer(T2,temps=REF):
    # Lifetime is explicit in the dissipative channel. Remove its contribution
    # and the single-site Doppler variance once, at the reference measurement.
    total_var=(1-T2/(2*TR))/(2*np.pi**2*T2**2)
    independent=np.mean(doppler(temps)**2)
    if independent>=total_var: raise ValueError('Ramsey variance below the Doppler variance')
    return np.sqrt(total_var-independent)

def escape_angles(trap,w,T,times,power,seed):
    """Single-atom probabilities for the two release times.

    Integrate the azimuth between initial radial position and velocity exactly;
    broaden the four remaining coordinates to sample rare escapes at 5 uK.
    The numerator is P(bound before and unbound after). Normalization uses
    P(bound before), also estimated here by sampling its complement.
    """
    scale=np.clip(np.sqrt(trap.u/(6*T)),1.15,3.5)
    g=qmc.Sobol(4,scramble=True,seed=seed).random_base2(power).T
    r2,v2=-2*np.log1p(-g[:2])
    z0,vz0=ndtri(g[2:])
    weight=scale**6*np.exp(-.5*(scale**2-1)*(r2+v2+z0**2+vz0**2))
    r,v=np.sqrt(r2)*scale*w[0],np.sqrt(v2)*scale*w[3]
    z,vz=z0*scale*w[2],vz0*scale*w[5]
    kinetic=.5*M/KB*(v*v+vz*vz)
    def limit2(t):
        factor=1+((z+t*vz)/trap.zr)**2
        return .5*trap.waist**2*factor*np.log(trap.u/(factor*kinetic))
    start=limit2(0)>r*r
    survival=1-weight[~start].sum()/r.size
    lost=[]
    for t in times:
        threshold=(limit2(t)-r*r-(v*t)**2)/(2*r*v*t)
        prob=np.arccos(np.clip(threshold,-1,1))/np.pi
        lost.append(np.mean(weight*start*prob)/survival)
    return np.array(lost)

def draws(T,responses,power,reps):
    # Identical temperatures on both sites and all three trap axes.
    w=[t.widths(T) for t in TRAPS]
    ts=sorted(set(load(n)[0].duration for n in NAMES))
    accum={t:[] for t in ts}
    for rep in range(reps):
        single=np.stack([escape_angles(trap,width,T,[t+sum(dark) for t in ts],
                        power-1,SEED+3000*(j+1)+rep)
                        for j,(trap,width,dark) in enumerate(zip(TRAPS,w,DARK))])
        for i,(m,xy,st) in enumerate(sample(w,ts,SEED+rep,power,TRAPS)):
            accum[ts[i]].append((m,xy,st,single[:,i]))
    for name in NAMES:
        t=load(name)[0].duration
        m,xy,st,single=map(np.asarray,zip(*accum[t]))
        n,k,la,lb,outside,r,r2,tail=st.sum(axis=0)
        assert outside/k<3e-6
        slm,aod=single.mean(axis=0)
        loss=slm+(1-slm)*aod
        sampled_loss=1-k/n
        geo=dict(T_uK=T,name=name,SLM_radial_uK=T,AOD_radial_uK=T,SLM_axial_uK=T,AOD_axial_uK=T,
                 Doppler_SLM_kHz=1e3*KB_EFF*w[0][3],Doppler_AOD_kHz=1e3*KB_EFF*w[1][3],
                 sz_SLM_um=w[0][2],sz_AOD_um=w[1][2],mean_um=r/k,sd_um=np.sqrt(r2/k-(r/k)**2),
                 Pr_over_3=tail/k,SLM_escape_ppm=slm*1e6,AOD_escape_ppm=aod*1e6,
                 pair_escape_ppm=loss*1e6,raw_pair_escape_ppm=sampled_loss*1e6,
                 bound_pair_fraction=n/(2**power*reps),outside_pairs=outside,
                 qmc_reps=reps,draws_per_rep=2**power)
        escape=1-np.prod(1-single,axis=1)
        def se(sigma):
            vals=[(1-l)*contract(gaussian(x,sigma),responses[name].coeff)[0]/count+l*1e6
                   for x,count,l in zip(m,st[:,1],escape)]
            return float(np.std(vals,ddof=1)/np.sqrt(reps))
        yield name,m.sum(axis=0)/k,xy.sum(axis=0)/k,loss,geo,se

def generate(power=18,reps=24):
    DEST.mkdir(exist_ok=True)
    responses={n:Response(n,DEST) for n in NAMES}
    previous={n:Response(n) for n in NAMES}
    controls={r['name']:r for r in c.read(OUT/'calibrated_controls.csv')}
    summary,budget,pauli,types,geometries,variants=[],[],[],[],[],[]
    for T in TEMPS:
        for name,m,xy,loss,geo,se in draws(T,responses,power,reps):
            response=responses[name]
            coeff=response.coeff
            # Only the technical-noise-free channels are used from this file.
            quiet={v['source']:readv(v) for v in c.read(OUT/f'{name}_noise.csv')
                   if v['source'] in ('control','e_only','both')}
            assert np.allclose(quiet['both'],response.quiet(D),atol=1.e-5)
            radial=xy@coeff[:,0]
            xyz=m[:,0]@coeff[:,0]
            motion=contract(m,coeff)
            geometries.append(geo)
            for T2 in RAMSEY:
                sigma=infer(T2)
                dist=gaussian(m,sigma)
                v=contract(dist,coeff)
                src=dict(control=quiet['control'],intermediate=quiet['e_only']-quiet['control'],
                         rydberg=quiet['both']-quiet['e_only'],xy=radial-quiet['both'],
                         axial=xyz-radial,doppler=motion-xyz,ramsey=v-motion)
                np.testing.assert_allclose(sum(src.values()),v,atol=1e-6)
                case=dict(T_uK=T,name=name,T2_reference_us=T2)
                b=score(case,loss,v)
                ctl=controls[name]
                summary.append(dict(**b,sigma_common_kHz=sigma*1000,duration_ns=ctl['duration_ns'],
                     virtual_z_rad=ctl['virtual_z_rad'],qmc_SE_ppm=se(sigma),
                     original_grid_delta_ppm=contract(dist,previous[name].coeff)[0]-v[0],
                     half_grid_delta_ppm=np.sum(dist*response.coarse)-v[0]))
                final=(1-loss)*v
                pp=[1e6*(1-loss)-sum(final[1:]),*final[4:]]
                pauli.append(dict(**case,**dict(zip(c.LABELS,pp))))
                for key,vec in src.items():
                    budget.append(dict(**case,source=key,**event(vec)))
                budget.append(dict(**case,source='recapture',**event(-loss*v,loss*1e6)))
                for key,prob,err in [('loss','loss_ppm','loss_ppm'),('leakage','leakage_ppm','leakage_ppm'),
                                  ('Pauli','Pauli_probability_ppm','Pauli_Haar_ppm')]:
                    types.append(dict(**case,kind=key,prob_ppm=b[prob],error_ppm=b[err],share_pct=100*b[err]/b['error_ppm']))
                print(T,name,T2,'F',round(b['F_pct'],5),'internal',round(b['F_internal_pct'],5),
                      'loss ppm',round(loss*1e6,3),'QMC SE',round(summary[-1]['qmc_SE_ppm'],2),flush=True)
            # Alternative calibrations are saved separately, never added to the measured results.
            for ref,sig in [('sheet_common_149.33kHz',SIG)]+[
                (f'prepared_reference_{t}us',infer(t,STAGES['prepared'])) for t in RAMSEY]:
                res=score(dict(T_uK=T,name=name),loss,contract(gaussian(m,sig),coeff))
                variants.append(dict(scenario=ref,sigma_common_kHz=1e3*sig,**res))
    for tab,rows in [('summary',summary),('budget',budget),('pauli_ppm',pauli),('types',types),
                     ('geometry',geometries),('sensitivity',variants)]:
        c.save(DEST/(tab+'.csv'),rows)
    cfg=dict(temperatures_uK=TEMPS,reference_T2_us=RAMSEY,assumed_reference_uK=REF,
             reference_Doppler_kHz=(doppler(REF)*1e3).tolist(),
             sigma_common_kHz=[1000*infer(t) for t in RAMSEY],
             technical_noise='Ramsey only, no separate RIN, B jitter or phase PSD',
             field_G=10.8,Rabi_MHz=4.194,site_um=D,tau_r_us=TR,
             controls=[controls[k] for k in NAMES],n_repeats=reps,n_pairs_per_repeat=2**power)
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':generate()
