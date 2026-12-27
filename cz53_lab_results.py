"""Average the channel over the two independent thermal states and laser noise."""
from cz53_lab import *
from cz108_average import SWAP
from math import comb
from thermal_scan import normals
TRAPS=(Trap(1.,.850,4.66),Trap(1.,.852,2.30))
DARK=((.134,.262),(.309,.825))
STAGES={'transfer':(11.2,14.3),'prepared':(24.1,24.1)}
AXIAL=10.
SLOPE_B=(bf.transition(B+.001,0.)-bf.transition(B-.001,0.))/.002
PHASE=c.weights(c.FB,c.BLUES[1])
# Each row is a coefficient of C^j D^k, scaled by CSTEP, DSTEP.
POWERS=[(j,0) for j in range(7)]+[(j,k) for k in [1,2] for j in range(3)]
GRID=np.arange(7501)*.001
MID=np.maximum(GRID,.70)
def inverse(nodes,first):
    return np.linalg.inv(np.array(nodes,dtype=float)[:,None]**np.arange(first,len(nodes)+first))
class Response:
    def __init__(self,name,directory=OUT):
        with np.load(directory/f'{name}_response.npz') as data:
            r,q,x,v=[data[s] for s in ['r','q','x','v']]
            assert np.array_equal(data['nodes'],NODES)
        self.quiet=CubicSpline(r,q)
        base=self.quiet(x)
        def contract(m,a):
            return np.einsum('ij,rjk->rik',m,a)
        common=contract(inverse([-3,-2,-1,1,2,3],1),v[:,:6]-base[:,None,:])
        plus=v[:,6:]
        minus=plus[:,:,SWAP]
        mid=np.stack((v[:,2],base,v[:,3]),axis=1)
        d1=contract(inverse([-1,0,1],0),.5*(plus-minus))
        d2=contract(inverse([-1,0,1],0),.5*(plus+minus)-mid)
        self.det=CubicSpline(x,np.concatenate([common,d1,d2],axis=1))
        self.coeff=np.concatenate((self.quiet(MID)[:,None,:],self.det(MID)),axis=1)
        # Repeat the integrated error with every other distance removed.
        def halfgrid(f):
            rs=np.unique(np.r_[f.x[::2],D,f.x[-1]])
            return CubicSpline(rs,f(rs)[...,0])(MID)
        self.coarse=np.column_stack((halfgrid(self.quiet),halfgrid(self.det)))
    def evaluate(self,r,common,diff):
        m=np.array([(common/CSTEP)**j*(diff/DSTEP)**k for j,k in POWERS[1:]])
        return self.quiet(r)+m@self.det(r)
    def check(self,name):
        rows=[]
        for v in c.read(OUT/f'{name}_spots.csv'):
            r,b,d=[float(v[k]) for k in ('r','common','diff')]
            ref=readv(v)[0]
            val=self.evaluate(r,b,d)[0]
            rows.append(dict(name=name,r_um=r,common_MHz=b,diff_MHz=d,
                             exact_ppm=ref,interpolated_ppm=val,delta_ppm=val-ref))
        return rows

def gaussian(m,sigma):
    # Marginalize over the shared Gaussian shift analytically, conditional on
    # each distance, preserving the correlation between velocity and separation.
    out=m.copy()
    var=(sigma/CSTEP)**2
    for i,(j,k) in enumerate(POWERS):
        for a in range(1,j//2+1):
            out[:,i]+=comb(j,2*a)*[1,1,3,15][a]*var**a*m[:,POWERS.index((j-2*a,k))]
    return out

def widths(trap,t):
    w=trap.widths(t)
    w[[2,5]]=trap.widths(AXIAL)[[2,5]]
    return w

def ramsey_sigma(T,sd):
    fast=2*np.sum(PHASE*(1-np.cos(TAU*c.FB*T*1e-6)))
    other=np.mean(sd**2)+(20*RIN)**2+(B_RMS*SLOPE_B)**2
    # 1/e Gaussian envelope. No additional T2 Lindblad term.
    return np.sqrt((1.-T/(2*TR)-fast)/(2*np.pi**2*T*T)-other)

def indices(x):
    return np.rint(x*1000).astype(int).clip(0,len(GRID)-1)
def sample(w,ts,seed,power,traps):
    g=normals(power,seed)
    a,b=[part*wi[:,None] for part,wi in zip(np.split(g,2),w)]
    loaded=(traps[0].energy(a,0.)<0)&(traps[1].energy(b,0.)<0)
    n=loaded.sum()
    for t in ts:
        keep1=traps[0].energy(a,sum(DARK[0])+t)<0
        keep2=traps[1].energy(b,sum(DARK[1])+t)<0
        ok=loaded&keep1&keep2
        v=b[:3]+(DARK[1][0]+t/2)*b[3:]-a[:3]-(DARK[0][0]+t/2)*a[3:]
        v[0]+=D
        rxy=np.hypot(v[0],v[1])[ok]
        rr=np.hypot(rxy,v[2,ok])
        u=KB_EFF*(a[3,ok]+b[3,ok])/(2*CSTEP)
        y=KB_EFF*(a[3,ok]-b[3,ok])/(2*DSTEP)
        idx=indices(rr)
        def hist(val):
            return np.bincount(idx,weights=val,minlength=len(GRID))
        moments=np.stack([hist(u**j*y**k) for j,k in POWERS],axis=1)
        xy=np.bincount(indices(rxy),minlength=len(GRID))
        stats=np.array([n,len(rr),(loaded&~keep1).sum(),(loaded&~keep2).sum(),
                       np.sum((rr<.7)|(rr>7.5)),rr.sum(),rr@rr,np.sum(rr>=3.)])
        yield moments,xy,stats

def contract(moment,coef):
    return np.einsum('ij,ijk->k',moment,coef)
def geometry(stage,responses,power=18,reps=24,traps=TRAPS):
    w=[widths(s,t) for s,t in zip(traps,STAGES[stage])]
    sd=np.array([x[3]*KB_EFF for x in w])
    names=list(responses)
    ts=[load(name)[0].duration for name in names]
    accum={name:[] for name in names}
    for rep in range(reps):
        unique=list(dict.fromkeys(ts))
        draws=dict(zip(unique,sample(w,unique,81401+rep,power,traps)))
        for name,t in zip(names,ts):
            m,xy,stats=draws[t]
            keep=stats[1]/stats[0]
            v=contract(gaussian(m,SIG),responses[name].coeff)/stats[1]
            accum[name].append((m,xy,stats,(1-keep)*1e6+keep*v[0]))
    for name in names:
        m,xy,st,errors=map(np.array,zip(*accum[name]))
        n,k,la,lb,outside,r,r2,tail=st.sum(axis=0)
        assert outside/k<2e-6
        geom=dict(name=name,stage=stage,SLM_uK=STAGES[stage][0],AOD_uK=STAGES[stage][1],
            axial_uK=AXIAL,sd1_kHz=sd[0]*1e3,sd2_kHz=sd[1]*1e3,
            sz1_um=w[0][2],sz2_um=w[1][2],mean_um=r/k,sd_um=np.sqrt(r2/k-(r/k)**2),
            Pr_over_3=tail/k,SLM_escape_ppm=la/n*1e6,AOD_escape_ppm=lb/n*1e6,
            pair_escape_ppm=(1-k/n)*1e6,initial_bound_fraction=n/(2**power*reps),
            out_of_grid_pairs=outside,qmc_repeats=reps,draws_per_repeat=2**power,
            qmc_SE_ppm=np.std(errors,ddof=1)/np.sqrt(reps))
        yield name,m.sum(axis=0)/k,xy.sum(axis=0)/k,geom,sd

def waveform(name):
    p,z,n=load(name)
    s=setup()
    count=round(p.duration/SAMPLE)
    t,u,a,chirp=e.wave(s,p,count)
    mid=(u[1:]+u[:-1])/2
    tm=(t[1:]+t[:-1])/2
    base=p.amp*np.cos(p.ratio*mid-p.phi0)+TAU*p.bias*tm
    ac=SHIFT_I-SHIFT_B*a*a
    phase=base+TAU*t[1]*(np.cumsum(ac)-ac/2)
    c.save(OUT/f'{name}_waveform.csv',[dict(t_mid_ns=tm[j]*1e3,dt_ns=t[1]*1e3,
          env=a[j],power=a[j]**2,Omega_over_2pi_MHz=a[j]*s.f,u_rad=mid[j],
          drive_phase_rad=base[j],chirp_MHz=chirp[j],compensation_MHz=ac[j],
          total_phase_rad=phase[j],phase_rate_MHz=chirp[j]+ac[j]) for j in range(count)])
    # A denser midpoint step resolves off-resonant 6P dynamics.
    w=np.eye(49,dtype=complex)[:,[0,1,7,8]]
    path=[]
    for j,op in enumerate(e.pieces(s,p,2*n,full=False)):
        w=op@w
        pr=(abs(w)**2).mean(axis=1).reshape(7,7)
        loc=pr.sum(axis=0)+pr.sum(axis=1)
        path.append(dict(t_ns=(j+1)*p.duration*1000/(2*n),
              N_R=loc[5:].sum(),N_6P=loc[2:5].sum(),P_rr=pr[5:,5:].sum(),N_minus=loc[6],
              outside=1-pr[:2,:2].sum()))
    c.save(OUT/f'{name}_path.csv',path)
    sub=e.columns(s,p,1920)[[0,1,7,8]]
    fcoh=(np.linalg.norm(sub)**2+abs(e.target(z).conj()@np.diag(sub))**2)/20
    return dict(name=name,duration_ns=p.duration*1000,AWG_samples=count,
                virtual_z_rad=-z,amp_rad=p.amp,k=p.ratio,phi0_rad=p.phi0,bias_MHz=p.bias,
                R_ns=np.mean([i['N_R'] for i in path])*p.duration*1000,
                P_ns=np.mean([i['N_6P'] for i in path])*p.duration*1000,
                coherent_ppm=(1.-fcoh)*1e6)

def score(case,l,v):
    b=event((1-l)*v,1e6*l)
    assert abs(b['error_ppm']-b['loss_ppm']-b['leakage_ppm']-b['Pauli_Haar_ppm'])<1.e-4
    assert min(v[1:])>=-1e-5
    return dict(**case,F_pct=100.-b['error_ppm']/1e4,F_internal_pct=100.-v[0]/1e4,**b)

def results(names=None,power=18,reps=24):
    if names is None: names=[w[0] for w in WAVES]+['thermal60']
    responses={name:Response(name) for name in names}
    validation=[item for name,r in responses.items() for item in r.check(name)]
    controls=[waveform(name) for name in names]
    table,budget,pauli,types,geometries,sensitivity=[],[],[],[],[],[]
    for stage in STAGES:
        for name,m,xy,geo,sd in geometry(stage,responses,power,reps):
            noise={v['source']:readv(v) for v in c.read(OUT/f'{name}_noise.csv')}
            response=responses[name]
            coeff=response.coeff
            qxy=xy@coeff[:,0]
            q3=m[:,0]@coeff[:,0]
            doppler=contract(m,coeff)
            def total(sig):
                return contract(gaussian(m,sig),coeff)
            assert np.allclose(response.quiet(D),noise['both'],atol=1.e-5)
            src=dict(control=noise['control'],intermediate=noise['e_only']-noise['control'],
                     rydberg=noise['both']-noise['e_only'],xy=qxy-noise['both'],axial=q3-qxy,
                     doppler=doppler-q3,common=total(SIG)-doppler,ir_static=noise['ir'],
                     field=noise['B'],phase420=noise['phase420'],phase1013=noise['phase1013'])
            l=geo['pair_escape_ppm']*1e-6
            case=dict(stage=stage,name=name)
            v=sum(src.values())
            b=score(case,l,v)
            geo['halfgrid_delta_ppm']=np.sum(gaussian(m,SIG)*response.coarse)-total(SIG)[0]
            geo['quiet_tail_ppm']=np.sum(m[GRID>=3.,0]*coeff[GRID>=3.,0,0])
            table.append(b)
            print(stage,name,'F',b['F_pct'],'internal',b['F_internal_pct'],'geom',geo,flush=True)
            print('  ',{k:round(mv[0],2) for k,mv in src.items()})
            geometries.append(geo)
            final=(1-l)*v
            pauli.append(dict(**case,**dict(zip(c.LABELS,[1e6*(1-l)-sum(final[1:]),*final[4:]]))))
            for key,vec in src.items():
                budget.append(dict(**case,source=key,**event(vec)))
            budget.append(dict(**case,source='recapture',**event(-l*v,1.e6*l)))
            for key,prob,err in [('loss','loss_ppm','loss_ppm'),('leakage','leakage_ppm','leakage_ppm'),
                                 ('Pauli','Pauli_probability_ppm','Pauli_Haar_ppm')]:
                types.append(dict(**case,kind=key,prob_ppm=b[prob],error_ppm=b[err],share_pct=100*b[err]/b['error_ppm']))
            def record(label,sig,ir='ir',extra=0.):
                vec=v+total(sig)-total(SIG)+noise[ir]-noise['ir']+extra
                sensitivity.append(dict(setting=label,sigma_kHz=sig*1e3,**score(case,l,vec)))
            record('sheet_149',SIG)
            for t in [1.39,1.03]:
                record('Ramsey_'+str(t),ramsey_sigma(t,sd))
            record('IR_direct',SIG,ir='ir_direct')
            record('WLM_20MHz',SIG,extra=noise['wl20'])
            record('without_common',0.)
            flipped=gaussian(m,SIG)*np.array([(-1)**(j+k) for j,k in POWERS])
            record('reverse_drive_x',SIG,extra=contract(flipped,coeff)-total(SIG))
        other=(replace(TRAPS[0],waist=.8),TRAPS[1])
        for name,m,xy,geo,sd in geometry(stage,responses,power,reps,other):
            noise={v['source']:readv(v) for v in c.read(OUT/f'{name}_noise.csv')}
            case=dict(stage=stage,name=name)
            l=geo['pair_escape_ppm']*1e-6
            vec=contract(gaussian(m,SIG),responses[name].coeff)
            vec+=sum(noise[k] for k in ('ir','B','phase420','phase1013'))
            sensitivity.append(dict(setting='SLM_waist_0.8um',sigma_kHz=SIG*1e3,**score(case,l,vec)))
    for f,rows in [('calibrated_controls',controls),('interpolation',validation),('summary',table),
                  ('budget',budget),('types',types),('pauli_ppm',pauli),('geometry',geometries),
                  ('sensitivity',sensitivity)]:
        c.save(OUT/(f+'.csv'),rows)
    cfg=dict(state='87Rb 53S1/2 mJ=1/2 mI=-1/2',site_um=D,blockade_MHz=V0,
        C6_eff_MHz_um6=V0*D**6,field_G=B,rms_mG=B_RMS*1e3,slope_MHz_per_G=SLOPE_B,
        split_MHz=bf.split(B,0.),rabi_MHz=RABI,detuning_MHz=(-DET).tolist(),
        raw_blue_MHz=RAW_B.tolist(),raw_ir_MHz=RAW_I.tolist(),raw_gap_MHz=gap(1.)[0],
        scaling=SCALE,blue_MHz=BB.tolist(),ir_MHz=II.tolist(),gap_MHz=gap(SCALE)[0],
        shift_blue_MHz=SHIFT_B,shift_ir_MHz=SHIFT_I,axis_x='SLM to AOD, +420, -1013, B',
        trap_axis='z',wavelength_nm=[420.3056,1014.7770],traps=[asdict(t) for t in TRAPS],
        dark_us=DARK,T_axial_uK=AXIAL,T_radial_uK=STAGES,tau_295K_us=TR,tau_0K_us=T0,tau_6P_us=.110,
        IR_RMS=RIN,IR_shift_per_fraction_MHz=20.,IR_bare_shift_per_fraction_MHz=ir_dress(load(names[0])[0]),
        sigma_common_kHz=SIG*1e3,phase_mrad=np.sqrt(PHASE.sum())*1e3,
        phase_band_Hz=[c.FB[0],c.FB[-1]],AWG_ns=SAMPLE*1000)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
if __name__=='__main__':
    results()
