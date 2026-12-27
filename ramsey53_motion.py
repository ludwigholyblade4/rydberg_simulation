"""Ballistic single-atom Ramsey readout. SI temperatures in microkelvin, t in us."""
from cz53_lab import (c,np,KB_EFF,RABI,TR,DET,II,SAMPLE,intensity,setup,e,Fields,TAU,brentq,
                      ProcessPoolExecutor,json)
from thermal_scan import normals, Trap, KB, h
DEST=c.ROOT/'ramsey53_single'
DEST.mkdir(exist_ok=True)
TEMPS=(20,10,5)
DEPTH_UK=220.
# Both release and recapture use the same trap. Trap.depth is U0/h in MHz.
SITES={s:Trap(1.,wl,DEPTH_UK*KB/(1e6*h)) for s,wl in [('SLM',.850),('AOD',.852)]}
RIN=.005
def area(t):
    x=np.linspace(0,t,5001)
    return RABI*np.trapezoid(np.sqrt(intensity(np.minimum(x,t-x))),x)
TP=SAMPLE*round(brentq(lambda t:area(t)-.25,.06,.1)/SAMPLE)
# tau is the gap between the END of the first blue pulse and START of the second.
TIME=np.round(np.arange(401)*.025,8)
OFF=TIME+2*TP
# Positive detunings only. Planar inversion symmetry supplies the other half.
DF=.00025
FREQ=np.arange(1801)*DF

def status(trap,atom,dark):
    return trap.energy(atom,dark)<0

def sample(trap,T,seed,power):
    w=trap.widths(T)
    atom=normals(power,seed,dim=6)*w[:,None]
    init=status(trap,atom,0.)
    atom=atom[:,init]
    d=np.abs(atom[3])*KB_EFF/DF
    j=d.astype(int)
    assert j.max()<len(FREQ)-2
    def hist(k):
        # Cubic weights integrate smooth Fourier kernels with very small
        # bin bias. Reflect the -1 bin by velocity inversion symmetry.
        offset=k*len(FREQ)
        h=np.zeros((len(TIME)+1,len(FREQ)))
        for dx,w in stencil:
            idx=offset+np.abs(j+dx)
            h+=np.bincount(idx,w,minlength=h.size).reshape(h.shape)
        return h
    f=d-j
    stencil=[(-1,-f*(1-f)*(2-f)/6),(0,(1+f)*(1-f)*(2-f)/2),
             (1,(1+f)*f*(2-f)/2),(2,-(1+f)*f*(1-f)/6)]
    # Compute the first unbound grid point by bisection. Verify entire masks
    # at multiple times; nonmonotone samples are covered by the direct fallback.
    lo=np.full(len(j),-1)
    hi=np.full(len(j),len(TIME))
    while (hi-lo).max()>1:
        mid=(hi+lo)//2
        bound=status(trap,atom,OFF[mid.clip(0,len(TIME)-1)])
        active=hi-lo>1
        lo=np.where(active&bound,mid,lo)
        hi=np.where(active&~bound,mid,hi)
    assert np.all((hi>=0)&(hi<=len(TIME)))
    # Monotonicity also follows if d/dt log(K/|U|) has only one stationary
    # point after t=0. Test actual samples at short and long flight times.
    check=[0,10,20,31,40,54,60,80,112,136,160,207,256,300,350,len(TIME)-1]
    suspect=np.zeros(len(j),bool)
    for i in check:
        suspect |= status(trap,atom,OFF[i])!=(hi>i)
    h=hist(hi)
    live=np.cumsum(h[::-1],axis=0)[::-1][1:]
    if np.any(suspect):
        for i in range(len(TIME)):
            delta=status(trap,atom[:,suspect],OFF[i]).astype(int)-(hi[suspect]>i)
            ind=j[suspect]
            for dx,w in stencil:
                np.add.at(live[i],np.abs(ind+dx),delta*w[suspect])
    return live,h.sum(0),int(suspect.sum()),len(j)

def motion(task):
    site,T,power,reps=task
    trap=SITES[site]
    live=total=0.
    counts=[]
    paths=[]
    nfix=0
    for i in range(reps):
        u,w,n,k=sample(trap,T,921014+i,power)
        live=live+u
        total=total+w
        nfix+=n
        counts.append(k)
        paths.append(u.sum(1)/k)
    survival=live.sum(1)/sum(counts)
    assert np.allclose(total.sum(),sum(counts))
    sd=np.sqrt(total@FREQ**2/total.sum())
    key=site+'_'+str(T)
    meta=dict(site=site,temperature=T,key=key,depth_uK=trap.u,depth_MHz=trap.depth,
              waist_um=trap.waist,wavelength_um=trap.wavelength,Doppler_free_kHz=1000*trap.widths(T)[3]*KB_EFF,
              Doppler_bound_kHz=1000*sd,loaded_fraction=sum(counts)/(reps*2**power),
              repetitions=reps,atoms_per_site=2**power*reps,corrections=nfix,
              max_survival_SE=float(np.std(paths,axis=0,ddof=1).max()/np.sqrt(reps)))
    # Fourier-weighted moments. An even velocity law gives real even moments
    # and purely imaginary odd moments after phase accumulation.
    phase=np.exp(-1j*TAU*TIME[:,None]*FREQ)
    moments=[]
    for j in range(11):
        z=phase.real if j%2==0 else 1j*phase.imag
        moments.append(np.stack([np.einsum('ij,ij->i',live,z),z@total])/sum(counts))
        phase*=FREQ
    np.savez_compressed(DEST/(key+'_motion.npz'),time=TIME,moments=np.stack(moments,axis=1),
                        survival=survival,meta=json.dumps(meta))
    print(key,meta,flush=True)

def run(power=18,reps=6):
    tasks=[(s,t,power,reps) for s in SITES for t in TEMPS]
    with ProcessPoolExecutor(4) as pool: list(pool.map(motion,tasks))
if __name__=='__main__':run()
