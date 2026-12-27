"""420 nm only. Keep previous IR phase noise and both RIN spectra fixed."""
from phase_graphs import (ROOT, OUT, CFG, S, P, N, Z, FMAX, digitize, interpolate,
                          kernels, wave, direct, gaussian_trace, response, quadratic,
                          spectrum, ProcessPoolExecutor, save, product, np, argparse)
from laser_noise import dressing

TARGET = 1e-3
DEST = ROOT/"threshold420"
DB = lambda x: 10*np.log10(x)


def solve(f, k, psd, start=3e6, stop=20e6, target=TARGET):
    """Original spectrum, uniform PSD scaling, and replacement by a flat floor."""
    band = (f>=start)&(f<=stop)
    if not (np.any(f==start) and np.any(f==stop)):
        raise ValueError("Integration grid must include both band edges")
    current = np.trapezoid(psd*k,f)
    fixed = current-np.trapezoid((psd*k)[band],f[band])
    if fixed>=target:
        raise ValueError("Noise outside the chosen band exceeds the target")
    white = (target-fixed)/np.trapezoid(k[band],f[band])
    return current,target/current,white


def models(f,k):
    records,bands,trials = [],[],{}
    for n in [1,2]:
        trace = digitize(n)
        spec = interpolate(f,trace)
        floor = np.median(trace[1][trace[0]>=3e6])
        loss,gain,white = solve(f,k,spec)
        records.append(dict(graph=n,now_ppm=loss*1e6,now_floor_dB=floor,
                 gain_psd=gain,raise_dB=DB(gain),scaled_floor_dB=floor+DB(gain),
                 scaled_rms_mrad=1e3*np.sqrt(np.trapezoid(spec*gain,f)),
                 flat_floor_dB=DB(white),flat_ssb_dBc_Hz=DB(white/2),
                 flat_psd=white,flat_rms_mrad=1e3*np.sqrt(white*17e6),
                 raise_if_original_ssb_dB=DB(gain/2)))
        trials[f"scale{n}"]=spec*gain
        for start,stop in [(3,20),(3,10),(3,7),(5,7)]:
            _,_,level=solve(f,k,spec,start*1e6,stop*1e6)
            bands.append(dict(graph=n,low_MHz=start,high_MHz=stop,
                    floor_dB=DB(level),ssb_dBc_Hz=DB(level/2),
                    band_rms_mrad=1e3*np.sqrt(level*(stop-start)*1e6)))
        if n==2:
            trials["flat3_20"]=np.where(f>=3e6,white,spec)
    return records,bands,trials


def check(trials,f,workers,pairs):
    fr,other=spectrum(ROOT/"example_psd.csv")
    other[2]=0. # remove only 420 nm phase fluctuations
    extra=CFG["ir_slope_MHz"]-dressing(S)
    t=wave(S,P,N)[0]
    hist=response(S,P,N,f,extra,return_history=True)
    pts=list(product((-1.,1.),repeat=3))
    if pairs<16 or pairs%8:
        raise ValueError("Use a multiple of 8 pairs >=16")
    jobs,pred=[],[]
    for i in range(pairs):
        ref=gaussian_trace(t,fr,other,CFG["seed"]+i)
        def job(v):
            return S,P,Z,N,pts[i%8],v,extra
        jobs.append(job(ref))
        q=[]
        for name,spec in trials.items():
            psd=np.zeros((4,len(f)))
            psd[2]=spec
            delta=gaussian_trace(t,f,psd,CFG["seed"]+20000+i)
            jobs.extend([job(ref+delta),job(ref-delta)])
            q.append(quadratic(hist,delta))
        pred.append(q)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result=np.array(list(pool.map(direct,jobs))).reshape(pairs,-1)
    estimates,raw=[],[]
    k=kernels(f,N)[0]
    for j,(name,spec) in enumerate(trials.items()):
        plus,minus=result[:,1+2*j:3+2*j].T
        direct_loss=result[:,0]-(plus+minus)/2
        residual=direct_loss-np.array(pred)[:,j]
        mean=np.trapezoid(k*spec,f)+residual.mean()
        se=np.sqrt(residual.reshape(-1,8).var(axis=0,ddof=1).mean()/pairs)
        estimates.append(dict(mode=name,pairs=pairs,raw_ppm=direct_loss.mean()*1e6,
                         corrected_ppm=mean*1e6,se_ppm=se*1e6,adjustment_dB=DB(TARGET/mean)))
        for i in range(pairs):
            raw.append(dict(mode=name,pair=i,ref=result[i,0],plus=plus[i],minus=minus[i],
                            quadratic=pred[i][j],residual=residual[i]))
    save(DEST/"paired.csv",raw)
    save(DEST/"verification.csv",estimates)
    print(estimates)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--pairs",type=int,default=16)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True)
    # Include discontinuity neighbours to integrate a sharp floor without smearing.
    f=np.unique(np.r_[np.geomspace(1.,FMAX,901),digitize(1)[0],
                      np.arange(1e4,FMAX+1,1e4),3e6-1])
    k=kernels(f,N)[0]
    records,bands,trials=models(f,k)
    save(DEST/"threshold.csv",records)
    save(DEST/"bands.csv",bands)
    sweep=[]
    for level in np.arange(-145.,-99.99,.25):
        row=dict(floor_dB=level)
        for r in records:
            row["graph%d_ppm"%r["graph"]]=r["now_ppm"]*10**((level-r["now_floor_dB"])/10)
        sweep.append(row)
    save(DEST/"sweep.csv",sweep)
    print(records,flush=True)
    if args.verify:
        check(trials,f,args.workers,args.pairs)


if __name__=="__main__":
    main()
