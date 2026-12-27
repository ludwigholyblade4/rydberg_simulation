"""Analyze the two phase plots after phase_graphs.py. No extrapolation by default."""
from phase_graphs import (ROOT,OUT,CFG,S,P,N,FR,WR,FMAX,digitize,interpolate,
                          grid,kernels,time_1e,read,save,spectrum,weights)
from scipy.optimize import brentq
import numpy as np
import json


def integration(f,psd,k):
    return np.sum(k*weights(f,psd))*1e6


def statistics(rows,number):
    residual=np.array([float(r[f"residual{number}"]) for r in rows])
    raw=np.array([float(r[f"pred{number}"]) for r in rows])+residual
    def se(arr):
        return np.sqrt(arr.reshape(-1,8).var(axis=0,ddof=1).mean()/len(arr))
    return dict(raw_ppm=raw.mean()*1e6,raw_se_ppm=se(raw)*1e6,
                nonlinear_ppm=residual.mean()*1e6,mc_se_ppm=se(residual)*1e6)


def main():
    rows=read(OUT/"direct.csv")
    rin=next(r for r in read(ROOT/"laser_results/estimates.csv") if r["source"]=="RIN")
    baseline=float(rin["corrected_fidelity_pct"])
    base_t=time_1e(np.array([1.,2.]),np.zeros(2))
    f=grid()
    k=kernels(f,N)
    fq=grid(2)
    kq=kernels(fq,2*N)
    oldf,oldpsd=spectrum(ROOT/"example_psd.csv")
    oldk=kernels(oldf,N)
    oldphase=oldpsd[2:]
    final,bands,sensitivity,reading=[],[],[],[]
    fg=digitize(1)[0]
    traces=[digitize(i) for i in (1,2)]
    np.savetxt(OUT/"digitized.csv",np.column_stack([fg,traces[0][1],traces[1][1]]),
               header="Hz,graph1_dB_per_Hz,graph2_dB_per_Hz",delimiter=",",comments="")
    spectra=[interpolate(f,d) for d in traces]
    np.savetxt(OUT/"weighted_response.csv",np.column_stack([f,*spectra,*k]),
               header="Hz,graph1_rad2_per_Hz,graph2_rad2_per_Hz,K420,K1013",delimiter=",",comments="")
    for i,d in enumerate(traces,1):
        psd = spectra[i-1]
        t=time_1e(f,2*psd)
        eps=integration(f,psd,k)
        stats=statistics(rows,i)
        measured=eps+stats["nonlinear_ppm"]
        floor=np.median(d[1][fg>=3e6])
        final.append(dict(graph=i,white_floor_dB=floor,phase_rms_mrad=np.sqrt(np.trapezoid(psd,f))*1e3,
                  background_pct=baseline,filter_ppm=eps,**stats,phase_loss_ppm=measured,
                  fidelity_pct=baseline-measured*1e-4,ramsey_us=t,
                  ramsey_shortening_ns=1000*(base_t-t),
                  minimum_phase_only_contrast=np.exp(-4*np.trapezoid(psd,f))))
        edges=[1.,1e3,1e5,1e6,3e6,7e6,1e7,2e7]
        for lo,hi in zip(edges,edges[1:]):
            ix=(f>=lo)&(f<=hi)
            loss=integration(f[ix],psd[ix],k[:,ix])
            phi=np.trapezoid(psd[ix],f[ix])
            decay=4*np.trapezoid(psd[ix]*np.sin(np.pi*f[ix]*t*1e-6)**2,f[ix])
            bands.append(dict(graph=i,low_Hz=lo,high_Hz=hi,phase_variance=phi,
                              gate_ppm=loss,gate_fraction=loss/eps,ramsey_log_loss=decay))

        def record(name,ff,sp,kk,scale=2):
            # scale is the number of independent contributions to Ramsey variance.
            val=integration(ff,sp,kk)
            rt=time_1e(ff,sp*scale)
            sensitivity.append(dict(graph=i,variant=name,filter_ppm=val,
                fidelity_pct=baseline-val*1e-4,ramsey_us=rt,shortening_ns=(base_t-rt)*1000))
        record("default",f,psd,k)
        record("double_resolution",fq,interpolate(fq,d),kq)
        record("SSB_both",f,2*psd,k)
        record("combined_phase",f,psd,k[1],1)
        for label,q in [("lower_edge",75),("upper_edge",25),("max_pixel",0)]:
            record(label,f,interpolate(f,digitize(i,q)),k)
        record("white_above_3MHz",f,np.where(f>3e6,10**(floor/10),psd),k)
        for limit in (3e6,1e7):
            ix=f<=limit
            record("stop_at_%dMHz"%(limit/1e6),f[ix],psd[ix],k[:,ix])
        extended=np.r_[f,np.linspace(FMAX,3e7,2001)[1:]]
        tail=np.r_[psd,np.full(2000,10**(floor/10))]
        record("white_to_30MHz",extended,tail,np.hstack((k,kernels(extended[len(f):],N))))
        for j,label in enumerate(("replace_blue","replace_ir")):
            # Leave the other laser's phase noise at the prior example.
            val=integration(f,psd,k[j])+integration(oldf,oldphase[1-j],oldk[1-j])
            v=weights(oldf,oldphase[1-j])
            def eq(x):
                return ((x/S.t2)**2+x/(2*S.tau_r)-1+
                        2*np.sin(np.pi*FR*x*1e-6)**2@(WR+v)+
                        2*np.sin(np.pi*f*x*1e-6)**2@weights(f,psd))
            rt=brentq(eq,0,10)
            sensitivity.append(dict(graph=i,variant=label,filter_ppm=val,fidelity_pct=baseline-val*1e-4,
                                    ramsey_us=rt,shortening_ns=1000*(base_t-rt)))
        for off in (1,10,100,1e3,1e4,1e5,1e6,3e6,6e6,1e7,2e7):
            reading.append(dict(graph=i,offset_Hz=off,phase_dB_per_Hz=float(10*np.log10(interpolate(off,d)))))
    for name,tab in (("comparison",final),("bands",bands),("sensitivity",sensitivity),("readings",reading)):
        save(OUT/(name+".csv"),tab)
    summary=dict(background_T2_us=base_t,background_fidelity_pct=baseline,
                 difference_ppm=final[1]["phase_loss_ppm"]-final[0]["phase_loss_ppm"],
                 difference_ns=(final[0]["ramsey_us"]-final[1]["ramsey_us"])*1000,
                 floor_ratio=10**((final[1]["white_floor_dB"]-final[0]["white_floor_dB"])/10))
    (OUT/"difference.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)


if __name__=="__main__":
    main()
