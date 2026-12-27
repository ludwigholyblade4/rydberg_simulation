"""Single-atom Ramsey from the uploaded phase trace, integrated in frequency units.

The contrast starts with all optical phase PSDs off. The frequency PSD then
replaces the phase PSD exactly once. Frequencies in Hz, Ramsey times in us.
"""
from hashlib import sha256
from functools import lru_cache
import json
import numpy as np
from scipy.interpolate import CubicSpline
from ramsey53 import (c, DEST, TEMPS, SITES, TIME, OFF, TAU, TP, phase_filter,
                      pulse_phase_weights, response, motion, contrast, crossing, unit)
from phase_graphs import digitize, interpolate

OUT=DEST/'frequency'
INPUT=c.ROOT/'phase_inputs'/'image-2.jpg'
TRACE_SHA256='eb14fa7bedd49850aa3743b81c521fab57d877d91b9c818f3563e1cd1d78ddb9'
EDGES=(1.,100.,1.e3,1.e4,1.e5,1.e6,2.e7)
LOW_HZ=1.e5
CUTOFF=EDGES.index(LOW_HZ)
PROBE_US=1.2

def quadrature(trace,order=3,step=1.e4):
    # Insert exact decade boundaries and resolve fringes at high frequencies.
    # Gauss-Legendre nodes never straddle spectral pixels or a band edge.
    f=trace[0]
    edges=np.unique(np.r_[f,EDGES,np.arange(step,f[-1],step)])
    z,w=np.polynomial.legendre.leggauss(order)
    width=np.diff(edges)[:,None]/2
    freq=(edges[:-1,None]+(1+z)*width).ravel()
    return freq,(width*w).ravel(),edges

def freq_response(f,n):
    """H_nu in rad/Hz. In the instantaneous limit H=(exp(i 2pi f tau)-1)/(if)."""
    t,dw=pulse_phase_weights(n)
    omega=1j*TAU*1e-6*f
    first=dw@np.exp(t[:,None]*omega)
    return (np.exp(OFF[:,None]*omega)*first.conj()-first)/(1j*f)

@lru_cache(None)
def integrate(n=192,order=3,step=1.e4,percentile=50):
    trace=digitize(2,percentile=percentile)
    f,df,edges=quadrature(trace,order,step)
    sphi=interpolate(f,trace)
    snu=f*f*sphi
    # Single-beam one-sided PSD. For independent sources exponents add.
    chi=np.zeros((len(EDGES)-1,len(TIME)))
    variances=np.zeros((len(chi),2))
    for b,(start,end) in enumerate(zip(EDGES,EDGES[1:])):
        i,j=np.searchsorted(f,[start,end])
        variances[b]=[df[i:j]@sphi[i:j],df[i:j]@snu[i:j]]
        for left in range(i,j,768):
            sl=slice(left,min(left+768,j))
            chi[b]+=.5*abs(freq_response(f[sl],n))**2@(df[sl]*snu[sl])
    # Cumulative integrated frequency variance at each pixel, for the plot.
    sums=np.r_[0.,np.cumsum((snu*df).reshape(-1,order).sum(1))]
    rms=np.sqrt(sums[np.searchsorted(edges,trace[0])])
    return chi,variances,rms

def factors(chi):
    # Only the change in visibility relative to zero wait enters T2*.
    one=chi-chi[:,0:1]
    low=one[:CUTOFF].sum(0)
    high=one[CUTOFF:].sum(0)
    full=low+high
    return {k:np.exp(-v) for k,v in dict(
        no_spectrum=np.zeros_like(low),full=2*full,without_low=2*high,
        low_only=2*low,without_420_low=high+full,only_420=full,
        ssb_both=4*full).items()}

def calculate(key,filters):
    m,p,meta=motion(key)
    # Includes IR and blue RIN, B, temperature, 6P and Rydberg decay.
    free=contrast(m,response(),phase=False)
    curves={k:free[0]*factor for k,factor in filters.items()}
    curves['conditional']=unit(curves['full']/p)
    curves['no_escape']=free[1]*filters['full']
    times={k:crossing(y) for k,y in curves.items()}
    ref=times['full']
    row=dict(key=key,T_uK=meta['temperature'],site=meta['site'],
             **{k+'_us':v for k,v in times.items()})
    for k in ('without_low','without_420_low','no_spectrum','ssb_both','only_420'):
        row[k+'_minus_full_ps']=(times[k]-ref)*1.e6
    for k in ('low_only','full'):
        ppm=CubicSpline(TIME,1.e6*(1.-filters[k]))
        row[k+'_loss_at_T2_ppm']=float(ppm(ref))
        row[k+'_loss_at_1p2us_ppm']=float(ppm(PROBE_US))
    row['previous_T2_us']=crossing(contrast(m[0],response()))
    row['new_minus_previous_ps']=(ref-row['previous_T2_us'])*1.e6
    return row,curves

def run():
    digest=sha256(INPUT.read_bytes()).hexdigest()
    if digest!=TRACE_SHA256:
        raise ValueError('Expected the archived copy of 611154680.jpg')
    OUT.mkdir(exist_ok=True)
    chi,var,rms=integrate()
    f,db=digitize(2)
    psd=10**(db/10.)
    np.testing.assert_allclose(psd,c.BLUES[1],rtol=1e-10)
    c.save(OUT/'spectrum.csv',[dict(f_Hz=x,phase_dB_per_Hz=y,Sphi_rad2_per_Hz=p,
           Snu_Hz2_per_Hz=x*x*p,frequency_ASD_Hz_per_sqrtHz=x*np.sqrt(p),
           cumulative_single_Hz=s) for x,y,p,s in zip(f,db,psd,rms)])
    filters=factors(chi)
    fine=factors(integrate(384,4,5000.)[0])
    diff=np.max(abs(fine['full']-filters['full']))
    previous_err=np.max(abs(filters['full']-unit(phase_filter())))
    assert diff<1.e-8 and previous_err<1.e-7
    bands=[]
    for i,(lo,hi) in enumerate(zip(EDGES,EDGES[1:])):
        phase,nu=np.sqrt(var[:i+1].sum(0))
        normalized=2*(chi[:i+1].sum(0)-chi[:i+1,0].sum())
        vis=CubicSpline(TIME,-1.e6*np.expm1(-normalized))
        bands.append(dict(from_Hz=lo,to_Hz=hi,band_single_Hz=np.sqrt(var[i,1]),
            cumulative_single_mrad=phase*1e3,cumulative_single_Hz=nu,
            cumulative_both_Hz=np.sqrt(2)*nu,cumulative_loss_1p2us_ppm=float(vis(PROBE_US))))
    c.save(OUT/'bands.csv',bands)
    c.save(OUT/'filters.csv',[dict(tau_us=t,**{k:v[i] for k,v in filters.items()})
                               for i,t in enumerate(TIME)])
    rows,series=[],[]
    for T in TEMPS:
        for site in SITES:
            key=f'{site}_{T}'
            row,curves=calculate(key,filters)
            rows.append(row)
            for i,t in enumerate(TIME):
                series.append(dict(key=key,tau_us=t,**{k:v[i] for k,v in curves.items()}))
            print(key,'full us, corrected us, low ps, all ps, old delta ps:',
                  *(round(row[k],7) for k in ('full_us','conditional_us','without_low_minus_full_ps',
                                               'no_spectrum_minus_full_ps','new_minus_previous_ps')))
    c.save(OUT/'summary.csv',rows)
    c.save(OUT/'curves.csv',series)
    cfg=dict(input_file='611154680.jpg',archive=str(INPUT.relative_to(c.ROOT)),sha256=digest,
             n_pixels=len(f),band_edges_Hz=EDGES,low_cutoff_Hz=LOW_HZ,
             interpretation='Sphi = 10^(dB/10) rad^2/Hz one-sided, Snu = f^2 Sphi',
             sources='420 nm trace, independent identical 1014 nm proxy',
             alternatives='only_420 excludes 1014 phase noise; ssb_both doubles both PSDs',
             no_extra_frequency_background=True,measured_T2_used=False,
             static_frequency_variance_added_Hz2=0.,pulse_ns=TP*1.e3,
             source_config='../parameters.json',fine_filter_max_abs_diff=diff,
             old_normalized_filter_max_abs_diff=previous_err)
    (OUT/'config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    for b in bands:print(b)

if __name__=='__main__':run()
