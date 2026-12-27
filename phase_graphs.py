"""Reconstruct the two supplied traces and compare them on a common grid."""
from run_laser import ROOT,setup,save,spectrum,weights,wave,direct,gaussian_trace,response,ProcessPoolExecutor
from laser_analysis import read,quadratic
from PIL import Image
from scipy.optimize import brentq
from scipy.ndimage import median_filter
from itertools import product
import numpy as np
import json,argparse

OUT = ROOT/"phase_results"
IN = ROOT/"phase_inputs"
FMAX = 2e7
CFG = json.loads((ROOT/"laser_setup.json").read_text(encoding="utf-8-sig"))
S,P,Z = setup(CFG)
N = CFG["steps"]


def digitize(number, percentile=50, threshold=40):
    """Map plot coordinates to log10(f) and dB using the labeled grid lines."""
    img = np.asarray(Image.open(IN/f"image-{number}.jpg").convert("RGB"),int)
    if img.shape != (640,1024,3) or number not in (1,2):
        raise ValueError("Only calibrated for the two 1024 x 640 plots")
    r,g,b = img[48:571,133:928].transpose(2,0,1)
    blue = np.minimum(b-r,b-g)>threshold
    x = np.arange(blue.shape[1])
    y = np.array([np.percentile(np.flatnonzero(col),percentile) if col.any()
                  else np.nan for col in blue.T])
    valid = np.isfinite(y)
    if valid.mean()<.98:
        raise ValueError("Too few trace pixels")
    y = np.interp(x,x[valid],y[valid])
    f = np.geomspace(1.,FMAX,len(x))
    top,bottom = (-95,-145) if number==1 else (-30,-130)
    return f,top+(bottom-top)*y/522


def interpolate(freq,data):
    f,db = data
    val = 10**(np.interp(np.log(freq),np.log(f),db)/10)
    return np.where((freq>=f[0])&(freq<=f[-1]),val,0.)


def grid(num=1):
    """Mixed linear/log mesh to resolve the high-frequency Ramsey fringes."""
    return np.unique(np.r_[np.geomspace(1.,FMAX,1800*num+1),
                           np.linspace(1.,FMAX,4000*num+1),digitize(1)[0],
                           1e3,1e4,1e5,1e6,3e6,7e6,1e7])


def ramsey_parameters():
    # Original RIN band and discretization retained, as for laser_analysis.py.
    fr,pr = spectrum(ROOT/"example_psd.csv")
    return fr, weights(fr,pr)[1]*(CFG["ir_slope_MHz"]*1e6/fr)**2


FR,WR = ramsey_parameters()


def decoherence(t_us,f,total):
    """Negative log Ramsey visibility. total is *combined* one-sided phase PSD."""
    a = np.pi*t_us*1e-6
    return ((t_us/S.t2)**2+t_us/(2*S.tau_r)+2*(np.sin(a*FR)**2@WR)
            +2*(np.sin(a*f)**2@weights(f,total)))


def time_1e(f,total):
    return brentq(lambda t:decoherence(t,f,total)-1,0.,10.,xtol=1e-13)


def kernels(f,n):
    # Process frequency blocks in one pass over time-domain generators.
    h = response(S,P,n,f,0.,return_history=True)
    t = wave(S,P,n)[0]
    out = []
    for freq in np.array_split(f,max(1,int(np.ceil(len(f)/600)))):
        phase = np.diff(np.exp(2j*np.pi*freq[:,None]*1e-6*t),axis=1)/(2*np.pi*t[1])
        terms = []
        for k in (2,3):
            def loss(carrier):
                mat=(carrier@h[:,k].reshape(n,-1)).reshape(-1,49,4)
                code=mat[:,[0,1,7,8]]
                return (np.sum(abs(mat)**2,axis=(1,2))/4-
                    (np.sum(abs(code)**2,axis=(1,2))+abs(code.trace(axis1=1,axis2=2))**2)/20)
            terms.append(.5*(loss(phase)+loss(phase.conj())))
        out.append(np.array(terms))
    return np.concatenate(out,axis=1)


def paired(workers):
    # Same RIN, detuning, displacement and phase Fourier coefficients across images.
    from laser_noise import dressing
    extra=CFG["ir_slope_MHz"]-dressing(S)
    t=wave(S,P,N)[0]
    pts=list(product((-1.,1.),repeat=3))
    fr,psdr=spectrum(ROOT/"example_psd.csv")
    psdr[2:]=0
    f=digitize(1)[0]
    k=kernels(f,N)
    hist=response(S,P,N,f,extra,return_history=True)
    all_jobs,rows=[],[]
    for i in range(CFG["pairs"]):
        y=gaussian_trace(t,fr,psdr,CFG["seed"]+i)
        def job(x):
            return S,P,Z,N,pts[i%8],x,extra
        all_jobs.append(job(y))
        row=dict(pair=i)
        for number in (1,2):
            spec=interpolate(f,digitize(number))
            psd=np.vstack([np.zeros((2,len(f))),spec,spec])
            fluct=gaussian_trace(t,f,psd,CFG["seed"]+10000+i)
            all_jobs.extend([job(y+fluct),job(y-fluct)])
            row[f"pred{number}"]=quadratic(hist,fluct)
            row[f"expect{number}"]=np.sum(weights(f,spec)*k)
        rows.append(row)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data=np.array(list(pool.map(direct,all_jobs))).reshape(-1,5)
    for row,vals in zip(rows,data):
        row["rin_only"]=vals[0]
        for number in (1,2):
            a,b=vals[2*number-1:2*number+1]
            row[f"plus{number}"]=a
            row[f"minus{number}"]=b
            row[f"residual{number}"]=vals[0]-(a+b)/2-row[f"pred{number}"]
    save(OUT/"direct.csv",rows)
    print("Lindblad trajectories:",len(all_jobs),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    paired(args.workers)
