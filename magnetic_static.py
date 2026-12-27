"""Static and shot-to-shot magnetic noise on the calibrated 8.5 G CZ gate."""
from bias_field import (B0,P,N,setup,channel,metrics,coherent,transition,slope,laser_cost,
                        read,save,np,ROOT,ProcessPoolExecutor,product)
from scipy.special import roots_hermitenorm
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
from scipy.integrate import quad
import json

OUT=ROOT/'stability'
# Milligauss. The six-sigma extent at 100 mG sets the largest grid point.
POS=[1,3,5,10,15,20,30,40,50,60,75,90,100,125,150,175,200,250,300,350,400,450,500,550,600]
KNOTS=sorted([-x for x in POS]+[0]+POS)
REF=next(v for v in read(ROOT/'bias_results'/'scan.csv') if float(v['B_G'])==B0)
Z=float(REF['z_rad'])
F0=float(REF['CZ2_pct'])/100
LASER=float(REF['background_pct'])/100-F0


def evaluate(job):
    db,n=job
    s=setup(B0,db/1000)
    f=leak=trace=0.
    # Tensor product order 2 in local detuning and spacing, applying site symmetry.
    for i,j,k in product([-1.,1.], repeat=3):
        if i>j:
            continue
        r=metrics(channel(s,P,n,(i,j,k))[0],Z)
        if r['trace_error']>1e-8 or r['choi_min'] < -1e-9:
            raise RuntimeError(r)
        f+=r['fidelity']*(1+(i!=j))/8
        leak+=r['leakage']*(1+(i!=j))/8
        trace=max(trace,r['trace_error'])
    return dict(offset_mG=db,offset_kHz=1000*(transition(s.applied)-transition(B0)),
                background=f,CZ_pct=100*(f-LASER),leakage=leak,max_trace_error=trace,steps=n)


def simulate():
    OUT.mkdir(exist_ok=True)
    design=coherent(setup(B0),P,N)
    assert abs(design['z_rad']-Z)<1e-9
    assert abs(laser_cost(setup(B0),P,N)[1]-LASER)<1e-10
    with ProcessPoolExecutor(8) as pool:
        # Independent quadrature points for validating the spline averages at 100 mG.
        q,_=roots_hermitenorm(7)
        jobs=[(x,N) for x in sorted(KNOTS,key=abs)]+[(100*x,N) for x in q if x!=0]
        rows=[]
        for result in pool.map(evaluate,jobs):
            rows.append(result)
            if len(rows)%8==0 or len(rows)==len(jobs):
                save(OUT/'samples.csv',rows)
                print(len(rows),len(jobs),flush=True)
    return rows


def curve(rows):
    data={float(r['offset_mG']):[float(r['CZ_pct'])*.01,float(r['leakage'])] for r in rows}
    return CubicSpline(KNOTS,[data[x] for x in KNOTS],extrapolate=False)


def expected(spline,sigma,mu=0):
    """Gaussian average within +/- 6 sigma, reporting incremental errors in ppm."""
    if sigma<0 or abs(mu)+6*sigma>600:
        raise ValueError('Require sigma >= 0 and |mu| + 6 sigma <= 600 mG')
    ref=spline(0)
    def delta(z):
        v=spline(mu+sigma*z)
        return np.array([ref[0]-v[0],v[1]-ref[1]])*1e6
    if sigma==0:
        return delta(0)
    points=[(x-mu)/sigma for x in KNOTS if abs(x-mu)<6*sigma]
    norm=quad(lambda z: np.exp(-.5*z*z),-6,6)[0]
    return np.array([quad(lambda z: delta(z)[i]*np.exp(-.5*z*z),-6,6,
                   points=points,epsabs=1e-8,limit=100)[0]/norm for i in [0,1]])


def summarize(rows):
    fun=curve(rows)
    assert abs(fun(0)[0]-F0)<1e-10
    k=1e6*(-fun(0,2)[0])/2
    def report(sig,mu):
        loss,leak=expected(fun,sig,mu)
        return dict(mean_mG=mu,rms_about_mean_mG=sig,sigma_kHz=sig*slope(B0),
                    extra_ppm=loss,extra_leakage_ppm=leak,within_code_ppm=loss-leak,
                    CZ_pct=100*F0-loss*1e-4,quadratic_ppm=k*sig**2)
    scan=[report(x,0) for x in [0,.1,.5,1,2,3,5,5.75,8.5,10,15,20,30,40,50,57.5,60,75,100]]
    save(OUT/'gaussian.csv',scan)
    save(OUT/'offset_and_noise.csv',[report(sig,mu) for mu in [-100,-50,-20,-10,0,10,20,50,100]
                                    for sig in [0,5,10,30]])
    limits=[]
    for target in [1,10,30,100,500,1000,1e6*(F0-.9975)]:
        sig=brentq(lambda x:expected(fun,x)[0]-target,0,100)
        limits.append(dict(budget_ppm=target,sigma_mG=sig,relative_ppm=sig*1000/B0,
                           rms_kHz=sig*slope(B0),sine_pp_mG=2*np.sqrt(2)*sig,CZ_pct=100*F0-target*1e-4))
    save(OUT/'limits.csv',limits)
    q,w=roots_hermitenorm(7)
    held={round(float(x['offset_mG']),6):float(x['CZ_pct'])/100 for x in rows}
    check=1e6*(F0-np.dot(w,[held[round(i*100,6)] for i in q])/w.sum())
    info=dict(working_point_G=B0,base_pct=F0*100,quadratic_ppm_mG2=k,
              linear_ppm_mG=float(-fun(0,1)[0]*1e6),gh7_ppm_100mG=check,
              spline_ppm_100mG=scan[-1]['extra_ppm'],max_trace_error=max(float(v['max_trace_error']) for v in rows))
    (OUT/'validation.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse',action='store_true',help='Reintegrate existing channel samples')
    args=parser.parse_args()
    summarize(read(OUT/'samples.csv') if args.reuse else simulate())
