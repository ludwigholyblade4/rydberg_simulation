"""Local static windows around previously identified roots. No gate dynamics."""
from pi70_joint import F, OUT, PRIOR, read, save, metrics, T, np
from pi70_thermal import sx, sz, cdf
from scipy.special import i0e, roots_legendre

# Radial probability density at r for a noncentral Gaussian with covariance
# diag(sx^2,sx^2,sz^2). Analytically integrate the azimuth. Scaled I0 avoids
# overflow, direct integration avoids subtracting nearly equal CDFs.
def density(r,d,n=112,*,sx=sx,sz=sz):
    t,v=roots_legendre(n)
    u=(t+1)*.5
    x=r[...,None]*np.sqrt(1-u*u)
    z=r[...,None]*u
    f=np.exp(-.5*((x-d)/sx)**2-.5*(z/sz)**2)*i0e(x*d/sx**2)
    return np.sqrt(2/np.pi)*r**2/(sx**2*sz)*np.sum(f*v/2,axis=-1)

def probability(r,half,d,n=112,*,sx=sx,sz=sz):
    t,v=roots_legendre(6)
    sample=r[:,None]+half[:,None]*t
    return half*(density(sample,d,n,sx=sx,sz=sz)*v).sum(axis=1)

def run():
    records=read(PRIOR/'roots.csv')
    def array(key):return np.array([float(rec[key]) for rec in records])
    r=array('R_um')
    w=array('weight')
    slope=array('slope_MHz_per_um')
    g,_,tpi,env=metrics(np.zeros_like(r),w)
    half=g/abs(slope)
    np.testing.assert_allclose(g,array('Omega_sym_MHz'),atol=1.e-10,rtol=1.e-7)
    np.testing.assert_allclose(1000*half,array('halfwidth_nm'),rtol=1.e-7)
    for i,rec in enumerate(records):
        rec.update(pi_time_us=tpi[i],resonant_amplitude_envelope=env[i])
    for d in (2.5,3.,3.1,3.2,3.3,3.4,3.5,3.6,3.7,3.8):
        p=probability(r,half,d)
        np.testing.assert_allclose(p,probability(r,half,d,160),rtol=1.e-10,atol=1.e-18)
        for rec,val in zip(records,p):
            rec['Pr_in_window_at_'+str(d)+'um']=val
        if d in [2.5,3.,3.4,3.7]:
            j=np.argmin(abs(r-d))
            np.testing.assert_allclose(p[j],cdf(r[j]+half[j],d)-cdf(r[j]-half[j],d),atol=5.e-13,rtol=1.e-7)
    save(OUT/'local_windows.csv',records)
    for q in records:
        if q['model'] in ('QQ_n4l4','QQ_n5l5','QQ_n5l4','DD') or float(q['R_um'])>3.392:
            print(q['model'],q['R_um'],*[round(q[key],8) for key in ['pi_time_us','resonant_amplitude_envelope',
                'Pr_in_window_at_2.5um','Pr_in_window_at_3.0um','Pr_in_window_at_3.2um','Pr_in_window_at_3.7um']])
if __name__=='__main__':run()
