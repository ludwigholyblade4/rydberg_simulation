"""Distance distribution only. Laser geometry fixed, include both axial wave packets."""
from pi70_spacing import CFG, np, save, OUT
from scipy.constants import h, hbar, atomic_mass, Boltzmann
from scipy.integrate import quad
from scipy.special import ndtri
from scipy.stats import qmc, ncx2
from scipy.optimize import brentq

def widths(*,config=CFG,time_us=.335142863/2):
    m=86.90918053*atomic_mass
    cfg=config['trap']
    waist=cfg['waist']
    zr=np.pi*waist**2/cfg['wavelength']
    omega=np.sqrt(h*1e6*cfg['depth']/m)*np.array([2/waist,2/waist,2**.5/zr])
    temperature=np.array([config['T_radial_uK']]*2+[config['T_axial_uK']])*1e-6
    energy=hbar*omega*1e6/2
    vel=np.sqrt(energy/np.tanh(energy/(Boltzmann*temperature))/m)
    t=time_us
    return np.sqrt(2*((vel/omega)**2+(t*vel)**2))
sx,sy,sz=widths()
assert sx==sy
def cdf(r,d,*,sx=sx,sz=sz):
    # At fixed z, R_xy^2 / sx^2 is noncentral chi-square with 2 d.o.f.
    return quad(lambda z:np.exp(-.5*(z/sz)**2)*ncx2.cdf((r*r-z*z)/sx**2,2,(d/sx)**2),
        0,r,epsabs=1e-14,epsrel=1e-11)[0]*np.sqrt(2/np.pi)/sz

def run(lo=3.2,hi=4.2):
    draws=ndtri(qmc.Sobol(3,scramble=True,seed=70707).random_base2(19)).T
    x,y,z=draws*widths()[:,None]
    result=[]
    for d in (2.5,2.9,3.,3.1,3.2,3.25,3.3,3.35,3.4,3.45,3.5,3.6,3.7,3.8):
        r=np.sqrt((d+x)**2+y*y+z*z)
        angle=np.degrees(np.arctan2(np.hypot(y,z),d+x))
        exact={key:brentq(lambda q:cdf(q,d)-f,1.,6.) for key,f in
              [('p01',.01),('p05',.05),('p50',.50),('p95',.95),('p99',.99)]}
        assert abs(exact['p05']-np.percentile(r,5))<.001
        row=dict(d_um=d,mean_R_um=r.mean(),**exact,theta50_deg=np.percentile(angle,50),
                 theta95_deg=np.percentile(angle,95),lo_um=lo,hi_um=hi,
                 p_below_lo=cdf(lo,d),p_above_hi=1-cdf(hi,d),p_inside=cdf(hi,d)-cdf(lo,d),p_3p5_to_4p2=cdf(4.2,d)-cdf(3.5,d),
                 sigma_dx=sx,sigma_dz=sz)
        for val in [2.513,2.5423,2.88,2.9,2.94,3.,3.1,3.1332223,3.2,3.3,3.3927958,3.4,3.5]:
            row['p_below_'+str(val)]=cdf(val,d)
        result.append(row)
        print(d,*[round(row[q],6) for q in ['p01','p05','p95','p99','p_below_lo','p_above_hi','theta50_deg','theta95_deg']])
    save('thermal.csv',result)
if __name__=='__main__':run()
