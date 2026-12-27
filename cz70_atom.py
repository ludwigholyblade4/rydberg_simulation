"""ARC and PairInteraction inputs for the fixed 10.8 G, 70S comparison."""
from run8 import ROOT, save, json, np
from scipy.constants import physical_constants as c,e,h,m_e
from atoms import spectrum
from arc import Rubidium87

OUT=ROOT/'cz108_70S'
def dia(rb,n):
    r,y,*_=rb.radialWavefunction(0,.5,.5,rb.getEnergy(n,0,.5)/27.211386,.1,3.5*n*n,.01)
    r2=np.trapezoid(y*y*r*r,r)/np.trapezoid(y*y,r)
    return e*e*c['Bohr radius'][0]**2*r2/(12*m_e*h)*1e-14

def atomdata():
    OUT.mkdir(exist_ok=True)
    rb=Rubidium87()
    rows,info=spectrum(70,2.5)
    d53=rb.getDipoleMatrixElement(6,1,1.5,1.5,53,0,.5,.5,-1)
    d70=rows[1]['dipole_ea0']
    info.update(RHFS_MHz=37100/(70-3.131252136)**3,DIA_MHz_G2=dia(rb,70),
        IR_dipole_ratio=abs(d70/d53),IR_intensity_ratio=float((d53/d70)**2),
        IR_freq_diff_GHz=rows[1]['freq_GHz']-rb.getTransitionFrequency(6,1,1.5,53,0,.5)/1.e9,
        lifetime_check_us=rb.getStateLifetime(70,0,.5,temperature=300,includeLevelsUpTo=140)*1e6)
    print(info,flush=True)
    save(OUT/'transitions.csv',rows)
    (OUT/'atom.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
if __name__=='__main__': atomdata()
