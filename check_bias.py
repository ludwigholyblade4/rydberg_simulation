"""Convergence, fixed-laser scan and extra noise checks. Run after bias_field.py."""
from bias_field import (S,P,N,ROOT,OUT,B0,setup,read,save,average,laser_cost,fidelity,
                        coherent,transition,slope,clock,split,t2,columns,ProcessPoolExecutor,np,json)
from scipy.constants import physical_constants as c,e,h,m_e
from scipy.optimize import brentq


def arc_check():
    from arc import Rubidium87
    atom=Rubidium87()
    r,y,*_=atom.radialWavefunction(0,.5,.5,atom.getEnergy(53,0,.5)/27.211386,.1,8000,.01)
    r2=np.trapezoid(y*y*r*r,r)/np.trapezoid(y*y,r)
    return e**2*c['Bohr radius'][0]**2*r2/(12*m_e*h)*1e-8


def crosscheck(par):
    b,db,n,order=par
    z=coherent(setup(b),P,N)['z_rad']
    s=setup(b,db*.001)
    return dict(field_G=b,drift_mG=db,steps=n,order=order,
                background_pct=100*average(s,P,z,n,order),
                coherent_pct=100*fidelity(s,P,z,n))


def leakage(b):
    s=setup(b)
    m=columns(s,P,384)
    pr=(np.abs(m)**2).mean(axis=1).reshape(7,7)
    return dict(B_G=b,split_MHz=split(b),
                neighbor_ppm=(pr[6].sum()+pr[:6,6].sum())*1e6,
                target_ppm=(pr[5].sum()+pr[:5,5].sum()+pr[6,5])*1e6)


def drift(job):
    d,z,base,ideal=job
    s=setup(B0,d/1000)
    co=fidelity(s,P,z,N)
    return dict(drift_mG=d,offset_kHz=1e3*(transition(s.applied)-transition(B0)),
                coherent_pct=co*100,CZ2_estimated_pct=base+100*(co-ideal))


def summarize():
    ref=next(r for r in read(OUT/'scan.csv') if float(r['B_G'])==B0)
    z,ideal=float(ref['z_rad']),float(ref['fidelity'])
    check=read(OUT/'checks.csv')
    result={'dia_Hz_G2':arc_check(),'rabi_MHz':S.f,'bare_MHz_G':(transition(B0+.001)-transition(B0-.001))/.002,
            'dressed_MHz_G':slope(B0),'clock_kHz_G':(clock(B0+.001)-clock(B0-.001))*5e5,
            'clock_B_only_ms_10mG':np.sqrt(2)/(2*np.pi*(clock(B0+.001)-clock(B0-.001))*5000)}
    for ppm in [1,10,100,1000]:
        def loss(sigma):
            return 1e6*(ideal-np.mean([fidelity(setup(B0,k*sigma*.001),P,z,N) for k in (-1,1)]))
        result['rms_mG_%dppm'%ppm]=brentq(lambda x:loss(x)-ppm,0,80)
    result['rms_mG_T2_5us']=brentq(lambda x:t2(B0,x)-5,0,50)
    result['rms_mG_T2_99pct']=brentq(lambda x:t2(B0,x)-.99*t2(B0),0,50)
    ch=np.array([float(r['background_pct']) for r in check[4:]])
    result['exact_extra_30mG_ppm']=(float(ref['background_pct'])-ch[1:3].mean())*1e4
    print(result)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    rows=read(OUT/'scan.csv')
    ref=next(r for r in rows if float(r['B_G'])==B0)
    z,base,ideal=map(float,[ref['z_rad'],ref['CZ2_pct'],ref['fidelity']])
    with ProcessPoolExecutor(6) as pool:
        checks=[(B0,0,1280,2),(B0,0,640,3),(4.,0,1280,2),(20.,0,1280,2)]
        checks += [(B0,m,640,2) for m in [-100,-30,30,100]]
        jobs=[pool.submit(crosscheck,c) for c in checks]
        fields=np.linspace(2,30,113)
        save(OUT/'leakage.csv',list(pool.map(leakage,fields)))
        ds=np.unique(np.r_[np.linspace(-250,250,101),-1.,1.])
        save(OUT/'drift.csv',list(pool.map(drift,[(d,z,base,ideal) for d in ds])))
        check=[j.result() for j in jobs]
        save(OUT/'checks.csv',check)
    summarize()
