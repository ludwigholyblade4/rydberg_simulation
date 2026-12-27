"""Convergence and independent rare-event checks for the single-atom prediction."""
from ramsey53 import (c, np, DEST, SITES, TP, TIME, motion, response, contrast,
                      crossing, phase_filter)
from cz53_ramsey import escape_angles

def run():
    base=response()
    finer=response(n=384,orders=(6,4,4))
    phase_delta=np.max(abs(phase_filter()-phase_filter(500.,384)))
    checks=[]
    for row in c.read(DEST/'summary.csv'):
        key=row['key']
        trap=SITES[row['site']]
        temp=int(row['T_uK'])
        m,p,_=motion(key)
        x,y=contrast(m[0],base),contrast(m[0],finer)
        t0=crossing(x)
        assert abs(t0-float(row['raw_us']))<1.e-9
        flight=2*TP+np.array([1.4,t0,5.])
        # Integrate the relative azimuth analytically, then sample a broader
        # Gaussian and reweight its tails. No fitted Ramsey width is used.
        loss=100*np.stack([escape_angles(trap,trap.widths(temp),temp,flight,17,1212+i)
                           for i in range(5)])
        means=loss.mean(0)
        se=loss.std(0,ddof=1)/np.sqrt(len(loss))
        result=dict(key=key,coarse_T2_us=t0,fine_T2_us=crossing(y),
                    change_ns=(crossing(y)-t0)*1e3,max_contrast_change=np.max(abs(x-y)),
                    phase_max_change=phase_delta)
        for k,mu,s in zip(('1p4us','T2','5us'),means,se):
            result['loss_'+k+'_pct']=mu
            result['SE_'+k+'_pct_points']=s
        result['joint_loss_T2_pct']=float(row['loss_at_raw_T2_pct'])
        print(key,'change (ns)',result['change_ns'],'loss (%)',means,flush=True)
        checks.append(result)
    c.save(DEST/'validation.csv',checks)

if __name__=='__main__':run()
