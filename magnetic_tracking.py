"""Ideal two-photon frequency tracking at the same magnetic operating point."""
from magnetic_static import B0,N,P,Z,F0,LASER,OUT,ROOT,np,save,setup,channel,metrics,transition,ProcessPoolExecutor,product
from laser_noise import Fields
from magnetic_response import propagate


def tracked(db):
    s=setup(B0,db/1000)
    # Shift the IR carrier by the measured bare resonance change. Pulses and Z fixed.
    shift=transition(s.applied)-transition(B0)
    f=leak=0.
    for i,j,k in product([-1.,1.],repeat=3):
        if i>j:
            continue
        rho,_=channel(s,P,N,(i,j,k),laser=Fields(ir_frequency=-shift))
        m=metrics(rho,Z)
        assert m['trace_error']<1e-8 and m['choi_min']>=-1e-8
        w=(1+(i!=j))/8
        f+=w*m['fidelity']
        leak+=w*m['leakage']
    return dict(offset_mG=db,IR_adjust_kHz=shift*1000,CZ_pct=100*(f-LASER),
                extra_ppm=(F0+LASER-f)*1e6,leakage_pct=leak*100)


def differences(db):
    f=propagate(0.,0.)
    def sym(x,y):
        return 1e6*(f-.5*(propagate(x,y)+propagate(-x,-y)))
    common=sym(db,db)
    opposite=sym(db,-db)
    return dict(rms_mG=db,common_ppm=common,opposite_ppm=opposite,
                independent_ppm=.5*(common+opposite),one_site_ppm=sym(db,0.))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(7) as pool:
        rows=list(pool.map(tracked,[-100.,-30.,-10.,0.,10.,30.,100.]))
        save(OUT/'tracking.csv',rows)
        save(OUT/'sites.csv',list(pool.map(differences,[1.,3.,5.,10.,20.,30.,50.])))
    print(rows)
