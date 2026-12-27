"""Convergence checks for the resolved gate and paired phase trajectories."""
from cz108_noise import *
from itertools import product
from laser_noise import response

def gh(job):
    name,r,order,n=job
    nodes,weight=np.polynomial.hermite.hermgauss(order)
    nodes*=np.sqrt(2)
    weight/=np.sqrt(np.pi)
    v=np.zeros(len(KEY))
    for i,j,k in product(range(order),repeat=3):
        if nodes[j]<-1e-10:continue
        a=SD/np.sqrt(2)
        d=(a*(nodes[i]+nodes[j]),a*(nodes[i]-nodes[j]))
        v+=weight[i]*weight[j]*weight[k]*(2 if nodes[j]>1.e-10 else 1)*solve(
             name,r,n,delta=d,ir=SIG_IR*nodes[k])
    ref=curve(name,'total')(r)
    return dict(name=name,r_um=r,n=n,order=order,ppm=v[0],map_ppm=ref[0],
                difference_ppm=v[0]-ref[0],loss_diff_ppm=(v[1:3]-ref[1:3]).sum(),
                lg_diff_ppm=v[3]-ref[3])

def check_mid(job):
    name,r=job
    v=solve(name,r)
    ref=curve(name,'quiet')(r)
    return dict(name=name,r_um=r,difference_ppm=v[0]-ref[0],infidelity=v[0])

def phase_pair(job):
    name,idx=job
    r=[2.4,2.5,2.7,2.8,3.,3.15,3.22,3.4][idx%8]
    edge,p,_=params(name)
    t=wave(setting(edge),p,N)[0]
    ps=np.vstack([np.zeros_like(FB),np.zeros_like(FB),BLUES[1],BLUES[1]])
    z=gaussian_trace(t,FB,ps,81287+idx)
    # Same realization of both phase traces, offsets and fields at each R and at D.
    db=SIG_B*(1 if idx%2 else -1)
    sign=(-1)**(idx//8)
    ir=SIG_IR*sign
    a=SD/np.sqrt(2)
    det=(a*(1+sign),a*(1-sign))
    def inc(r,det,db,ir):
        v=np.zeros((4,N))
        v[1]=ir
        q=[solve(name,r,db=db,delta=det,laser=fields(v+k*z,EXTRA)) for k in [1,0,-1]]
        return .5*(q[0]+q[2])-q[1]
    first=inc(r,det,db,ir)
    ref=inc(D,(0.,0.),0.,0.)
    return dict(name=name,i=idx,r_um=r,phase_ppm=first[0],nominal_ppm=ref[0],
                change_ppm=first[0]-ref[0],loss_change_ppm=(first[1:3]-ref[1:3]).sum())

def check():
    with ProcessPoolExecutor(8) as pool:
        rs_check=[2.5,2.8,3.,3.16,3.2] if LEVEL==53 else [2.194,2.5,2.78,3.02,3.18]
        gh_jobs=[(name,r,q,n) for name in NAMES for r in rs_check
                  for q,n in [(3,320),(2,640)]]
        save(OUT/'convergence.csv',list(pool.map(gh,gh_jobs)))
        for name in NAMES:
            rs=.5*(radii()[1:]+radii()[:-1])
            xs=[r for r in rs if (2.725<r<2.85) or (3.04<r<3.34) or (2.33<r<2.58)]
            if LEVEL==70: xs+=[r for r in rs if 2.176<r<2.218]
            rows=list(pool.map(check_mid,[(name,r) for r in xs]))
            save(OUT/(name+'_interpolation.csv'),rows)
        save(OUT/'phase_validation.csv',list(pool.map(phase_pair,
             [(name,i) for name in NAMES for i in range(16)])))
    for name in NAMES:
        edge,p,_=params(name)
        phase=np.sum(response(setting(edge),p,N,FB,EXTRA)[2:]*weights(FB,BLUES[1]))*1e6
        n=noise(name)
        print(name, 'coherent phase filter',phase,'full Lindblad',n['phase420'][0]+n['phase1013'][0])

if __name__=='__main__':
    check()
