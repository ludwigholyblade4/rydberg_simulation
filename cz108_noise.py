"""Deterministic spectral covariance modes, static-noise checks and edge controls."""
from cz108_average import *

def modes(name,k,n=N):
    edge,p,_=params(name)
    t=wave(setting(edge),p,n)[0]
    if k<2:
        f=FREQ
        psd=SPEC[k]*(.005/.002 if k==1 else 1.)**2
        basis=np.exp(1j*TAU*.5e-6*(t[1:]+t[:-1])[:,None]*f)
    else:
        f=FB
        psd=BLUES[1]
        basis=np.diff(np.exp(1j*TAU*1.e-6*t[:,None]*f),axis=0)/(TAU*t[1])
    q=(basis*weights(f,psd))@basis.conj().T
    e,v=np.linalg.eigh(q.real)
    keep=e>e.sum()*1.e-9
    return (v[:,keep]*np.sqrt(e[keep])).T, float(e[keep].sum()/e.sum())

def evaluate(job):
    name,k,z=job
    if k=='static':
        args=dict(e=z!='coherent',rdec=z=='both')
        if z=='r_only':args=dict(e=False,rdec=True)
        return solve(name,**args)
    if k=='field':
        return solve(name,db=z*SIG_B)
    if k=='ir':
        return solve(name,ir=SIG_IR*z)
    if k=='local':
        return solve(name,delta=(.01*np.sqrt(2)*z,0.))
    return solve(name,laser=fields(z,EXTRA))

def modes_table(pool,name,full=True):
    steps=['coherent','e_only','r_only','both']
    jobs=[(name,'static',v) for v in steps]
    items=[]
    for typ in ['field','ir','local']:
        for sign in (-1,1): jobs.append((name,typ,sign))
        items.append((typ,1,1.))
    for k in ([2,3,0,1] if full else [2,3]):
        v,ret=modes(name,k)
        for a in v:
            b=np.zeros((4,N))
            b[k]=a
            jobs.extend([(name,k,b),(name,k,-b)])
        items.append((['blueRIN','irRIN','phase420','phase1013'][k],len(v),ret))
    results=np.array(list(pool.map(evaluate,jobs)))
    quiet=results[3]
    data=[dict(name=name,source=key,modes=1,fraction=1.,**packed(row)) for key,row in zip(steps,results[:4])]
    j=4
    for typ,num,ret in items:
        v=symmetrical((results[j:j+2*num]-quiet).sum(axis=0)*.5)
        j+=2*num
        data.append(dict(name=name,source=typ,modes=num,fraction=ret,**packed(v)))
    assert j==len(jobs)
    for row in data[4:]: row['F_pct']=''  # These are increments, not gate fidelities.
    save(OUT/(name+'_noise.csv'),data)
    print(name,[(r['source'],r['modes'],round(r['infidelity'],3)) for r in data],flush=True)

def run():
    with ProcessPoolExecutor(8) as pool:
        for name in NAMES: modes_table(pool,name)

def readv(r):
    return np.array([float(r[k]) for k in KEY])

def noise(name):
    return {r['source']:readv(r) for r in read(OUT/(name+'_noise.csv'))}

def noisesummary():
    for name in NAMES:
        x=noise(name)
        print(name,x['both'][0],x['phase420'][0],x['phase1013'][0],x['field'][0])

if __name__=='__main__':
    run()
    noisesummary()
