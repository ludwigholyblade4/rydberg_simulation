"""Add distance nodes for the warmer distribution without overwriting earlier scans."""
from cz53_lab import OUT, ProcessPoolExecutor, parallel, CSTEP, DSTEP, NODES, np
from cz53_ramsey import DEST,NAMES
EXTRA=[2.835,2.895,2.925,3.092,3.108,3.124,3.140,3.156,3.172,
       3.95,4.,4.1,4.15,4.25,4.3,4.4,4.45,4.55,4.6,4.75,5.,5.25,5.75,6.,6.25,6.5,7.]
def run():
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        for name in NAMES:
            with np.load(OUT/f'{name}_response.npz') as data:
                r,q,x,v=[data[k] for k in ('r','q','x','v')]
                assert np.array_equal(data['nodes'],NODES)
            rr=np.setdiff1d(EXTRA,r)
            xx=np.setdiff1d(EXTRA,x)
            newq=parallel(pool,name,[dict(r=t) for t in rr])
            newv=parallel(pool,name,[dict(r=t,common=u*CSTEP,diff=d*DSTEP)
                                      for t in xx for u,d in NODES]).reshape(len(xx),len(NODES),-1)
            ri,xi=np.argsort(np.r_[r,rr]),np.argsort(np.r_[x,xx])
            np.savez_compressed(DEST/f'{name}_response.npz',r=np.r_[r,rr][ri],
                  q=np.concatenate([q,newq])[ri],x=np.r_[x,xx][xi],
                  v=np.concatenate([v,newv])[xi],nodes=NODES)
            print(name,len(ri),len(xi),flush=True)
if __name__=='__main__':run()
