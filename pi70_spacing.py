"""Static Rb 70S pair spectrum for R parallel to B. No pulse or gate model."""
from pi70_screen import ROOT, F, B, D, CFG, options, build, record, pi, np, csv, json, eigh, brentq
from scipy.linalg import cholesky, LinAlgError
from scipy.sparse.linalg import eigsh
from concurrent.futures import ProcessPoolExecutor
import sys
from time import perf_counter

OUT=ROOT/'pi70_spacing'
OUT.mkdir(exist_ok=True)
options.update(DD_n5l5=(5,5,25,3),DD_n5l6=(5,6,25,3),DD_n5l7=(5,7,25,3),
               QQ_n5l4_30=(5,4,30,5),QQ_n6l4=(6,4,25,5),QQ_n7l3=(7,3,25,5),QQ_n5l5=(5,5,25,5),QQ_n8l3=(8,3,25,5))
TAGS=['QQ_n4l4','QQ_n5l4','QQ_n4l5','QQ_n4l4_30','DD']
POINTS=[2.5,3.,3.1,3.2,3.3,3.4,3.5,4.,2.7,2.8,2.9,3.6,3.8,4.2]
def save(path,rows,fields=None):
    with (OUT/path).open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

class Static:
    def __init__(self,tag):
        self.tag=tag
        opt=options[tag]
        self.powers=np.r_[0,3:opt[3]+1]
        self.direct,self.i,self.ref,*_=build(*opt)
        nodes=np.linspace(2.1,4.6,len(self.powers))
        terms=np.stack([self.direct(r) for r in nodes])
        self.n=terms.shape[1]
        self.coeff=np.linalg.solve(np.stack([self.row(r) for r in nodes]),terms.reshape(len(nodes),-1))
        del terms
        self.v=np.random.default_rng(70).normal(size=self.n)
        self.err=float(np.max(np.abs(self.direct(3.)-self.ham(3.))))
        assert self.err < 1.e-5
        print(tag,self.n,'reconstruction',self.err,flush=True)
    def row(self,r):return (D/r)**self.powers
    def ham(self,r):return (self.row(r)@self.coeff).reshape(self.n,self.n)
    def near(self,r):
        h=self.ham(r)
        e,u=eigsh(h,k=6,sigma=1.e-6,v0=self.v,tol=1.e-10)
        assert np.max(np.abs(h@u-u*e))<1.e-4
        j=abs(e).argmin()
        return e[j],abs(u[self.i,j])**2,int((e<0).sum()),e
    def report(self,r):
        e,u=eigh(self.ham(r),check_finite=False,overwrite_a=True)
        w=abs(u[self.i])**2
        assert abs(w.sum()-1)<1e-9
        line=record(self.tag,r,e,w)
        j=np.argmin(abs(e)/np.sqrt(np.maximum(w,1e-60)))
        line.update(min_ratio=abs(e[j])/(F*np.sqrt(2*w[j])),limiting_MHz=e[j],limiting_w=w[j],
                    B_eff_MHz=np.sum(w/e**2)**(-.5),n_negative=int((e<0).sum()),check_MHz=self.err)
        print(self.tag,r,*[round(float(line[key]),5) for key in
              ('nearest_MHz','nearest_w','main_MHz','main_w','main_gap_MHz','min_ratio','B_eff_MHz','n_negative')],flush=True)
        return line

def points(tag):
    t=perf_counter()
    s=Static(tag)
    lines=[]
    radii=POINTS if tag in TAGS else [3.,3.2,3.4,2.9,3.1,3.3,2.8,3.6]
    if tag.startswith('DD_n5'): radii=[3.2,3.4,3.6,3.5,3.3,3.1,3.,3.8]
    for r in radii:
        lines.append(s.report(r))
        save(tag+'_points.csv',sorted(lines,key=lambda l:l['R_um']))
    print(tag,round(perf_counter()-t,2),'seconds',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(points,sys.argv[1:] or TAGS))
