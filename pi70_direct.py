"""Direct static matrices at the old and proposed center separations."""
from pi70_spacing import *
def anchor(tag):
    matrix,i,*_=build(*options[tag])
    lines=[]
    for r in [3.7,2.5]:
        e,u=eigh(matrix(r),overwrite_a=True,check_finite=False)
        w=abs(u[i])**2
        assert abs(w.sum()-1)<1.e-8
        q=record(tag,r,e,w)
        q.update(B_eff_MHz=np.sum(w/e**2)**(-.5),min_ratio=np.min(abs(e)/(F*np.sqrt(2*np.maximum(w,1.e-60)))))
        print(tag,r,*[q[k] for k in ('nearest_MHz','nearest_w','main_MHz','main_w','B_eff_MHz','min_ratio')],flush=True)
        lines.append(q)
        save(tag+'_direct.csv',lines)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(anchor,['DD_n5l7','QQ_n5l5']))
