"""Static 53S comparison. Reuse the 70S field conventions and optical projections."""
from pi70_mixing import ROOT,pi,build,np,native,read,save,Path,F,B,json,sys,gc
from pi70_joint import analyse,metrics
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import eigh
from time import perf_counter

OUT=ROOT/'pi53'
RAW=OUT/'native'
RAW.mkdir(parents=True,exist_ok=True)
CFG=json.loads((ROOT/'cz108/config.json').read_text(encoding='utf8'))
assert CFG['rabi_MHz']==F and CFG['B_G']==B
T=next(float(q['duration_ns']) for q in read(ROOT/'cz108/design.csv') if q['name']=='edge60')/1.e3
MODELS={'Q25':(5,5,25,5),'D25':(5,7,25,3),'Q60':(5,5,60,5),
        'Q60s':(4,4,60,5),'D60':(5,7,60,3),'Dsmall':(3,3,25,3),
        'Q6':(6,5,25,5),'Q45':(5,5,45,5)}
SITES=[2.,2.5,3.,2.1,2.2,2.3,2.4,1.9,1.8,2.6,2.8,3.1,3.2]
JOBS={'Q25':SITES,'D25':SITES,'Q60s':[2.,2.5,3.,1.9,2.1,2.2,2.3,2.4],
      'Q60':[2.,2.5,3.,2.2], 'D60':[2.,2.5],'Q6':[2.,2.5]}
def stem(tag,r):return RAW/f'Rb53_{tag}_{r:.11f}'
def read_native(tag,r):
    with np.load(str(stem(tag,r))+'.npz',allow_pickle=False) as z:
        assert abs(float(z['r'])-r)<1.e-10 and z['tag']==tag and z['version']==pi.__version__
        assert abs(z['frequency']-F)<1.e-10 and abs(z['magnetic_field']-B)<1.e-10
        assert 2.e9<z['ref']<2.05e9
        return {k:z[k] for k in z.files}

def run(task):
    tag,radii=task
    missing=[r for r in radii if not Path(str(stem(tag,r))+'.npz').is_file()]
    if not missing:return
    args=MODELS[tag]
    _,i,ref,_,p,k=build(*args,n=53)
    for r in missing:
        native(tag,r,(i,ref,p,k),order=args[3],destination=stem(tag,r))
        z=read_native(tag,r)
        d,w=z['delta'],z['w']
        j=w.argmax()
        print('STAT',tag,round(r,7),len(d),int(sum(d<0)),*[round(float(q),7)
             for q in (d[abs(d).argmin()],d[j],w[j],1/np.linalg.norm(np.sqrt(w)/np.where(d==0,1.e-12,d)))],flush=True)
        gc.collect()
if __name__=='__main__':
    for tag in (sys.argv[1:] or JOBS):run((tag,JOBS[tag]))
