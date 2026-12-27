"""Indicate whether a shorthand atomic label is unique in the field eigenbasis."""
from pi70_mixing import OUT,JOBS,options,pi,B,np,save,read
from collections import defaultdict

def label_table(tag,*,n=70,args=None):
    dn,l,win,order=options[tag] if args is None else args
    b=pi.BasisAtom('Rb',n=(n-dn,n+dn),l=(0,l),mode='exact')
    a=pi.SystemAtom(b).set_magnetic_field([0,0,B],unit='gauss')
    a.set_diamagnetism_enabled(True).diagonalize()
    ab=a.get_eigenbasis()
    coeff=ab.get_coefficients().tocsc()
    lookup=defaultdict(list)
    for j in range(ab.number_of_states):
        j0,j1=coeff.indptr[j:j+2]
        weights=abs(coeff.data[j0:j1])**2
        assert abs(weights.sum()-1)<1.e-7
        rank=np.argsort(-weights)[:2]
        label=ab.get_ket(int(coeff.indices[j0+rank[0]])).get_label()
        next_label=ab.get_ket(int(coeff.indices[j0+rank[1]])).get_label() if len(rank)>1 else ''
        lookup[label].append((j,weights[rank[0]],next_label,weights[rank[1]] if len(rank)>1 else 0))
    return lookup

def mark():
    rows=read(OUT/'components.csv')
    labels=[]
    for tag in JOBS:
        src=label_table(tag)
        used=set()
        for row in rows:
            if row['model']!=tag:continue
            for name in ('atom1','atom2'):
                k=row[name]
                assert k in src,k
                used.add(k)
                row[name+'_min_label_w']=min(q[1] for q in src[k])
                row[name+'_unique_majority']=len(src[k])==1 and src[k][0][1]>.5
        for k in sorted(used):
            for j,w,other,v in src[k]:
                labels.append(dict(model=tag,label=k,atomic_index=j,largest_w=w,next_label=other,next_w=v))
    save(OUT/'atom_labels.csv',labels)
    save(OUT/'components.csv',rows)
    vague=[r for r in rows if not (r['atom1_unique_majority'] and r['atom2_unique_majority'])]
    print('Checked',len(rows),'product components;',len(vague),'have ambiguous shorthand labels.',
          sorted({r['model'] for r in vague}))
if __name__=='__main__':mark()
