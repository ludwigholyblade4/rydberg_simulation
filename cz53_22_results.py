"""Average 2.2 um CZ channels and separate physical error sources from final outcomes."""
from cz53_22 import (D,N,OUT,NAMES,FIXED,c,sm,np,simpson,CubicSpline,readv,symmetrical,
                     control,setup,design,variants,distribution,lost,event,lru_cache)
from collections import defaultdict

TAGS=['original','edge60','cap25','edge60_fit','original_z','edge60_z','cap25_z']
LOSS= ('loss_ppm','leakage_ppm','Pauli_probability_ppm')
HAAR= ('loss_ppm','leakage_ppm','Pauli_Haar_ppm')
release=lru_cache(None)(lost)

def values(tag,mode,base=OUT):
    rows=c.read(base/f'{tag}_{mode}.csv')
    return np.array([float(row['r_um']) for row in rows]),symmetrical(np.array([readv(row) for row in rows]))

def integral(tag,d):
    T=design(tag.removesuffix('_z'))['duration_ns']*.001
    r,xy,full=distribution(d,T)
    def avg(y,pdf=full):
        return simpson(pdf[:,None]*y,x=r,axis=0)
    x,v=values(tag,'quiet')
    quiet=CubicSpline(x,v)
    q=quiet(r)
    sel=np.unique(np.r_[np.arange(0,len(x),2),len(x)-1])
    coarse=avg(CubicSpline(x[sel],v[sel])(r)-q)[0]
    inc={}
    checks={'quiet_halved_ppm':coarse}
    for mode in ['doppler','total']:
        y,u=values(tag,mode)
        delta=u-quiet(y)
        inc[mode]=CubicSpline(y,delta)(r)
        sel=np.unique(np.r_[np.arange(0,len(y),2),len(y)-1])
        checks[mode+'_halved_ppm']=avg(CubicSpline(y[sel],delta[sel])(r)-inc[mode])[0]
    qxy=avg(q,xy)
    q3=avg(q)
    dop=avg(inc['doppler'])
    all3=avg(q+inc['total'])
    sel=(r>=3.)
    mean=simpson(full*r,x=r)
    info=dict(name=tag,D_um=d,mean_um=mean,sd_um=np.sqrt(simpson(full*(r-mean)**2,x=r)),
              P_ge3_pct=100*simpson(full[sel],x=r[sel]),
              tail_ppm=simpson(full[sel]*(q+inc['total'])[sel,0],x=r[sel]),**checks)
    return quiet(d),qxy,q3,dop,all3,info

def baseline(tag):
    base=sm.OUT if tag=='cap25' else c.OUT
    summ=next(a for a in c.read(base/'summary.csv') if a['name']==tag)
    return base,summ

def old_check(tag):
    base,summ=baseline(tag)
    v0,_,_,_,all3,_=integral(tag,c.D)
    prev={r['source']:readv(r) for r in c.read(base/f'{tag}_noise.csv')}
    np.testing.assert_allclose(v0,prev['both'],atol=1e-5)
    v=all3+sum(prev[k] for k in ('field','phase420','phase1013'))
    esc=release(design(tag)['duration_ns']*.001)
    test=event((1-esc)*v,1.e6*esc)
    diffs={k:float(test[k])-float(summ[k]) for k in ('error_ppm',*HAAR)}
    print(tag,'recovered old budget, delta ppm',round(diffs['error_ppm'],4),flush=True)
    return dict(name=tag,reference_ppm=float(summ['error_ppm']),recalculated_ppm=test['error_ppm'],
                **{'diff_'+k:v for k,v in diffs.items()})

def aggregate(tag):
    name=tag.removesuffix('_z')
    info=design(name)
    T=info['duration_ns']*.001
    v0,xy,xyz,dop,all3,stats=integral(tag,D)
    noise={r['source']:readv(r) for r in c.read(OUT/f'{tag}_noise.csv')}
    np.testing.assert_allclose(noise['both'],v0,atol=1e-5)
    src=dict(control=noise['coherent'],intermediate=noise['e_only']-noise['coherent'],
        rydberg=v0-noise['e_only'],xy=xy-v0,axial=xyz-xy,doppler=dop,ir_static=all3-xyz-dop,
        field=noise['field'],phase420=noise['phase420'],phase1013=noise['phase1013'])
    v=sum(src.values())
    esc=release(T)
    final=(1-esc)*v
    b=event(final,1e6*esc)
    assert abs(sum(b[k] for k in HAAR)-b['error_ppm'])<1.e-5
    assert final[1:].min()>-1.e-6
    eprob=sum(b[k] for k in LOSS)
    meta=dict(name=tag,D_um=D,duration_ns=info['duration_ns'],z_rad=info['z_nominal_rad' if tag.endswith('_z') else 'z_rad'],
        F_pct=100-b['error_ppm']/1e4,**b,nonidentity_event_ppm=eprob)
    details=[]
    src['recapture']=-esc*v
    for key,vec in src.items():
        row=event(vec,1e6*esc if key=='recapture' else 0.)
        details.append(dict(name=tag,source=key,share_pct=100*row['error_ppm']/b['error_ppm'],**row))
    weights=dict(zip(c.LABELS,[1.e6-eprob,*final[4:]]))
    pauli=dict(name=tag,**weights)
    share=[]
    for label,p,h in zip(['loss','leakage','Pauli'],LOSS,HAAR):
        share.append(dict(name=tag,type=label,probability_ppm=b[p],share_of_events_pct=100*b[p]/eprob,
                          infidelity_ppm=b[h],share_of_infidelity_pct=100*b[h]/b['error_ppm']))
    split=[]
    for key,p in [('BBR',b['BBR_ppm']),('residual_R',b['residual_R_ppm']),('recapture',b['recapture_ppm']),
                  ('leakage',b['leakage_ppm']),*list(weights.items())[1:]]:
        alpha=.8 if key in c.LABELS else 1.
        split.append(dict(name=tag,type=key,probability_ppm=p,share_of_events_pct=100*p/eprob,
                 infidelity_ppm=alpha*p,share_of_infidelity_pct=100*alpha*p/b['error_ppm'],
                 share_of_pauli_pct=100*p/b['Pauli_probability_ppm'] if key in c.LABELS else ''))
    print(tag,round(meta['F_pct'],6),[round(float(q['error_ppm']),2) for q in details],
          [round(float(q['share_of_infidelity_pct']),2) for q in share],flush=True)
    return meta,details,pauli,share,split,stats

def report(tags=TAGS,directory=OUT):
    tables=defaultdict(list)
    for tag in tags:
        row,src,p,types,split,stats=aggregate(tag)
        tables['summary'].append(row)
        tables['budget'].extend(src)
        tables['pauli_ppm'].append(p)
        tables['types'].extend(types)
        tables['types_detail'].extend(split)
        tables['geometry'].append(stats)
    for tag in FIXED:
        if tag in tags:
            tables['baseline_check'].append(old_check(tag))
    for key,rows in tables.items(): c.save(directory/f'{key}.csv',rows)

if __name__=='__main__': report()
