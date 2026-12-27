"""Post-process static spectra only. Compare gaps with bare and projected couplings."""
from pi70_screen import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(file):
    with (OUT/file).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
def data(name):
    return np.genfromtxt(OUT/(name+'.csv'),names=True,delimiter=',',encoding='utf-8-sig')
def check():
    summaries=read('models.csv')
    assert len(summaries)==len(options)
    out=[]
    for r in summaries:
        tag=r['model']
        a=data(tag)
        w=a['weight']
        e=a['delta_laser_MHz']
        assert abs(w.sum()-1)<1.e-8
        np.testing.assert_allclose(a['gap_main_MHz'],abs(e-e[w.argmax()]),atol=1e-6)
        np.testing.assert_allclose(a['laser_ratio'],abs(e)/F,atol=1e-8)
        rho=a['laser_ratio']/np.sqrt(2*w.clip(1e-30))
        j=rho.argmin()
        out.append(dict(model=tag,n_states=len(e),nearest_MHz=r['nearest_MHz'],
            nearest_weight_pct=100*float(r['nearest_w']),nearest_ratio=r['nearest_over_Omega'],
            min_ratio_to_projected=rho[j],at_MHz=e[j],at_weight_pct=100*w[j],
            main_neighbor_gap_MHz=r['main_gap_MHz'],main_neighbor_ratio=r['main_gap_over_Omega'],
            main_neighbor_weight_pct=100*float(r['main_neighbor_w'])))
    save('screening.csv',out)
    for tag in ['DD','QQ_n4l4']:
        q=data(tag+'_distance')
        assert len(q)==326
        r=q[np.argmin(abs(q['R_um']-D))]
        expected=next(v for v in out if v['model']==tag)
        assert abs(r['nearest_MHz']-float(expected['nearest_MHz']))<1e-4
        # Direct PairInteraction checks at the nearest crossing & displaced point.
        roots=read(tag+'_crossings.csv')
        root=min(roots,key=lambda a: abs(D-float(a['R_um'])))
        matrix,i,*_=build(*options[tag])
        for distance in [float(root['R_um']),2.42,2.70]:
            e,u=eigh(matrix(distance))
            j=np.argmin(abs(e))
            if distance==float(root['R_um']):
                assert abs(e[j])<1.e-4
                assert abs(u[i,j]**2-float(root['weight']))<1.e-5
            else:
                nearest=q[np.argmin(abs(q['R_um']-distance))]
                assert abs(e[j]-nearest['nearest_MHz'])<1.e-4
        print(tag,'direct checks OK',flush=True)

def plot():
    ink='#18384c'
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.5,
        'axes.unicode_minus':False,'axes.edgecolor':'#c6d0db','text.color':ink,
        'xtick.color':'#506878','ytick.color':'#506878','axes.labelcolor':ink,
        'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10.5,5.0))
    fig.subplots_adjust(left=.098,right=.96,top=.76,bottom=.23)
    fig.text(.048,.91,'70S 双原子能谱  |  距激光共振最近的能级',fontsize=16,weight='bold')
    fig.text(.05,.834,'磁场 10.8 G，平行于原子连线      Ω / 2π = 4.603 MHz      虚线为标称间距 2.500 μm',color='#506878')
    ax.axhspan(0,1,color='#efbe96',alpha=.41)
    ax.axvline(2.5,ls='--',color='#647b8e',lw=1.1)
    for tag,col,lbl in [('DD','#315fb5','偶极相互作用，289 态'),('QQ_n4l4','#007f6a','含四极项，1716 态')]:
        v=data(tag+'_distance')
        ax.plot(v['R_um'],v['nearest_ratio'],color=col,lw=2,label=lbl)
        row=v[np.argmin(abs(v['R_um']-D))]
        y=row['nearest_ratio']
        ax.scatter(D,y,color=col,s=38,edgecolor='white',zorder=4)
        ax.annotate(f'{y:.2f}',(D,y),xytext=(-32,6 if tag!='DD' else -12),textcoords='offset points',color=col,weight='bold')
        root=min(read(tag+'_crossings.csv'),key=lambda r:abs(float(r['R_um'])-D))
        r=float(root['R_um'])
        ax.scatter(r,0,color=col,s=32,zorder=5,clip_on=False)
        ax.text(r-.002,.43,f'{r:.4f}',color=col,fontsize=9,ha='right')
    ax.set(xlim=(2.46,2.585),ylim=(0,20),xlabel='实际原子间距 R（μm）',ylabel='最近能级的失谐幅度 / 拉比频率')
    ax.set_yticks([0,1,5,10,15,20])
    ax.grid(axis='y',alpha=.18)
    ax.legend(frameon=False,loc='upper center',ncol=2,fontsize=9)
    fig.text(.048,.049,'浅色区为失谐小于 1 倍拉比频率。曲线逐点选最近能级，可能切换分支。交点依赖基底截断，仅供筛查。',fontsize=10,color='#506878')
    fig.savefig(OUT/'gaps.png',dpi=140)
    plt.close(fig)
if __name__=='__main__':
    check()
    plot()
