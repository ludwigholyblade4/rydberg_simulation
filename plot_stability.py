"""Make a four-panel summary of the stability requirements."""
from magnetic_static import OUT,np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def load(name):
    return np.genfromtxt(OUT/(name+'.csv'),delimiter=',',names=True,encoding='utf-8-sig')

def main():
    r=load('gaussian')
    s=load('samples')
    k=load('response')
    tr=load('tracking')
    limits=load('limits')
    blue,teal,red,ink,gray='#2854ae','#00796f','#ba4a24','#193549','#526b7a'
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
        'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
        'axes.edgecolor':'#b8c6cd','axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,2,figsize=(11.7,8.3))
    fig.subplots_adjust(top=.85,bottom=.123,left=.085,right=.971,hspace=.55,wspace=.233)
    fig.text(.041,.936,'磁场稳定性如何影响双比特 CZ 门',fontsize=18,weight='bold')
    fig.text(.041,.897,'⁸⁷Rb  53S     /     8.5 G     /     Ω/2π = 4.603 MHz     /     358 ns     /     无额外磁噪时，模型基准保真度 99.76125%',fontsize=10.5,color=gray)
    a,b,c,d=ax.flat
    for q,title in zip(ax.flat,['A   慢噪声越大，附加误差近似按平方增长','B   已知的静态偏移可以通过调频补偿',
                               'C   相同 RMS 下，不同噪声频率的影响','D   两原子间的磁场差会放大误差']):
        q.set_title(title,loc='left',color=ink,weight='bold',pad=11,fontsize=11)
        q.grid(axis='y',alpha=.22)
    a.loglog(r['rms_about_mean_mG'][1:],r['extra_ppm'][1:],'o-',color=blue,ms=4)
    a.set(xlim=(.8,115),ylim=(.15,5000),xlabel='纵向共模慢噪声 RMS (mG)',ylabel='附加门误差 (ppm)')
    for j in (1,3,5):
        x,y=limits['sigma_mG'][j],limits['budget_ppm'][j]
        a.plot([.8,x,x],[y,y,.15],':',lw=1,color=gray)
        a.scatter(x,y,color=red,s=22,zorder=3)
        a.annotate(f'{x:.2f} mG',(x,y),xytext=(-7,6),textcoords='offset points',ha='right',color=red)
    a.set_yticks([1,10,100,1000],['1','10','100','1000'])
    a.set_xticks([1,3,10,30,100],['1','3','10','30','100'])
    m=abs(s['offset_mG'])<=100
    p=np.argsort(s['offset_mG'][m])
    b.plot(s['offset_mG'][m][p],s['CZ_pct'][m][p],'o-',color=blue,ms=3,label='固定激光频率')
    b.plot(tr['offset_mG'],tr['CZ_pct'],'o-',color=teal,ms=4,label='理想红外调频补偿')
    b.set(xlim=(-105,105),ylim=(99.41,99.80),xlabel='相对 8.5 G 的静态偏移 (mG)',ylabel='估算 CZ 保真度 (%)')
    b.legend(loc='lower center',frameon=False,fontsize=9)
    x=k['Hz']/1e6
    c.plot(x,k['common']*100,lw=2.4,color=blue,label='总误差')
    c.plot(x,k['common_code']*100,lw=1.8,color=teal,label='计算子空间内')
    c.plot(x,k['common_leak']*100,lw=1.8,color=red,label='泄漏')
    c.set(xlim=(0,12),ylim=(0,34),xlabel='共模磁场噪声频率 (MHz)',ylabel='附加门误差 (ppm)')
    c.legend(loc='upper right',frameon=False,fontsize=9)
    vals=100*np.array([k['common'][0],k['independent'][0],k['opposite'][0]])
    bars=d.barh([2,1,0],vals,height=.50,color=[teal,blue,red])
    d.set_yticks([2,1,0],['同向等幅','互不相关','反向等幅'])
    d.set(xlim=(0,105),xlabel='附加门误差 (ppm)')
    d.grid(False)
    d.grid(axis='x',alpha=.16)
    d.bar_label(bars,fmt='%.1f',padding=5)
    fig.text(.042,.043,'A 为零均值高斯慢噪声。B 仅调整 1013 nm 激光频率。C 为随机初相正弦磁噪，D 为低频极限。C、D 均固定每个原子处的磁噪为 10 mG RMS。',color=gray,fontsize=9.2)
    fig.savefig(OUT/'stability.png',dpi=145)

if __name__=='__main__':
    main()
