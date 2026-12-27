"""Compare the 53S and 70S data with fixed drives and a new phase calibration."""
from run8 import ROOT,np,save
from laser_analysis import read
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

OUT=ROOT/'cz108_70S'
BASE=ROOT/'cz108'
ink='#15364c'
blue='#365dac'
jade='#007e71'
gray='#54697a'
gold='#b45228'
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.4,
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd6de',
    'xtick.major.size':0,'ytick.major.size':0,'axes.labelpad':6,'legend.frameon':False,
    'legend.fontsize':9.5,'axes.unicode_minus':False})
def export_comparison():
    base={r['name']:r for r in read(BASE/'summary.csv')}
    ref={(r['name'],r['source']):r for r in read(BASE/'budget.csv')}
    rows=[]
    for q in read(OUT/'summary.csv'):
        key=q['name']
        old='edge60' if key=='same60' else key
        row=dict(waveform=key,F53_pct=base[old]['F_pct'],F70_pct=q['F_pct'],
            gain_ppm=1e4*(float(q['F_pct'])-float(base[old]['F_pct'])))
        for field in ['loss_ppm','leakage_ppm','Pauli_probability_ppm','Pauli_Haar_ppm']:
            row['n53_'+field]=base[old][field]
            row['n70_'+field]=q[field]
        rows.append(row)
    save(OUT/'compare_summary.csv',rows)
    rows=[]
    for r in read(OUT/'budget.csv'):
        key=r['name']
        prev=ref[('edge60' if key=='same60' else key,r['source'])]
        rows.append(dict(waveform=key,source=r['source'],error_53S_ppm=prev['error_ppm'],
             error_70S_ppm=r['error_ppm'],reduction_ppm=float(prev['error_ppm'])-float(r['error_ppm'])))
    save(OUT/'compare_budget.csv',rows)

def draw():
    export_comparison()
    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12.6,9.3),gridspec_kw={'height_ratios':[.85,1.]})
    fig.subplots_adjust(left=.128,right=.963,top=.818,bottom=.131,wspace=.356,hspace=.52)
    fig.text(.043,.94,'从 53S 到 70S 的 CZ 门对比',fontsize=19,weight='bold')
    fig.text(.044,.89,'10.8 G   /   2.5 μm   /   10 μK   /   300 K 环境   /   双光子峰值 4.603 MHz   /   失谐幅度 7.8 GHz   /   固定红外差分光移斜率',color=gray,fontsize=10.6)
    for ax,title in zip([a,b,c,d],['A    同条件下的平均保真度','B    70S 的激发波形','C    优化后各来源的平均门误差','D    优化后各错误类型的贡献']):
        ax.set_title(title,loc='left',pad=12,fontweight='bold',fontsize=12.1)
        ax.set_axisbelow(True)
        ax.grid(axis='y' if ax in [a,b] else 'x',color='#e3ebf0',lw=.8)
    for i,(folder,color) in enumerate([(BASE,blue),(OUT,jade)]):
        summary={r['name']:r for r in read(folder/'summary.csv')}
        budget=read(folder/'budget.csv')
        names=['original','initial20','edge60' if i==0 else 'same60','edge60']
        fs=[float(summary[k]['F_pct']) for k in names]
        xx=np.arange(4)+(2*i-1)*.19
        a.bar(xx,np.array(fs)-98.9,bottom=98.9,width=.35,color=color)
        for x,f in zip(xx,fs):
            a.text(x,f+.016,f'{f:.3f}',ha='center',va='bottom',color=color,fontsize=8.7)
        row=summary['edge60']
        e={q['source']:float(q['error_ppm']) for q in budget if q['name']=='edge60'}
        vals=[e['axial']+e['xy'],e['ir_static'],e['rydberg'],e['intermediate'],e['doppler'],e['phase420']+e['phase1013']]
        types=[float(row[k]) for k in ['loss_ppm','leakage_ppm','Pauli_Haar_ppm']]
        for ax,values,labels in [(c,vals,['三维位置','红外光强','里德堡衰减','6P 散射','径向多普勒','两束相噪']),
                                  (d,types,['原子丢失','泄漏','Pauli'])]:
            y=np.arange(len(values))+(2*i-1)*.175
            ax.barh(y,values,height=.3,color=color)
            ax.set_yticks(range(len(values)),labels)
            for j,v in zip(y,values):
                ax.text(v+48,j, f'{v:.0f}' if v>=10 else f'{v:.1f}',color=color,va='center',fontsize=9.5)
    a.set_xticks(range(4),['原始方波','早期 20 ns','沿用 53S\n60 ns 波形','各自优化\n60 ns 波形'])
    a.tick_params(axis='x',pad=8,labelsize=9.1)
    a.set(ylim=(98.9,99.77),ylabel='CZ 保真度（%）')
    a.yaxis.set_major_locator(MultipleLocator(.2))
    phase=b.twinx()
    for name,col,ls in [('original',gray,'--'),('edge60',jade,'-')]:
        wave=np.genfromtxt(OUT/(name+'_waveform.csv'),delimiter=',',encoding='utf-8-sig',names=True)
        t=wave['t_mid_ns']
        b.plot(np.r_[0,t,2*t[-1]-t[-2]],np.r_[0,wave['env'],0],lw=1.8,color=col,ls=ls)
        if name=='edge60':
            phase.plot(t,wave['cos_phase_rad'],color=gold,lw=1.8)
    b.set(xlim=(-5,342),ylim=(-.035,1.2),xlabel='门内时间（ns）',ylabel='归一化场幅度')
    phase.set(ylim=(-.85,.93),ylabel='余弦相位（rad）')
    phase.tick_params(axis='y',colors=gold)
    phase.yaxis.label.set_color(gold)
    b.text(19,1.072,'原方波',color=gray,fontsize=9.6)
    b.text(193,1.072,'优化包络',color=jade,fontsize=9.6)
    phase.text(197,-.60,'优化相位',color=gold,fontsize=9.4)
    for ax,limit in [(c,2830),(d,3510)]:
        ax.invert_yaxis()
        ax.set_xlim(0,limit)
        ax.set_xlabel('平均门误差（ppm）')
    fig.legend(handles=[Patch(color=blue,label='53S'),Patch(color=jade,label='70S')],loc='upper right',bbox_to_anchor=(.957,.976),ncol=2,fontsize=11)
    fig.text(.046,.045,'按有效范德瓦耳斯模型计算。图 C 省略小于 1 ppm 的控制残差、磁噪及重捕获项。图 D 的 Pauli 贡献等于非恒等 Pauli 概率的 4/5。',color=gray,fontsize=10.3)
    fig.savefig(OUT/'comparison.png',dpi=146,facecolor='white')
    plt.close(fig)
if __name__=='__main__': draw()
