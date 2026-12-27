"""Static plots for the two pulse definitions and budget comparison."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from budget import PAPER_PERCENT, EXPERIMENT_PERCENT

INK,TEAL,AMBER,BLUE = "#17304a","#007c78","#c25b20","#4264a7"


def plot(out,traces,errors,fidelity):
    plt.rcdefaults()
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":[x for x in ["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"] if x in fonts],
                         "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":"#c2cbd5","text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                         "axes.unicode_minus":False,"axes.titleweight":"bold",
                         "axes.titlelocation":"left","legend.frameon":False,
                         "lines.linewidth":2,"grid.color":"#e1e7ec","axes.axisbelow":True})
    fig,axes = plt.subplots(3,2,figsize=(11.2,7.8),sharex="col",layout="constrained",
                            gridspec_kw={"height_ratios":[1,1.4,1]})
    for col,(title,d) in enumerate(zip(["文献参数  /  方形包络","有限阻塞校准  /  平滑边沿"],traces.values())):
        a,b,c = axes[:,col]
        t = d["time_ns"]
        a.set_title(f"{title}     {t[-1]:.1f} ns",pad=12)
        a.plot(t,d["phase_rad"],color=BLUE)
        a.set_ylabel("相位 (rad)",color=BLUE)
        right = a.twinx()
        right.plot(t,d["rabi_MHz"],color=AMBER,ls="--",lw=1.5)
        right.set(ylim=(-.3,d["rabi_MHz"].max()*1.15))
        right.set_ylabel("Ω / 2π (MHz)",color=AMBER)
        b.plot(t,d["P_r_from_10"],label="|10⟩ → |r0⟩",color=TEAL)
        b.plot(t,d["P_one_r_from_11"],label="|11⟩ → 单激发",color=BLUE)
        b.plot(t,d["P_11_from_11"],label="|11⟩ → |11⟩",color=AMBER,ls=":")
        b.legend(loc="upper center",ncol=3,fontsize=9,columnspacing=1)
        b.set(ylim=(-.02,1.23),ylabel="布居")
        c.plot(t,d["P_rr_from_11"]*1e6,color=TEAL)
        c.set(xlabel="时间 (ns)",ylabel="双激发布居 (ppm)")
        for ax in (a,b,c):
            ax.set_xlim(0,t[-1])
            ax.grid(axis="y")
    fig.savefig(out/"dynamics.png",dpi=155)
    plt.close(fig)

    fig,(a,b) = plt.subplots(1,2,figsize=(11,4.5),layout="constrained",
                             gridspec_kw={"width_ratios":[1.25,1]})
    labels = {"T2star":"准静态失谐","neighbor":"邻近里德堡态","T1":"里德堡衰减",
              "scattering_1":"散射 |1⟩","scattering_0":"散射 |0⟩","position":"位置涨落"}
    a.set_title("各误差源的独立贡献",pad=16)
    for i,key in enumerate(labels):
        lo,hi = PAPER_PERCENT[key]
        a.barh(i,errors[key]*100,height=.48,color=TEAL,label="本模型" if i==0 else None)
        a.plot([lo,hi],[i,i],lw=3,marker="D",ms=5,color=AMBER,
               label="论文模拟值或范围" if i==0 else None)
    a.set_yticks(range(len(labels)),labels.values())
    a.set_ylim(6,-.65)
    a.legend(loc="lower right",fontsize=9)
    a.set_xlabel("门误差 (%)")
    b.set_title("平均门保真度与全局随机基准测试",pad=16)
    b.axvspan(99.53,99.62,color="#e6edf6")
    b.scatter([fidelity],[0],marker="D",color=TEAL,s=55)
    for i,(x,dx) in enumerate(EXPERIMENT_PERCENT.values(),1):
        b.errorbar(x,i,xerr=dx,color=AMBER,fmt="o",capsize=5)
        b.annotate(f"{x:.2f} ± {dx:.2f}%",(x,i),xytext=(0,14),textcoords="offset points",ha="center")
    b.annotate(f"{fidelity:.3f}%",(fidelity,0),xytext=(0,14),textcoords="offset points",ha="center")
    b.set_yticks([0,1,2],["本模型","20 原子","60 原子"])
    b.set(xlim=(min(99.43,fidelity-.05),max(99.64,fidelity+.05)),ylim=(2.6,-.7),
          xlabel="保真度 (%)   ·   阴影为论文模拟范围")
    b.locator_params(axis="x",nbins=5)
    b.ticklabel_format(axis="x",useOffset=False)
    for ax in (a,b):
        ax.grid(axis="x")
    fig.savefig(out/"comparison.png",dpi=155)
    plt.close(fig)
