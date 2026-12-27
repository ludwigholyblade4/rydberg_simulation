"""Replot the traces on common axes and show absolute losses, not a truncated fidelity bar."""
from phase_graphs import OUT,read
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ink="#1d354d"
cols=["#087c77","#c0541e"]


def main():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":10,
        "axes.titlecolor":ink,"axes.titlesize":12,"axes.titleweight":"bold",
        "axes.titlelocation":"left","axes.titlepad":12,"axes.labelcolor":ink,
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.edgecolor":"#c4cfd8","axes.axisbelow":True,"axes.unicode_minus":False,
        "text.color":ink,"xtick.color":ink,"ytick.color":ink,"legend.frameon":False})
    rows=read(OUT/"comparison.csv")
    fig=plt.figure(figsize=(11.3,7.3),layout="constrained")
    g=fig.add_gridspec(2,2,height_ratios=[1.35,1],width_ratios=[1.25,1])
    a=fig.add_subplot(g[0,:])
    b=fig.add_subplot(g[1,0])
    c=fig.add_subplot(g[1,1])
    d=np.loadtxt(OUT/"digitized.csv",skiprows=1,delimiter=",")
    a.set_title("两张图的相位噪声谱  /  统一纵坐标")
    a.axvspan(3e6,1e7,color="#e5edf5")
    for i,col in enumerate(cols):
        a.semilogx(d[:,0],d[:,i+1],color=col,label="图 "+str(i+1),lw=1.65)
    a.set(xlim=(1,2e7),ylim=(-148,-26),ylabel="相位噪声 (dB/Hz)",xlabel="偏移频率")
    a.set_xticks(10.**np.arange(8),["1 Hz","10 Hz","100 Hz","1 kHz","10 kHz","100 kHz","1 MHz","10 MHz"])
    a.text(np.sqrt(3e13),-44,"3–10 MHz",ha="center",va="top",fontsize=9)
    a.text(1e4,-57,"阴影频段贡献约 93% 的相噪门误差",ha="center")
    a.legend(loc="upper center",ncol=2)
    a.grid(axis="y",color="#dbe4e8")
    for ax,k,title,x in [(b,"phase_loss_ppm","CZ 门的额外误差","相位噪声损失 (ppm)"),
                          (c,"ramsey_shortening_ns","Ramsey 相干时间的缩短量","相对无相位噪声背景 (ns)")]:
        ax.set_title(title)
        ax.grid(axis="x",color="#dbe4e8")
        vals=[float(r[k]) for r in rows]
        ax.barh([1,0],vals,height=.42,color=cols)
        ax.set_yticks([1,0],["图 1","图 2"])
        ax.set(xlim=(0,1.35*max(vals)),ylim=(-.5,1.5),xlabel=x)
        for i,v in enumerate(vals):
            ax.annotate(f"{v:.3g}",(v,1-i),xytext=(6,0),textcoords="offset points",va="center")
    fig.savefig(OUT/"phase_comparison.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()
