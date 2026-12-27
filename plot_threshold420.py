"""Plot extra CZ error for an equal dB shift of the entire blue spectrum."""
from threshold420 import DEST, np
from laser_analysis import read
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

if __name__=="__main__":
    ink="#16344b"
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
                         "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":"#a2b2be",
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"xtick.color":ink,"ytick.color":ink})
    fig, ax = plt.subplots(figsize=(8.2,4.6),layout="constrained")
    ax.set_title("420 nm 整条相噪谱抬高后，CZ 门损失多少保真度？",loc="left",color=ink,pad=12,fontweight="bold")
    ax.set_yscale("log")
    ax.set(xlim=(-1,41),ylim=(.1,30000),xlabel="相对原图的相噪谱增量 (dB)",ylabel="420 nm 相噪附加误差 (ppm)")
    ax.set_yticks([.1,1,10,100,1000,10000])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
    ax.grid(axis="y",color="#d6e1e8")
    ax.axhline(1000,ls="--",color=ink,lw=1.2)
    ax.text(.2,1360,"损失 0.1 个百分点",fontsize=10)
    for row,color in zip(read(DEST/"threshold.csv"),["#087c77","#be521c"]):
        x0=float(row["raise_dB"])
        x=np.linspace(0,min(41,x0+6))
        y=float(row["now_ppm"])*10**(x/10)
        ax.plot(x,y,color=color,lw=2.5)
        ax.plot([0,x0],[y[0],1000],"o",color=color)
        ax.vlines(x0,.1,1000,ls=":",color=color,lw=1.4)
        ax.annotate(f"图 {row['graph']}   {y[0]:.3g} ppm",(0,y[0]),xytext=(13,-11),
                    textcoords="offset points",color=color,fontsize=10)
        ax.annotate(f"+{x0:.1f} dB",(x0,1000),xytext=(-6,14),ha="right",
                    color=color,textcoords="offset points",fontweight="bold")
    fig.savefig(DEST/"threshold.png",dpi=145)
    plt.close(fig)
