"""Plots for the default example. Run after laser_analysis.py."""
from laser_analysis import read,ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT=ROOT/"laser_results"
ink,teal,red,blue,gray="#19344d","#008174","#bf511c","#485ea7","#647583"


def panel(ax,title,x,y):
    ax.set_title(title,loc="left",weight="bold",color=ink,pad=9)
    ax.set(xlabel=x,ylabel=y)
    ax.grid(axis="y",color="#e2e9ee",lw=.8)
    ax.set_axisbelow(True)


def main():
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.unicode_minus":False,"text.color":ink,"axes.labelcolor":ink,
        "axes.edgecolor":"#b8c5d1","xtick.color":ink,"ytick.color":ink,"legend.frameon":False,
        "lines.linewidth":2.2,"font.size":10,"axes.formatter.useoffset":False})
    fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    panel(a,"单束光的强度噪声","相对功率波动 RMS (%)","额外门误差 (百分点)")
    panel(b,"两束光的相位响应几乎重合","单束相位 RMS (mrad)","额外门误差 (百分点)")
    scan=read(OUT/"amplitude_scan.csv")
    for ax,kind,stop in [(a,"rin",.5),(b,"phase",30)]:
        for wave,color,ls in [("420",blue,"-"),("1013",red,"--")]:
            sub = [r for r in scan if r["source"]==kind+wave]
            x=np.linspace(0,stop)
            ax.plot(x,float(sub[-1]["penalty_pp"])*(x/float(sub[-1]["rms"]))**2,
                    ls,color=color,label=wave+" nm")
        ax.set_xlim(0,stop)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper left")
    panel(c,"不同频段对门误差的贡献","噪声频段 (MHz)","额外门误差 (百分点)")
    rows=read(OUT/"bands.csv")
    x=np.arange(6)
    for i,(key,lbl,color) in enumerate([("rin","相对强度",teal),("phase","相位",red)]):
        vals=np.array([float(r["penalty_pp"]) for r in rows if r["source"].startswith(key)])
        c.bar(x+(i-.5)*.34,vals.reshape(2,6).sum(axis=0),width=.34,color=color,label=lbl)
    c.set_xticks(x,["0.01–0.1","0.1–1","1–3","3–7","7–10","10–30"])
    c.legend(loc="upper left")
    panel(d,"基态与里德堡态的 Ramsey 对比度","自由演化时间 (μs)","归一化对比度")
    curve=np.loadtxt(OUT/"contrast.csv",skiprows=1,delimiter=",")
    for j,col,lbl in [(1,gray,"起点"),(3,red,"红外 RIN 减半"),(2,blue,"降至 1 μK"),(4,teal,"两项同时改善")]:
        d.plot(curve[:,0],curve[:,j],color=col,label=lbl)
    d.axhline(1/np.e,color=ink,lw=1,ls=":")
    d.text(19.,.39,"1/e",ha="right")
    d.set_xlim(0,20)
    d.set_ylim(0,1.04)
    d.legend(loc="upper right",fontsize=9)
    fig.savefig(OUT/"laser.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    main()
