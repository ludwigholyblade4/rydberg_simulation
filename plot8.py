"""Generate comparison plots from the saved two-atom simulation."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = Path(__file__).resolve().parent/"results8"
ink,teal,orange,blue,gray = "#172e44","#007c76","#c15518","#405da6","#737f90"


def table(file):
    with (out/file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def panel(ax,title,unit=None):
    ax.set_title(title,loc="left",fontweight="bold",pad=11,fontsize=12)
    ax.grid(axis="y",color="#dae3ec",lw=.7)
    if unit:
        ax.set_ylabel(unit)


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":[x for x in ["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"] if x in fonts],
                         "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.edgecolor":"#b1c1cf","text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
                         "axes.unicode_minus":False,"axes.titlecolor":ink,"axes.axisbelow":True,
                         "legend.frameon":False,"lines.linewidth":2})
    cases = {r["name"]:r for r in table("scenarios.csv")}
    chosen = json.loads((out/"selection.json").read_text())["best_edge"]
    scan = [v for k,v in cases.items() if k=="reference" or k.startswith("edge")]
    fig,((a,b),(c,d)) = plt.subplots(2,2,figsize=(12.3,8.0),layout="constrained")
    panel(a,"同一激光峰值下的边沿扫描","CZ 平均保真度 (%)")
    x = [float(r["edge"])*1000 for r in scan]
    y = [float(r["fidelity_pct"]) for r in scan]
    a.plot(x,y,"o-",color=teal)
    a.set_xticks(x)
    a.set_xlabel("每侧 Blackman 边沿 (ns)")
    a.set_ylim(min(y)-.014,max(y)+.028)
    a.annotate(f"{max(y):.4f}%",(x[np.argmax(y)],max(y)),xytext=(0,9),textcoords="offset points",ha="center")
    panel(b,"误差预算随控制方案的变化","门误差 (%)")
    rows = table("budget.csv")
    bottom = np.zeros(len(rows))
    for k,label,col in [("coherent","相干",blue),("intermediate","6P 散射",gray),
                        ("rydberg","里德堡衰减",orange),("noise","失谐与位置",teal)]:
        vals = np.array([float(r[k]) for r in rows])
        b.bar(range(len(rows)),vals,bottom=bottom,width=.58,color=col,label=label)
        bottom += vals
    b.set_xticks(range(len(rows)),["参考", "最佳边沿","高速 + 分裂","再延长 T₂*"])
    b.legend(fontsize=9,loc="upper right",ncol=2)
    b.set_ylim(0,.53)
    panel(c,"以最佳边沿为起点，单独改变一项条件")
    labels = ["最佳边沿","失谐翻倍并补足功率","T₁ × 3","T₂* × 2","三项同时改变"]
    vals = [float(cases[k]["fidelity_pct"]) for k in (chosen,"detuned","longer_T1","longer_T2","combined")]
    c.grid(False)
    c.grid(axis="x",color="#dae3ec")
    c.set_yticks(range(5),labels)
    c.set_xlim(99.62,99.96)
    c.set_xlabel("CZ 平均保真度 (%)")
    c.hlines(range(5),99.62,vals,color="#aec7d4",lw=2)
    c.scatter(vals,range(5),s=52,color=teal)
    for i,v in enumerate(vals):
        c.annotate(f"{v:.3f}",(v,i),xytext=(7,0),textcoords="offset points",va="center")
    panel(d,"高速方案对蓝光幅度漂移的敏感性","CZ 平均保真度 (%)")
    for key,label,col in [("fast_split","T₂* = 3 μs",orange),("fast_T2","T₂* = 6 μs",blue)]:
        sel = [r for r in table("robustness.csv") if r["name"]==key]
        d.plot([float(r["blue_rms_pct"]) for r in sel],[float(r["mean_pct"]) for r in sel],
               "o-",color=col,label=label)
    d.axhline(99.9,color=gray,ls="--",lw=1.3)
    d.set_xlabel("蓝光单光子拉比频率偏差的绝对值 (%)")
    d.legend(fontsize=9,loc="lower left")
    fig.savefig(out/"comparison8.png",dpi=145)
    plt.close(fig)

    fig,axes = plt.subplots(2,2,figsize=(11.8,6.7),layout="constrained")
    for j,name in enumerate(["reference",chosen]):
        pop = np.loadtxt(out/(name+"_pop.csv"),delimiter=",",skiprows=1)
        ctrl = np.loadtxt(out/(name+"_controls.csv"),delimiter=",",skiprows=1)
        t = pop[:,0]
        a,b = axes[:,j]
        panel(a,f"边沿 {float(cases[name]['edge'])*1000:.0f} ns   /   门时长 {t[-1]:.1f} ns","Ω₄₂₀ / 2π (MHz)")
        a.plot(ctrl[:,0],ctrl[:,2],color=teal)
        twin = a.twinx()
        twin.plot(ctrl[:,0],ctrl[:,4],color=blue,ls="--")
        twin.set_ylabel("含光移补偿的相位 (rad)",color=blue)
        a.set_ylabel("蓝光拉比频率 (MHz)",color=teal)
        panel(b,"各能级的平均占据数","每对原子")
        for v,txt,col in [(pop[:,6],"r+",teal),(pop[:,7],"r−",blue),
                           (pop[:,3:6].sum(axis=1),"6P 合计",orange),(pop[:,8],"损失态",gray)]:
            b.semilogy(t,np.where(v>1e-10,v,np.nan),label=txt,color=col)
        b.set_ylim(1e-8,5)
        b.legend(loc="lower center",ncol=4,fontsize=8.5)
        b.set_xlabel("时间 (ns)")
    fig.savefig(out/"dynamics8.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()
