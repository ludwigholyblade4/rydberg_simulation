# ⁸⁷Rb 双光子激发与双比特 CZ 门

[在本机复现](#在本机复现) · [Python 依赖](requirements.txt) · [默认配置](settings.json) · [历史快照](https://github.com/ludwigholyblade4/rydberg_simulation/tree/archive)

`main` 收录模拟脚本、输入数据、研究报告和计算结果。`archive` 保留统一光镊阱深前的 [Ramsey 计算](https://github.com/ludwigholyblade4/rydberg_simulation/tree/archive/ramsey53_before_equal_depth)、[早期热运动扫描](https://github.com/ludwigholyblade4/rydberg_simulation/tree/archive/thermal_initial_screen)和核验图。旧版 Ramsey 报告引用的[同温扫描与共模噪声背景](53S在2.2微米的Ramsey同温扫描.md)保存在主分支。

**[53S 单原子 Ramsey 与重捕获](53S单原子Ramsey与重捕获.md)** SLM 和 AOD 均为 0.22 mK。仅用指定的热运动、相噪、两束光强抖动、磁场抖动及衰变散射预测相干时间，移除由实测 Ramsey 反推的频噪背景。[由相噪图换算低频频噪](ramsey53_single/frequency/Ramsey_frequency.png) · [温度对比](ramsey53_single/Ramsey_temperature.png) · [20 μK](ramsey53_single/Ramsey_20uK.png) · [10 μK](ramsey53_single/Ramsey_10uK.png) · [5 μK](ramsey53_single/Ramsey_5uK.png)

**[53S 在 2.2 μm 的同温扫描](53S在2.2微米的Ramsey同温扫描.md)** 用实测 Ramsey 统一计算共模噪声，比较两颗原子径向和轴向同温的误差预算。[20 μK](cz53_lab/ramsey/CZ_20uK.png) · [10 μK](cz53_lab/ramsey/CZ_10uK.png) · [5 μK](cz53_lab/ramsey/CZ_5uK.png)

**[53S 在 2.2 μm 的实验参数模拟](53S在2.2微米的实验参数模拟.md)** 按 2026-12-24 参数表重算 4.194 MHz 激发、双光镊热运动、重捕获及 Ramsey 噪声，比较 310.4 ns 拟合 TO 和两种 60 ns 边沿波形。[搬运后分测](cz53_lab/comparison.png) · [完整制备后](cz53_lab/prepared.png) · [含时演化](cz53_lab/evolution.png)

**[53S 在 2.2 μm 的 CZ 门误差预算](53S在2.2微米的CZ误差预算.md)** 重新标定两种波形的局域 Z，优化 60 ns 边沿波形，比较物理来源、原子丢失、基态泄漏和 Pauli 错误占比。[标称间距校准](cz53_22/comparison.png) · [按 10 μK 分布优化](cz53_22/thermal/comparison.png) · [沿用旧校准](cz53_22/comparison_fixed.png)

**[53S 的 smooth-amplitude CZ 门](53S的smooth-amplitude波形.md)** 固定红外光强，在 2.5 与 2.0 μm 处分别校准三种蓝光峰值，比较 60 ns 边沿方案和三维热运动下的误差预算。[含时演化](cz53_smooth/trajectories.png) · [误差对比](cz53_smooth/comparison.png)

**[53S 本征态混合与光学耦合](53S本征态混合与光学耦合.md)** 用与 70S 相同的判据检查邻态、过零点和三维间距波动。53S 建议优先比较 2.0 与 2.2 μm。[查看图表](pi53/comparison.png)

**[70S 本征态混合与光学耦合](70S本征态混合与光学耦合.md)** 直接读取 PairInteraction 本征态，按有效拉比频率和失谐共同筛查。建议比较 3.1–3.2 μm 的强阻塞工作点与 3.7 μm 的对照点。[查看图表](pi70_mixing/joint.png)

**[70S 间距与共振窗口](70S间距与共振窗口.md)** 对照 de Léséleuc 论文图 6.6，比较 2.5–4.2 μm 的双原子能谱、弱耦合交点和热运动。[查看图表](pi70_spacing/spacing.png)

**[70S 与 53S 的 CZ 门对照](70S与53S的CZ门对照.md)** 在 10.8 G、10 μK、2.5 μm 条件下比较相同及各自优化的波形，列出双比特错误类型、红外光移和多能级阻塞检查。[查看图表](cz108_70S/comparison.png)

**[10.8 G、10 μK 时的 CZ 门误差与优化波形](10.8G时的CZ误差与波形.md)** 比较原始 time-optimal 方波、早期 20 ns 校准和 60 ns 平滑边沿，分别统计原子丢失、泄漏和双比特 Pauli 错误。[波形与误差图](cz108/comparison.png) · [2.5 μm 误差预算与错误占比](cz108/error_budget.png)

**[2.5 μm 间距与轴向热运动](2.5微米间距与轴向热运动.md)** 在径向对打下按三维间距计算阻塞，比较原波形与重新校准的 CZ 保真度，另给出固定径向温度的轴向扫描。[温度与距离分布图](thermal_25/temperature.png)

**[原子温度、关镊 CZ 与 Ramsey T₂*](温度与关镊CZ.md)** 采用 850 nm、束腰 1 μm、阱深 h × 5 MHz 的光镊，计算径向热运动与重捕获。[径向结果图](thermal/planar/radial.png)

**[磁场稳定性与 Ramsey T₂*](磁场稳定性与Ramsey相干时间.md)** 比较红外光开、关条件，给出相干时间目标与稳场要求。[查看对比图](stability/ramsey.png)

**[磁场稳定性与 CZ 保真度](磁场稳定性与CZ保真度.md)** 给出 8.5 G 工作点的稳场要求、低频漂移、激光调频补偿和两原子差模噪声。[查看结果图](stability/stability.png)

**[偏置磁场与 CZ、T₂*](偏置磁场与CZ及T2.md)** 比较当前 4.603 MHz 峰值下的扫场、磁噪容限与未补偿漂移。[查看磁场扫描图](bias_results/bias.png)

**[相噪与光镊实验对照](相噪与光镊实验对照.md)** 对照 Browaeys 和 Lukin 组的单原子振荡与 CZ 误差预算，估算两条 420 nm 谱的滤波收益。[查看对比图](history/comparison.png)

> **更新**　两张图均为 420 nm 激光器的候选相噪谱。固定 1013 nm 时请看 [420 nm 单束相噪阈值](420相噪阈值.md)。原先两束光同时换谱的结果仅供假设情形对照。

**[两张相噪谱的 CZ 与 T₂* 对比](两张相噪谱的CZ与T2对比.md)** 包含曲线提取、同条件的双原子模拟、频段和单位敏感性分析。[查看对比图](phase_results/phase_comparison.png)

**[激光噪声与基态–里德堡态相干时间](激光噪声与相干时间.md)** 包含双波长强度与相位噪声模拟、Ramsey 对比度和实测谱接入说明。[查看结果图](laser_results/laser.png)

**[八能级密度矩阵与保真度优化](八能级CZ研究.md)** 已包含双原子 64 维演化、波形扫描、误差预算和 99.9% 附近的幅度容差。使用 run8.py 复现。下面保留原有的有效模型，使用 run.py 复现。

有效模型的默认配置给出 **99.549%** 的单对原子平均 CZ 门保真度。Lukin 组的 [Evered 等，Nature 622, 268–272 (2023)，图 3](https://www.nature.com/articles/s41586-023-06481-y) 给出 20 原子并行的 99.54(2)% 和 60 原子并行的 99.48(2)%。模型分别高约 **0.009 和 0.069 个百分点**。这里计算同一个两原子模型，与两种阵列规模的全局随机基准测试作对照。未模拟阵列规模效应或对实验序列重新拟合。

![CZ 门误差预算和实验对照](results/comparison.png)

## 在本机复现

首次克隆请先按下方的 Python 3.12 环境配置步骤安装依赖和 Rb 数据表。已有环境可在本目录打开 PowerShell，直接使用虚拟环境中的解释器。

```powershell
.\.venv\Scripts\python.exe run.py --verify
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe run.py --config pairinteraction.json --out results\pairinteraction
```

- 主配置 [settings.json](settings.json) 采用论文约 450 MHz 的阻塞强度。第二份 [pairinteraction.json](pairinteraction.json) 采用 PairInteraction 的计算值并重新校准。可用 `--config` 和 `--out` 保存独立扫描。重复运行会更新指定输出目录内的同名文件。
- [atoms.py](atoms.py) 计算原子量。[gate.py](gate.py) 包含波形、传播与校准。[budget.py](budget.py) 负责相干噪声积分和耗散估计。[run.py](run.py) 汇总数据并调用 [plots.py](plots.py)。
- 改变主量子数时复制配置、修改 `n`，用 `--atoms-only --out results\other_n` 单独计算原子量。门模型中的 Zeeman 间隔、耦合、寿命与实验参照按 53S 设置，故门模拟限制为 n=53。
- 本地环境含 Python 3.12.16、ARC-Alkali-Rydberg-Calculator 3.10.2、PairInteraction 2.7.0、NumPy、SciPy 和 Matplotlib。依赖已冻结到 [requirements.txt](requirements.txt)。本机的 `.python` 是 `.venv` 的基础解释器，须一起保留。Rb 数据表由 PairInteraction 的用户级数据库管理。

在另一台装有 Python 3.12 的 Windows 机器上，可在项目副本中重建环境。首次下载 Rb 表需要联网。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pairinteraction.exe database download Rb
```

## 1　原子量与阻塞

[跃迁表](results/transitions.csv) 列出指定电子磁量子数和偏振下的电偶极矩（单位 ea₀），[原子量](results/atom.json) 保存寿命、总频率和 C₆。ARC 采用 Rubidium87，以下数值均为零场精细结构能级差，未包含超精细、Zeeman、AC Stark 位移和实验失谐。

| 跃迁 | 频率 | 真空波长 |
|---|---:|---:|
| 5S₁/₂ → 6P₃/₂ | 713.283928 THz | 420.298911 nm |
| 6P₃/₂ → 53S₁/₂ | 295.418100 THz | 1014.807345 nm |
| 53S₁/₂ → 53P₁/₂ | 24.909645 GHz | 12.0352 mm |
| 53S₁/₂ → 53P₃/₂ | 25.590480 GHz | 11.7150 mm |

5S → 53S 双光子共振频率为 1008.702028 THz。论文把激光标为 420 和 1013 nm。上表的 1014.807345 nm 是 ARC 对指定能级的计算结果，不能直接用论文的激光标签替代，也不宜把表中数值直接作为实验锁频设定。ARC 对 53S 的 0 K 和 300 K 寿命估计分别为 155.05、72.51 μs，热辐射计算上限为 n+40。误差预算按论文采用 88 μs，便于比较。

PairInteraction 选用 Rb 电子态 53S₁/₂、mⱼ=+1/2，原子连线与量子化轴平行，零外场。2.7 版定义势能为 −C₆/R⁶，计算得到 C₆/h = −31.2642 GHz μm⁶，R=2 μm 时 V/h ≈ +488.50 MHz。这里将长程二阶微扰外推到 2 μm，未求近距离多通道势能曲线。使用该值重新校准后得到 [99.5488%](results/pairinteraction/summary.json)。默认配置的 `paper_blockade_MHz` 是独立输入，只有选择 `pairinteraction` 时才会从标称距离计算该值。

## 2　参数化 time-optimal 波形和含时演化

![相位、拉比频率和布居随时间的变化](results/dynamics.png)

按论文 Methods 式 (1) 取 φ(u) = A cos(κu − φ₀) + λu，u 为积分拉比角 ∫Ω(t)dt。方形包络下 u=Ωt，Ω/2π=4.6 MHz。该解析波形接近时间最优解。这里没有重新证明全局时间最优性。

| 波形 | A (rad) | κ | φ₀ (rad) | λ | 总面积 / 2π | 时长 |
|---|---:|---:|---:|---:|---:|---:|
| 论文参数，方形包络 | 0.704973 | 1.043100 | −0.731800 | 0 | 1.215000 | 264.13 ns |
| 本地校准，含边沿 | 0.697012 | 1.049605 | −0.704247 | 0 | 1.215535 | 287.45 ns |

- [文献波形](results/published.csv) 与 [校准波形](results/calibrated.csv) 均为无噪声有效模型。输出相位、Ω/2π、−φ̇/2π、从 |10⟩ 和 |11⟩ 出发的布居。单激发列对 |1r⟩ 和 |r1⟩ 求和。
- |0⟩ 为旁观态。固定参考系下 Hᵣ₁/ℏ = Ω(t) exp(iφ)/2。变到相位旋转系后耦合为实数，Hᵣᵣ/ℏ = φ̇ + 2πξ，其中 ξ 以 MHz 表示。两原子哈密顿量为两个单原子项之和，再对双激发态加上阻塞能。时间单位为 μs，传播使用中点矩阵指数的时间有序乘积。
- 450 MHz 阻塞下，文献参数给出条件相位偏差 0.02011 rad。校准对方形脉冲的单激发残余振幅与条件相位偏差做最小二乘，再按积分拉比角映射到两端各 20 ns 的半 Blackman 包络。该约定保持面积，增加物理时长。平滑边沿后的相位偏差约 −2.64×10⁻⁶ rad。这里的边沿处理是对 AOM 的近似，与论文独立的 smooth-amplitude 门方案有区别。
- 设 M 是传播后投影至计算子空间、扣除已校准单比特 Z 相位并左乘 CZ† 的矩阵。Haar 平均保真度为 (Tr M†M + |Tr M|²)/20。泄漏计为误差，未作后选择。Z 校正按无随机噪声的标称模型确定，随后对所有样本固定。

## 3　误差预算与实验

[逐项数据](results/error_budget.csv) 与 [实验差值](results/experiment.csv) 分开保存。右列来自 [Extended Data Table 1](https://eapg.mit.edu/wp-content/uploads/2023/11/s41586-023-06481-y.pdf#page=21) 的 time-optimal 列，取暗态失谐方向。**论文逐项数据为作者模拟**，实测门保真度见正文图 3。

| 误差源 | 本模型 | 论文模拟 |
|---|---:|---:|
| 准静态失谐 T₂* | 0.16051% | 0.134% |
| 邻近 mⱼ=−1/2 态 | 0.13255% | 0.06–0.15% |
| 里德堡衰减 | 0.11332% | 0.113% |
| 从 1 出发的中间态散射 | 0.03196% | 0.043% |
| 从 0 出发的中间态散射 | 0.01385% | 0.019% |
| 位置涨落 | 0.00065% | 0.012% |
| 标称相干残差 | <0.00001% | — |
| 联合计算相对逐项和的修正 | −0.00182% | — |
| **总保真度** | **99.54898%** | **99.53–99.62%** |

**如何理解差异**　总数接近时仍可有不同的误差构成。这里的失谐项偏高，位置项和散射项偏低。没有用实验总保真度拟合噪声参数。下列近似限制了对实验的定量解释。

1. 假设两原子独立高斯失谐，Ramsey 包络 exp[−(t/T₂*)²] 对应频率标准差 √2/(2πT₂*) = 75.0 kHz，T₂*=3 μs。未另加多普勒项以免重复。相对距离采用一维高斯分布，**0.10 μm 是示例标准差**。位置变化按 R⁻⁶ 缩放。未模拟三维运动、阵列串扰与共模激光噪声。
2. 邻态比目标态低 24 MHz，耦合强度为主通道的 1/3，近似所有双激发态阻塞相同。先分别计算各项，再联合传播两个失谐、一个距离变量和邻态。表中修正为联合结果与独立项之和的差。各随机变量采用 Gauss–Hermite 积分。
3. 单光子拉比频率取 237、303 MHz，中间态红失谐幅值 7800 MHz，得到有效峰值 4.6033 MHz，传播时取论文的 4.6 MHz。用单个有效中间态做绝热消除，亮暗干涉项取 (Ωᵦ c₁ − Ωᵣ cᵣ)/(2|Δ|)，旁观态按失谐幅值 7800+6800 MHz 计算。未显式传播三个超精细中间态。
4. 对每种发射通道，在无噪声演化的计算基列 W(t) 上积分一阶 Lindblad 损失。对跳跃算符 L 令 J=W†LW，积分核为 Tr(W†L†LW)/4 − (Tr J†J+|Tr J|²)/20。寿命 110 ns 和 88 μs 及返回分支比取自论文扩展数据图 3a。保留返回计算态的贡献，其余作损失处理。忽略多次发射及耗散与相干噪声的交叉项。论文使用每原子八能级的密度矩阵演化，本模型采用上述降阶近似。

[敏感性扫描](results/sensitivity.csv) 中，将边沿从 0 增至 20、30 ns 后，含邻态的无随机噪声相干误差从 0.201% 降至 0.133%、0.076%。这是单项变化，延长门时间也会改变衰减和失谐误差。若相对距离标准差增至 0.20 μm，位置项升至约 0.00338%。

## 4　验证和来源

[汇总数据](results/summary.json) 包含实际配置、脉冲、固定波形切换阻塞强度后的结果和验证数据。运行 `--verify` 时，固定校准波形，将 960 步改为 1920 步，保真度变化约 −0.000020 个百分点。积分从每维 5 点改为 7 点后变化约 2.7×10⁻⁹ 个百分点。两项均只检验数值收敛性。

[六项测试](test_gate.py) 包括固定参考系独立积分核对、无相互作用分解、布居归一及脉冲校准、一阶跳跃解析例、零噪声极限与原子包计算。

- [Evered et al., Nature (2023)](https://doi.org/10.1038/s41586-023-06481-y)，图 3、Methods 式 (1)–(2)、扩展数据图 3 和表 1。
- [ARC Rubidium87 API](https://arc-alkali-rydberg-calculator.readthedocs.io/en/latest/generated/arc.alkali_atom_data.Rubidium87.html) 与 [PairInteraction C6 API](https://www.pairinteraction.org/pairinteraction/master/_autosummary/pairinteraction.C6.html)。C₆ 的符号应以安装版本的 `C6.get` 定义为准。
