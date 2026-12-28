---
title: "薛定谔桥基础 第 7 章：从连续状态空间到离散状态空间"
date: 2026-12-29 10:07:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 7 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch6-generative-modeling/)　·　[下一章](/2026/12/29/sb-ch8-applications/)

在已经建立了理解并构造 Schrödinger 桥所必需的基础之后——在那里，状态是某个状态空间 @@MI5c6d61746863616c20585c73756273657465715c6d617468626220525e64@@ 中的连续隐向量——我们现在把目光转向离散状态空间。在离散状态空间中，状态以「落在某个有限离散状态集合中的概率」的形式存在。我们将看到，离散状态空间中的动力学不再由沿光滑曲线输运状态的速度场来刻画，而是由**转移速率**（transition rates）来刻画，后者描述处于每个状态的概率的瞬时变化。

本节中，我们不以 SDE、而以由速率矩阵定义的**连续时间 Markov 链**（CTMC）来引入离散状态的路径测度（第 7.1 节）。借助 CTMC 的理论，我们定义离散 Schrödinger 桥问题，并把 Radon–Nikodym 导数（RND）与 KL 散度的定义推广到 CTMC（第 7.2 节）。随后，我们分析与连续状态空间情形相镜像的两种离散 SB 问题求解方法：先从随机最优控制表述入手（第 7.3 和 3.2 节），最后以基于 Markov 投影与 reciprocal 投影的迭代 Markov 拟合（Iterative Markovian Fitting）的离散类比收尾（第 7.5 与 7.6 节）。

## 7.1 连续时间 Markov 链

离散状态空间可定义为一个有限状态集 @@MI5c6d61746863616c20583d5c7b312c5c646f74732c645c7d@@；@@MI64@@ 个离散状态上的概率单纯形 @@MI5c44656c74615e7b642d317d@@ 定义为：

<div class="math-block">
$$
\Delta^{d-1}=\left\{x=(x_1,\dots,x_d)\in\mathbb R^d\ \middle|\ x_i\in[0,1],\ \sum_{i=1}^d x_i=1\right\}
\tag{7.1}
$$
</div>

为定义一条落在单纯形 @@MI5c44656c74615e7b642d317d@@ 上的随机路径测度 @@MI50@@，我们在概率空间 @@MI285c4f6d6567612c5c507229@@ 中引入连续时间 Markov 链（CTMC）的理论：其中 @@MI5c4f6d6567615c696e2044285b302c545d2c5c6d61746863616c205829@@ 是 @@MI5c6d61746863616c2058@@ 上左极限、右连续（càdlàg）@@MI5e7b33307d@@ 的路径空间，@@MI5c5072@@ 是事件上的概率测度。CTMC 是随时间演化的随机过程 @@MI585f7b303a547d@@，其概率律由一个随时间变化的**生成元**或**转移速率矩阵** @@MI28515f745c696e5c6d617468626220525e7b5c6d61746863616c20585c74696d65735c6d61746863616c20587d295f7b745c696e5b302c545d7d@@ 定义，形式为：

<div class="math-block">
$$
Q_t(x,y)=\lim_{\Delta t\to 0}\frac{1}{\Delta t}\big(\Pr(X_{t+\Delta t}=y\mid X_t=x)-1_{x=y}\big)
\tag{7.2}
$$
</div>

它定义了在时刻 @@MI74@@ 从状态 @@MI785c696e5c6d61746863616c2058@@ 转移到状态 @@MI795c696e5c6d61746863616c2058@@ 的瞬时速率。由于状态转移必须停留在概率单纯形上，转移速率满足如下条件：

<div class="math-block">
$$
\forall x\neq y,\quad Q_t(x,y)\ge 0,\qquad \sum_{y\in\mathcal X}Q_t(x,y)=0
\tag{7.3}
$$
</div>

生成元 @@MI51@@ 唯一确定一条路径测度 @@MI505c696e5c6d61746863616c2050285c4f6d65676129@@；在它之下，离散时间区间 @@MI5b742c742b5c44656c746120745d@@ 上的转移概率可定义为：

<div class="math-block">
$$
\Pr(X_{t+\Delta t}=y\mid X_t=x)=
\begin{cases}
\Delta t\,Q_t(x,y)+O(\Delta t^2), & y\neq x\\[4pt]
1-\Delta t\sum_{z\neq x}Q_t(x,z)+O(\Delta t^2), & y=x
\end{cases}
\tag{7.4}
$$
</div>

它可由生成元作为瞬时跳跃率的定义推出：对一切 @@MI795c6e65712078@@ 的状态，把该速率乘以时间区间 @@MI5c44656c74612074@@，而 @@MI4f285c44656c746120745e3229@@ 项计入离散区间内发生多次跳跃的误差。为保证概率归一化、求和为 1，即 @@MI5c73756d5f7b795c696e5c6d61746863616c20587d5c507228585f7b742b5c44656c746120747d3d795c6d696420585f743d78293d31@@，我们用 1 减去离开状态 @@MI78@@ 的所有概率，从而得到停留在 @@MI78@@ 的概率。

脚注 30：分段连续的路径，其间断点处右极限即为路径在该点的实际取值。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_19.webp" alt="图 19" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 19</span>连续时间 Markov 链的分段 càdlàg 路径。图中示意一条 càdlàg 随机轨迹：它右连续且有左极限。在跳时刻 @@MI745f312c5c646f74732c745f35@@ 之间过程连续演化，而在标记的时刻发生间断。实心标记表示过程 @@MI585f74@@ 的取值（右极限），空心标记表示左极限 @@MI585f7b745e2d7d@@。</figcaption>
</figure>
由于 CTMC 是 càdlàg 路径，我们把状态 @@MI585f74@@ 的左极限记为 @@MI585f7b745e2d7d3d5c6c696d5f7b735c75706172726f7720747d585f73@@；在从状态 @@MI585f7b745e2d7d@@ 跳变到状态 @@MI585f74@@ 的跳时刻有 @@MI585f7b745e2d7d5c6e657120585f74@@。CTMC 的一个关键性质是满足 Kolmogorov 前向方程，该方程刻画了路径随时间的演化。

**引理 7.1**（CTMC 的 Kolmogorov 前向方程）设 CTMC @@MI585f7b303a547d@@ 的概率测度为 @@MI705f74285c63646f74293a3d5c507228585f743d5c63646f7429@@、生成元为 @@MI515f74@@，则其前向时间动力学满足如下 Kolmogorov 前向方程：

<div class="math-block">
$$
\forall x\in\mathcal X,\quad \partial_t p_t(x)=\sum_{y\in\mathcal X}Q_t(x,y)p_t(y)=\sum_{x\neq y}\big(Q_t(y,x)p_t(y)-Q_t(x,y)p_t(x)\big)
\tag{7.5}
$$
</div>

其中，在给定 @@MI745c696e5c7b302c545c7d@@ 处的一对端点条件、且 @@MI745c6d617073746f20515f74@@ 关于时间 @@MI745c696e5b302c545d@@ 连续时，概率测度 @@MI705f74285c63646f7429@@ 是唯一的。

**证明.** 只需在离散时间增量 @@MI5b742c742b5c44656c746120745d@@ 上定义前向转移概率，并取 @@MI5c44656c746120745c746f2030@@ 的极限，即可得到 @@MI5c7061727469616c5f7420705f74@@ 的表达式。首先利用 (7.4)，我们有：

<div class="math-block">
$$
\begin{aligned}
p_{t+\Delta t}(x)&=\sum_{y\in\mathcal X}\Pr(X_{t+\Delta t}=x\mid X_t=y)p_t(y)\\
&\overset{\text{(7.4)}}{=}\sum_{y\in\mathcal X}\big(1_{x=y}+\Delta t\,Q_t(x,y)+O(\Delta t^2)\big)p_t(y)\\
&=p_t(x)+\Delta t\sum_{y\in\mathcal X}Q_t(y,x)p_t(y)+O(\Delta t^2)
\end{aligned}
\tag{7.6}
$$
</div>

取 @@MI5c44656c746120745c746f2030@@ 的连续时间极限，得：

<div class="math-block">
$$
\begin{aligned}
\partial_t p_t(x)&=\lim_{\Delta t\to 0}\Big[\Delta t\sum_{y\in\mathcal X}Q_t(y,x)p_t(y)+O(\Delta t^2)\Big]\Big/\Delta t=\sum_{y\in\mathcal X}Q_t(y,x)p_t(y)\\
&=Q_t(x,x)p_t(x)+\sum_{y\neq x}Q_t(y,x)p_t(y)=-\sum_{y\neq x}Q_t(x,y)p_t(x)+\sum_{y\neq x}Q_t(y,x)p_t(y)\\
&=\sum_{x\neq y}\big(Q_t(y,x)p_t(y)-Q_t(x,y)p_t(x)\big)
\end{aligned}
\tag{7.7}
$$
</div>

这正是 (7.5) 中定义的 Kolmogorov 前向方程。为证明唯一性，可把 (7.7) 写成向量形式：

<div class="math-block">
$$
\forall t\in[0,T]:\quad -\partial_t p_t=Q_t p_t,\qquad \text{s.t.}\quad p_t=(p_t(x):x\in\mathcal X)\in\mathbb R^{|\mathcal X|}
\tag{7.8}
$$
</div>

它是 @@MI5c6d617468626220525e7b7c5c6d61746863616c20587c7d@@ 上的线性 ODE。由于 @@MI745c6d617073746f20515f74@@ 连续，线性 ODE 有唯一解。□

<figure class="fig-block">
<img src="/images/sb-bridges/fig_20.webp" alt="图 20" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 20</span>连续时间 Markov 链（CTMC）。CTMC 在有限状态空间 @@MI5c6d61746863616c20583d5c7b312c5c646f74732c645c7d@@ 上定义了一个随机过程，它通过离散状态之间的跳跃演化，跳跃由随时间变化的转移速率矩阵 @@MI515f74@@ 支配。在每个跳时刻 @@MI745f6b@@，系统从当前状态 @@MI585f7b745f6b7d@@ 按速率 @@MI515f7428585f7b745f6b7d2c7929@@ 转移到另一个状态 @@MI79@@。概率分布 @@MI705f74287829@@ 的演化满足 Kolmogorov 前向方程，它平衡了转移速率所引发的概率流入与流出。</figcaption>
</figure>

我们已导出 Kolmogorov 前向方程，它描述了在时变生成元 @@MI515f74@@ 之下状态分布 @@MI705f74@@ 如何前向演化。现在我们问：CTMC 的动力学如何从终端约束出发反向演化？正如在连续状态空间中所见，终端条件化的思想是求解 Schrödinger 桥问题的基础，因为它使我们能够定义生成目标分布的最优动力学。CTMC 动力学的反向演化思想，恰好由 Kolmogorov 后向方程刻画，我们接下来就定义它。

**引理 7.2**（CTMC 的 Kolmogorov 后向方程）考虑测度 @@MI50@@ 下生成元为 @@MI515f74@@ 的 CTMC @@MI585f7b303a547d@@，给定任意测试函数 @@MI5c7068693a5c6d61746863616c20585c746f5c6d61746862622052@@，令 @@MI5c7068695f742878293a3d5c6d617468626220455b5c70686928585f54295c6d696420585f743d785d@@。则 @@MI5c7068695f74@@ 的反向时间动力学满足如下 Kolmogorov 后向方程：

<div class="math-block">
$$
\forall x\in\mathcal X,\quad -\partial_t\phi_t(x)=\sum_{y\in\mathcal X}\phi_t(y)Q_t(x,y)=\sum_{y\neq x}\big(\phi_t(y)-\phi_t(x)\big)Q_t(x,y),\qquad \phi_T(x)=\phi(x)
\tag{7.9}
$$
</div>

当 @@MI745c6d617073746f20515f74@@ 在全部 @@MI745c696e5b302c545d@@ 上连续时，该方程有唯一解 @@MI5c706869@@。

**证明.** 由于 @@MI5c7068695f74287829@@ 可以看作从 @@MI585f743d78@@ 到终端状态 @@MI585f54@@ 的某种代价函数，我们可以用全期望定律展开内层函数 @@MI5c70686928585f5429@@，把 @@MI5c7068695f74287829@@ 用离散时间步的 @@MI5c7068695f7b742b5c44656c746120747d287829@@ 写出：

<div class="math-block">
$$
\phi_t(x)=\mathbb E[\phi(X_T)\mid X_t=x]=\mathbb E\big[\mathbb E[\phi(X_T)\mid X_{t+\Delta t}]\mid X_t=x\big]=\mathbb E\big[\phi_{t+\Delta t}(X_{t+\Delta t})\mid X_t=x\big]
\tag{7.10}
$$
</div>

然后，代入 (7.4) 所定义的离散时间步转移概率，我们有：

<div class="math-block">
$$
\begin{aligned}
\phi_t(x)&=\mathbb E\big[\phi_{t+\Delta t}(X_{t+\Delta t})\mid X_t=x\big]=\sum_{y\in\mathcal X}\phi(y)\Pr(X_{t+\Delta t}=y\mid X_t=x)\\
&=\sum_{y\in\mathcal X}\phi_{t+\Delta t}(y)\big(1_{x=y}+\Delta t\,Q_t(x,y)+O(\Delta t^2)\big)\\
&=\phi_{t+\Delta t}(x)+\Delta t\sum_{y\in\mathcal X}\phi_{t+\Delta t}(y)Q_t(x,y)+O(\Delta t^2)
\end{aligned}
\tag{7.11}
$$
</div>

现在从两边减去 @@MI5c7068695f7b742b5c44656c746120747d287829@@、除以 @@MI5c44656c74612074@@，并取连续时间极限 @@MI5c44656c746120745c746f2030@@，得到反向时间动力学 @@MI2d5c7061727469616c5f745c7068695f74287829@@：

<div class="math-block">
$$
\begin{aligned}
-\partial_t\phi_t(x)&=\lim_{\Delta t\to 0}\Big[\frac{\phi_t(x)-\phi_{t+\Delta t}(x)}{\Delta t}\Big]=\sum_{y\in\mathcal X}\phi_t(y)Q_t(x,y)=\sum_{y\neq x}\phi_t(y)Q_t(x,y)+\phi_t(x)Q_t(x,x)\\
&=\sum_{y\neq x}\phi_t(y)Q_t(x,y)-\sum_{y\neq x}\phi_t(x)Q_t(x,y)=\sum_{y\neq x}\big(\phi_t(y)-\phi_t(x)\big)Q_t(x,y)
\end{aligned}
\tag{7.12}
$$
</div>

这正是 Kolmogorov 后向方程。为证明唯一性，仿照前向方程的证明，把 (7.12) 写成向量形式 @@MI2d5c7061727469616c5f745c7068695f743d515f745c7068695f74@@，它是 @@MI5c6d617468626220525e7b7c5c6d61746863616c20587c7d@@ 上的线性 ODE。由于 @@MI745c6d617073746f20515f74@@ 连续，线性 ODE 有唯一解。□

CTMC 可解释为连续状态空间中随机微分方程（SDE）的离散类比：时间依赖的生成元 @@MI515f7428782c5c63646f74293a5c6d61746863616c20585c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 对应于 SDE 的时间依赖漂移 @@MI7528782c7429@@。既然我们已经刻画了路径测度级 CTMC 的前向与反向演化，就准备好表述 Schrödinger 桥问题的离散状态空间版本了：它旨在恢复一条 CTMC，使其在满足一对边缘分布的同时，尽量接近某个参考 CTMC。

## 7.2 离散 Schrödinger 桥问题

本节在有限状态空间 @@MI5c6d61746863616c20583d5c7b312c5c646f74732c645c7d@@ 上，为连续时间 Markov 链（CTMC）表述**离散 Schrödinger 桥问题**。与连续空间 Schrödinger 桥问题一样，其目标是找到一条路径测度 @@MI505e5c73746172@@，使它在相对熵（KL 散度）意义下最接近给定的参考过程 @@MI51@@，同时匹配规定的边缘约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@。

由于连续 SB 理论中的控制漂移记作 @@MI7528782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@，我们用 @@MI515e755f7428782c5c63646f74293a5c6d61746863616c20585c74696d65735b302c545d5c746f5c6d617468626220525e7b645c74696d657320647d@@ 来记受控路径测度 @@MI505e755c696e5c6d61746863616c20502843285b302c545d3b5c6d61746863616c20582929@@ 的 CTMC 生成元，它正是我们要优化以恢复 Schrödinger 桥的对象。参考过程 @@MI515c696e5c6d61746863616c20502843285b302c545d3b5c6d61746863616c20582929@@ 的生成元则记作 @@MI515e305f7428782c5c63646f74293a5c6d61746863616c20585c74696d65735b302c545d5c746f5c6d617468626220525e7b645c74696d657320647d@@。

**定义 7.3**（离散 Schrödinger 桥问题）考虑生成元为 @@MI515e305f74@@ 的参考 CTMC 测度 @@MI51@@，以及离散状态空间上的一对边缘分布 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d61746863616c205829@@。离散 Schrödinger 桥问题旨在确定生成元为 @@MI515e5c737461725f74@@、满足 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@ 的最优 CTMC 路径测度 @@MI505e5c73746172@@，它求解如下最小化问题：

<div class="math-block">
$$
P^\star=\arg\min_{P^u\in\mathcal P(C([0,T];\mathcal X))}\big\{\mathrm{KL}(P^u\|Q)\ :\ p_0=\pi_0,\ p_T=\pi_T\big\}
\tag{Discrete SB Problem}
$$
</div>

其中 CTMC 之间的 KL 散度 @@MI5c6d617468726d7b4b4c7d285c63646f745c7c5c63646f7429@@ 定义为：

<div class="math-block">
$$
\mathrm{KL}(P^u\|Q)=\mathbb E_{X_{0:T}\sim P^u}\int_0^T\Big[\sum_{y\neq X_t}\Big(Q^u_t\log\frac{Q^u_t}{Q^0_t}+Q^0_t-Q^u_t\Big)(X_t,y)\Big]dt
\tag{7.13}
$$
</div>

求解离散 SB 问题所得到的，是与参考跳跃过程偏差最小的 CTMC 路径测度；该偏差在时间区间 @@MI745c696e5b302c545d@@ 上对跳跃强度、跳时刻以及转移结构上的差异都加以惩罚。

为给出 KL 散度的形式，我们先推导 CTMC 路径测度之间的 Radon–Nikodym 导数，它定义了 CTMC @@MI585f7b303a547d@@ 在两条路径测度 @@MI50@@ 与 @@MI5027@@（生成元分别为 @@MI515f74@@ 与 @@MI51275f74@@）之下的概率比。

**命题 7.4**（CTMC 之间的 Radon–Nikodym 导数）考虑两条 CTMC 路径测度 @@MI50@@ 与 @@MI5027@@，其生成元为 @@MI51@@ 与 @@MI51275f74@@，初分布为 @@MI705f303d5c70695f30@@ 与 @@MI50275f303d5c7069275f30@@。假设 @@MI5c7069275f305c6c6c5c70695f30@@ 且 @@MI50275c6c6c2050@@，且生成元满足 @@MI5128782c79293d305c52696768746172726f7720512728782c79293d30@@。则 Radon–Nikodym 导数的对数由下式给出：

<div class="math-block">
$$
\log\frac{dP'}{dP}(X_{0:T})=\log\frac{d\pi'_0}{d\pi_0}(X_0)+\sum_{t:\,X_{t^-}\neq X_t}\log\frac{Q'_t(X_{t^-},X_t)}{Q_t(X_{t^-},X_t)}+\int_0^T\sum_{y\neq X_t}(Q_t-Q'_t)(X_t,y)\,dt
\tag{7.14}
$$
</div>

**证明.** 为推导 CTMC 的 RND，先考虑离散时间情形：把时间区间拆成时间步 @@MI303d745f303c745f313c5c646f74733c745f6b3c5c646f74733c745f7b4b2d317d3c745f4b3d54@@，相邻步间隔为 @@MI5c44656c74612074@@。于是可以把离散路径 @@MI28585f7b745f6b7d295f7b6b5c696e5c7b302c5c646f74732c4b5c7d7d@@ 在概率测度 @@MI50@@ 与 @@MI5027@@ 下的对数比写成：

<div class="math-block">
$$
\log\frac{dP'}{dP}(X_{0:T})=\log\frac{d\pi'_0}{d\pi_0}(X_0)+\sum_{k=0}^{K-1}\log\frac{dP'(X_{t_{k+1}}\mid X_{t_k})}{dP(X_{t_{k+1}}\mid X_{t_k})}+O(\Delta t)
\tag{7.15}
$$
</div>

由 (7.4)，对区间 @@MI5b745f6b2c745f7b6b2b317d5d@@ 可给出两种不同情形的概率比：区间内至少发生一次状态变化，以及区间内状态不变。首先，对至少发生一次跳跃的情形，对数比为：

<div class="math-block">
$$
\log\frac{P'(X_{t_{k+1}}\mid X_{t_k})}{P(X_{t_{k+1}}\mid X_{t_k})}=\log\frac{\Delta t\,Q'_{t_k}(X_{t_k},X_{t_{k+1}})+O(\Delta t^2)}{\Delta t\,Q_{t_k}(X_{t_k},X_{t_{k+1}})+O(\Delta t^2)}=\log\frac{Q'_{t_k}(X_{t_k},X_{t_{k+1}})}{Q_{t_k}(X_{t_k},X_{t_{k+1}})}+O(\Delta t^2)
\tag{7.16}
$$
</div>

对没有跳跃的情形，对数比为：

<div class="math-block">
$$
\begin{aligned}
\log\frac{P'(X_{t_{k+1}}\mid X_{t_k})}{P(X_{t_{k+1}}\mid X_{t_k})}&=\log\frac{1-\Delta t\sum_{y\neq X_{t_k}}Q'_{t_k}(X_{t_k},y)+O(\Delta t^2)}{1-\Delta t\sum_{y\neq X_{t_k}}Q_{t_k}(X_{t_k},y)+O(\Delta t^2)}\\
&=\Delta t\sum_{y\neq X_{t_k}}\big(Q_{t_k}(X_{t_k},y)-Q'_{t_k}(X_{t_k},y)\big)+O(\Delta t^2)
\end{aligned}
\tag{7.17}
$$
</div>

把 (7.16) 与 (7.17) 代入 (7.15)，取连续时间极限 @@MI5c44656c746120745c746f2030@@、@@MI4b5c746f5c696e667479@@，得：

<div class="math-block">
$$
\begin{aligned}
\log\frac{dP'}{dP}(X_{0:T})&=\lim_{\Delta t\to 0}\Big\{\log\frac{d\pi'_0}{d\pi_0}(X_0)+\sum_{k=0}^{K-1}\log\frac{Q'_{t_k}(X_{t_k},X_{t_{k+1}})}{Q_{t_k}(X_{t_k},X_{t_{k+1}})}+\sum_{k=0}^{K-1}\Delta t\sum_{y\neq X_{t_k}}\big(Q_{t_k}(X_{t_k},y)-Q'_{t_k}(X_{t_k},y)\big)+O(\Delta t)\Big\}\\
&=\log\frac{d\pi'_0}{d\pi_0}(X_0)+\sum_{t:\,X_{t^-}\neq X_t}\log\frac{Q'_t(X_{t^-},X_t)}{Q_t(X_{t^-},X_t)}+\int_0^T\sum_{y\neq X_t}(Q_t-Q'_t)(X_t,y)\,dt
\end{aligned}
\tag{7.18}
$$
</div>

这正是 @@MI5027@@ 与 @@MI50@@ 之间对数 RND 的精确形式。□

利用这一结果，我们可以容易地导出 CTMC 路径测度之间的 KL 散度，它是离散 Schrödinger 桥目标的基础。
**推论 7.5**（CTMC 之间的 KL 散度）生成元为 @@MI51@@ 与 @@MI51275f74@@ 的两条 CTMC 路径测度 @@MI50@@ 与 @@MI5027@@ 之间的 KL 散度定义为：

<div class="math-block">
$$
\mathrm{KL}(P'\|P)=\mathrm{KL}(\pi'_0\|\pi_0)+\mathbb E_{X_{0:T}\sim P'}\int_0^T\Big[\sum_{y\neq X_t}\Big(Q'_t\log\frac{Q'_t}{Q_t}+Q_t-Q'_t\Big)(X_t,y)\Big]dt
\tag{7.19}
$$
</div>

它也等价地可写成：

<div class="math-block">
$$
\mathrm{KL}(P'\|P)=\mathrm{KL}(\pi'_0\|\pi_0)+\mathbb E_{X_{0:T}\sim P'}\int_0^T\Big[\sum_{y\neq X_t}\Big(Q'_t\log\frac{Q'_t}{Q_t}\Big)(X_t,y)+(Q'_t-Q_t)(X_t,X_t)\Big]dt
\tag{7.20}
$$
</div>

**证明.** 回忆 KL 散度 @@MI5c6d617468726d7b4b4c7d2850275c7c5029@@ 就是对数 RND 在（第一自变量的）路径上的期望，我们有：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(P'\|P)&=\mathbb E_{X_{0:T}\sim P'}\Big[\log\frac{dP'}{dP}\Big]\\
&=\mathbb E_{X_{0:T}\sim P'}\Big[\log\frac{d\pi'_0}{d\pi_0}(X_0)+\sum_{t:\,X_{t^-}\neq X_t}\log\frac{Q'_t(X_{t^-},X_t)}{Q_t(X_{t^-},X_t)}+\int_0^T\sum_{y\neq X_t}(Q_t-Q'_t)(X_t,y)\,dt\Big]\\
&=\underbrace{\mathbb E_{X_{0:T}\sim P'}\Big[\log\frac{d\pi'_0}{d\pi_0}(X_0)\Big]}_{(\star)}+\underbrace{\mathbb E_{X_{0:T}\sim P'}\Big[\sum_{t:\,X_{t^-}\neq X_t}\log\frac{Q'_t(X_{t^-},X_t)}{Q_t(X_{t^-},X_t)}\Big]}_{(\diamondsuit)}+\underbrace{\mathbb E_{X_{0:T}\sim P'}\Big[\int_0^T\sum_{y\neq X_t}(Q_t-Q'_t)(X_t,y)\,dt\Big]}_{(\diamond)}
\end{aligned}
\tag{7.21}
$$
</div>

第一项 (⋆) 可以写成：

<div class="math-block">
$$
\underbrace{\mathbb E_{X_{0:T}\sim P'}\Big[\log\frac{d\pi'_0}{d\pi_0}(X_0)\Big]}_{\text{只依赖于 }X_0}=\mathbb E_{X_0\sim\pi'_0}\Big[\log\frac{d\pi'_0}{d\pi_0}(X_0)\Big]=\mathrm{KL}(\pi'_0\|\pi_0)\qquad(\star)
$$
</div>

为把第二项 (♦) 写成积分，我们考虑 @@MI303d745f303c5c646f74733c745f6b3c5c646f74733c745f4b3d54@@ 的离散时间情形，分配期望并取如下连续时间极限：

<div class="math-block">
$$
\begin{aligned}
&\mathbb E_{(X_{t_k})_{k\in\{0,\dots,K\}}\sim P'}\Big[\sum_{k=0}^{K-1}1_{X_{t_{k+1}}\neq X_{t_k}}\log\frac{Q'_{t_k}(X_{t_k},X_{t_{k+1}})}{Q_{t_k}(X_{t_k},X_{t_{k+1}})}\Big]\\
&=\sum_{k=0}^{K-1}\mathbb E_{P'(X_{t_k}),\,P'(X_{t_{k+1}}\mid X_{t_k})}\Big[1_{X_{t_{k+1}}\neq X_{t_k}}\log\frac{Q'_{t_k}(X_{t_k},X_{t_{k+1}})}{Q_{t_k}(X_{t_k},X_{t_{k+1}})}\Big]\\
&=\sum_{k=0}^{K-1}\mathbb E_{P'(X_{t_k})}\sum_{y\neq X_{t_k}}\Big[P'(y\mid X_{t_k})\log\frac{Q'_{t_k}(X_{t_k},y)}{Q_{t_k}(X_{t_k},y)}\Big]\\
&=\sum_{k=0}^{K-1}\mathbb E_{P'(X_{t_k})}\sum_{y\neq X_{t_k}}\Big[\Delta t\,Q'_{t_k}(X_{t_k},y)\log\frac{Q'_{t_k}(X_{t_k},y)}{Q_{t_k}(X_{t_k},y)}+O(\Delta t^2)\Big]\\
&\xrightarrow{\Delta t\to 0}\mathbb E_{X_{0:T}\sim P'}\Big[\int_0^T\sum_{y\neq X_t}\Big(Q'_t\log\frac{Q'_t}{Q_t}\Big)(X_t,y)\Big]\qquad(\diamondsuit)
\end{aligned}
$$
</div>

把 (⋆) 与 (♦) 的这些表达式代入 (7.21)，得：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(P'\|P)&=\underbrace{\mathrm{KL}(\pi'_0\|\pi_0)}_{(\star)}+\underbrace{\mathbb E_{X_{0:T}\sim P'}\Big[\int_0^T\sum_{y\neq X_t}\Big(Q'_t\log\frac{Q'_t}{Q_t}\Big)(X_t,y)\,dt\Big]}_{(\diamondsuit)}+\underbrace{\mathbb E_{X_{0:T}\sim P'}\Big[\int_0^T\sum_{y\neq X_t}(Q_t-Q'_t)(X_t,y)\,dt\Big]}_{(\diamond)}\\
&=\mathrm{KL}(\pi'_0\|\pi_0)+\mathbb E_{X_{0:T}\sim P'}\Big[\int_0^T\sum_{y\neq X_t}\Big(Q'_t\log\frac{Q'_t}{Q_t}+Q_t-Q'_t\Big)(X_t,y)\,dt\Big]
\end{aligned}
\tag{7.22}
$$
</div>

这就是 @@MI5027@@ 与 @@MI50@@ 之间化简后的 KL 散度。我们还可以利用等式 @@MI515f7428782c78293d2d5c73756d5f7b795c6e657120787d515f7428782c7929@@ 写出 @@MI5c73756d5f7b795c6e657120585f747d28515f742d51275f742928585f742c79293d2851275f742d515f742928585f742c585f7429@@，从而得到：

<div class="math-block">
$$
\mathrm{KL}(P'\|P)=\mathrm{KL}(\pi'_0\|\pi_0)+\mathbb E_{X_{0:T}\sim P'}\int_0^T\Big[\sum_{y\neq X_t}\Big(Q'_t\log\frac{Q'_t}{Q_t}\Big)(X_t,y)+(Q'_t-Q_t)(X_t,X_t)\Big]dt
\tag{7.23}
$$
</div>

它是用「停留在某位置的速率」（即停留率）写出的 CTMC 间 KL 散度的等价表达式。□

这一分解表明：两条 CTMC 路径测度之间的 KL 散度，等于其初始边缘之差，加上跳跃时刻生成元矩阵的时间积分 KL 散度之和，其中状态 @@MI585f74@@ 跳至新状态 @@MI795c6e657120585f74@@。这为离散 Schrödinger 桥问题提供了直观解释：它在所有匹配边缘的 Markov 过程中，挑选跳跃动力学与参考动力学在 KL 意义下偏差最小的那一个。在连续状态空间中，我们把典范的参考过程定义为带有参考漂移 @@MI66@@（常取 @@MI663a3d30@@）的 Brownian 运动；这里我们同样可以在下面给出参考生成元 @@MI515e30@@ 的两种常见形式。

**CTMC 的参考生成元的形式**

定义 CTMC @@MI51@@ 的参考生成元 @@MI515e30@@ 是基线离散随机动力学，它只被做最小幅度的重加权，以满足规定的边缘约束。@@MI515e30@@ 的选择从根本上改变了 (Discrete SB Problem) 的解。这里我们强调两种常见选择：均匀生成元与预训练生成元。

**均匀生成元** 均匀生成元 @@MI515e305f74@@ 定义为：

<div class="math-block">
$$
Q^0_t(x,y)=
\begin{cases}
\dfrac{\gamma(t)}{|\mathcal X|-1}, & y\neq x\\[6pt]
-\gamma(t), & y=x
\end{cases}
\tag{Uniform Generator}
$$
</div>

它对应一个齐次跳跃过程：在时刻 @@MI74@@，从任意状态 @@MI785c696e5c6d61746863616c2058@@ 出发，以速率 @@MI2d5c67616d6d61287429@@ 保持不变，并以均匀的方式跳至任意其他状态 @@MI795c6e65712078@@。这意味着最优生成元 @@MI515e5c73746172@@ 完全由边缘约束决定。它可以被解释为纯 Brownian 运动的离散状态空间类比，适用于先验动力学未知的场合。

**基线转移生成元** 另一种更具结构的选择，是用系统自然动力学的基线转移速率、或来自预训练模型的转移速率，来定义参考生成元 @@MI515e305f74@@；该模型是从数据样本中训练出来、用以刻画系统动力学的。这种选择把关于「哪些转移是合理的」的先验知识嵌入参考过程。此时 Schrödinger 桥只相当于对预训练动力学做最小幅度的修正，以满足规定的边缘。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_21.webp" alt="图 21" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 21</span>离散 Schrödinger 桥问题。离散 SB 问题寻求一条受控 CTMC 路径测度 @@MI505e5c73746172@@，使其在 KL 散度意义下最接近参考 CTMC @@MI51@@，同时匹配规定的边缘分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@。上：次优受控路径测度 @@MI505e75@@（生成元 @@MI515e75@@）下的 CTMC 轨迹。下：在保持终端边缘的同时，最小化与参考生成元 @@MI515e30@@ 的 KL 散度所得到的 Schrödinger 桥路径测度 @@MI505e5c73746172@@（生成元 @@MI515e5c73746172@@）下的 CTMC 轨迹。</figcaption>
</figure>

虽然我们已经定义了 (Discrete SB Problem) 目标并给出了参考生成元的常见形式，但如何优化生成元，使其在保持边缘约束的同时给出最优 CTMC，仍是未知的。在第 7 章余下的部分，我们介绍求解离散 SB 问题的两种具体方法，它们各自都与连续状态空间中的方法有深刻联系。具体而言，我们引入 CTMC 的随机最优控制（SOC）——它把第 3 章的 SOC 思想推广到离散状态空间；以及离散扩散 Schrödinger 桥匹配——它把第 4.5 节的 Markov 投影与 reciprocal 投影思想、以及第 6.3 节的扩散 Schrödinger 桥匹配算法推广到离散状态空间。

## 7.3 CTMC 的随机最优控制

前置：第 3 节

就像在连续状态空间中一样，我们可以把 SB 问题重新表述为随机最优控制（SOC）问题：其中 Schrödinger 桥对应于从任意中间状态到目标分布中某个状态的代价最低路径。本节建立离散状态空间中 SOC 的理论基础，并着重指出它与连续状态空间表述的差异；这些差异将引导我们在第 7.4 节中明确写出可用 SOC 切实求解离散 SB 问题的目标。

首先，我们定义代价泛函 @@MI4a28782c743b75293a5c6d61746863616c20585c74696d65735b302c545d5c746f5c6d61746862622052@@，它给出受控路径测度 @@MI505e75@@ 下从中间状态 @@MI785c696e5c6d61746863616c2058@@ 到目标分布 @@MI5c70695f54@@ 的 cost-to-go：

<div class="math-block">
$$
J(x,t;u):=\mathbb E_{X^u_{0:T}\sim P^u}\Big[\int_0^T\sum_{y\neq X^u_s}C_t(X^u_s,y)\,ds+\Phi(X^u_T)\ \Big|\ X^u_t=x\Big]
\tag{7.24}
$$
</div>

它度量从时刻 @@MI74@@ 到终端时刻 @@MI54@@ 累积的运行代价 @@MI435f7428782c7929@@ 的期望，以及终端代价 @@MI5c5068692878293a5c6d61746863616c20585c746f5c6d61746862622052@@。运行代价定义为受控生成元 @@MI515e755f74@@ 与参考生成元 @@MI515e305f74@@ 之间的瞬时 KL 散度：

<div class="math-block">
$$
C_t(x,y):=\mathrm{KL}(p^u_t\|q_t)=\Big(Q^u_t\log\frac{Q^u_t}{Q^0_t}-Q^u_t+Q^0_t\Big)(x,y)
\tag{7.25}
$$
</div>

SOC 问题的目标是确定最优控制生成元 @@MI515e5c737461723a3d515e7b755e5c737461727d@@，它使 cost-to-go 泛函最小：

<div class="math-block">
$$
J^\star(x,t;u^\star):=\inf_{P^u}J(x,t;u),\qquad\forall(x,t)\in\mathcal X\times[0,T]
\tag{7.26}
$$
</div>

它生成最优 CTMC 路径测度 @@MI505e5c737461723a3d505e7b755e5c737461727d@@，其生成元为 @@MI515e5c737461725f743a3d515e7b755e5c737461727d5f74@@。与连续情形类似，最优 cost-to-go 满足（Bellman 最优性原理）。对一个小的时间增量 @@MI5c44656c74612074@@，代价分解为 @@MI5b742c742b5c44656c746120745d@@ 上累积的代价，加上从 @@MI742b5c44656c74612074@@ 之后的最优代价：

<div class="math-block">
$$
\begin{aligned}
J^\star(x,t;u^\star)&=\inf_{P^u}\mathbb E_{X^u_{t:T}\sim P^u}\Big[\Big(\int_t^{t+\Delta t}+\int_{t+\Delta t}^T\Big)\sum_{y\neq X^u_s}C_t(X^u_s,y)\,ds+\Phi(X^u_T)\ \Big|\ X^u_t=x\Big]\\
&=\inf_{P^u}\Big\{\underbrace{\Delta t\sum_{y\neq x}C_t(x,y)+O(\Delta t^2)}_{\text{区间 }t\to t+\Delta t\text{ 上跳跃的最优代价}}+\underbrace{\mathbb E_{X^u_{t+\Delta t:T}\sim P^u}\big[J^\star(X^u_{t+\Delta t},t+\Delta t)\mid X^u_t=x\big]}_{\text{区间 }t+\Delta t\to T\text{ 上所有跳跃的最优代价}}\Big\}
\end{aligned}
\tag{7.27}
$$
</div>

最优受控测度 @@MI505e5c73746172@@ 可以通过把价值函数 @@MI565f74@@ 定义为最优 cost-to-go 来得到，即 @@MI565f742878293a3d4a5e5c7374617228782c743b755e5c7374617229@@，由此给出动态规划关系：

<div class="math-block">
$$
V_t(x)=\inf_{P^u}\Big\{\Delta t\sum_{y\neq x}C_t(x,y)+O(\Delta t^2)+\mathbb E_{X^u_{t+\Delta t:T}\sim P^u}\big[V_{t+\Delta t}(X^u_{t+\Delta t})\mid X^u_t=x\big]\Big\}
\tag{7.28}
$$
</div>

由于在 @@MI743d54@@ 时不再产生运行代价 @@MI435f74@@，终端价值函数等于终端代价：@@MI565f542878293d5c506869287829@@。

为显式刻画求解 (7.27) 中随机最优控制问题的最优 CTMC 动力学，我们分若干步推出最优过程的结构。核心目标是把 SOC 问题的动态规划表述与 Schrödinger 桥背后的变测度（change-of-measure）视角联系起来。具体而言，我们先确定最优受控生成元 @@MI515e5c73746172@@ 的形式，再通过 Hamilton–Jacobi–Bellman 方程刻画价值函数，最后用这些结果恢复最优路径测度 @@MI505e5c73746172@@ 及其关于参考过程的似然比。推导按如下顺序进行：

（i）我们推出刻画路径律的最优生成元 @@MI515e5c737461725f74@@ 的形式，该路径律来自求解 (7.27) 中 SOC 问题的路径测度 @@MI505e5c73746172@@（命题 7.6）。

（ii）我们证明 (7.28) 中的价值函数满足 Hamilton–Jacobi–Bellman 方程（推论 7.8）。

（iv）我们推出求解该 SOC 问题的最优路径测度 @@MI505e5c73746172@@ 的形式（命题 7.9）。

（iii）最后，我们推出最优路径测度 @@MI505e5c73746172@@ 与参考路径测度 @@MI51@@ 之间的 Radon–Nikodym 导数（RND）（命题 7.10）。

这些理论思想合在一起，将构成用 SOC 求解离散 SB 的基础。我们从关于价值函数 @@MI565f74@@（7.28）推导最优生成元 @@MI515e5c737461725f74@@ 出发，而这自然会引出价值函数满足 HJB 方程的证明。

**命题 7.6**（最优生成元）给定参考过程 @@MI51@@ 的生成元 @@MI515e305f74@@，求解 (7.27) 中 SOC 问题的最优过程 @@MI505e5c73746172@@ 的生成元 @@MI515e5c737461725f74@@ 具有如下形式：

<div class="math-block">
$$
Q^\star_t(x,y)=Q^0_t(x,y)e^{V_t(x)-V_t(y)},\qquad\forall x,y\in\mathcal X
\tag{Optimal Generator}
$$
</div>

其中 @@MI565f743a5c6d61746863616c20585c746f5c6d61746862622052@@ 是 (7.28) 中定义的价值函数。

**证明.** 首先，把定义 Bellman 递推的价值函数 (7.28) 的第二项展开，得：

<div class="math-block">
$$
\begin{aligned}
&\inf_{P^u}\mathbb E_{X^u_{t+\Delta t:T}\sim P^u}\big[V_{t+\Delta t}(X^u_{t+\Delta t})\mid X^u_t=x\big]\\
&=\inf_{P^u}\Big[\sum_{y\in\mathcal X}V_{t+\Delta t}(y)P^u(X^u_{t+\Delta t}=y\mid X^u_t=x)\Big]\\
&\overset{\text{(7.4)}}{=}\inf_{P^u}\Big[\sum_{y\in\mathcal X}V_{t+\Delta t}(y)\big(1_{x=y}+\Delta t\,Q^u_t(x,y)+O(\Delta t^2)\big)\Big]\\
&=\inf_{P^u}\Big[\underbrace{V_{t+\Delta t}(x)\big(1_{x=y}+\Delta t\,Q^u_t(x,x)\big)}_{\text{情形 }y=x}+\underbrace{\sum_{y\neq x}V_{t+\Delta t}(y)\Delta t\,Q^u_t(x,y)}_{\text{情形 }y\neq x}+O(\Delta t^2)\Big]
\end{aligned}
\tag{7.29}
$$
</div>

对任意 CTMC 生成元，从给定状态 @@MI78@@ 到所有状态 @@MI795c696e5c6d61746863616c2058@@ 的转移速率之和必为零，即 @@MI515f7428782c78293d2d5c73756d5f7b795c6e657120787d515f7428782c7929@@；把它代入 (7.29) 得：

<div class="math-block">
$$
\begin{aligned}
&\inf_{P^u}\mathbb E_{X^u_{t+\Delta t:T}\sim P^u}\big[V_{t+\Delta t}(X^u_{t+\Delta t})\mid X^u_t=x\big]\\
&=\inf_{P^u}\Big[V_{t+\Delta t}(x)\Big(1_{x=y}-\Delta t\sum_{y\neq x}Q^u_t(x,y)\Big)+\sum_{y\neq x}V_{t+\Delta t}(y)\Delta t\,Q^u_t(x,y)+O(\Delta t^2)\Big]\\
&=\inf_{P^u}\Big[V_{t+\Delta t}(x)-\Delta t\sum_{x\neq y}V_{t+\Delta t}(x)Q^u_t(x,y)+\Delta t\sum_{x\neq y}V_{t+\Delta t}(y)Q^u_t(x,y)+O(\Delta t^2)\Big]\\
&=V_{t+\Delta t}(x)+\Delta t\inf_{P^u}\Big[\sum_{x\neq y}Q^u_t(x,y)\big(V_{t+\Delta t}(y)-V_{t+\Delta t}(x)\big)\Big]+O(\Delta t^2)
\end{aligned}
\tag{7.30}
$$
</div>

把它代回 (7.28)，我们有：

<div class="math-block">
$$
V_t(x)=\inf_{P^u}\Big\{\Delta t\sum_{y\neq x}C_t(x,y)+O(\Delta t^2)+V_{t+\Delta t}(x)+\Delta t\sum_{y\neq x}Q^u_t(x,y)\big(V_{t+\Delta t}(y)-V_{t+\Delta t}(x)\big)+O(\Delta t^2)\Big\}
$$
</div>

<div class="math-block">
$$
V_t(x)-V_{t+\Delta t}(x)=\inf_{P^u}\Big\{\Delta t\sum_{y\neq x}C_t(x,y)+\Delta t\sum_{y\neq x}Q^u_t(x,y)\big(V_{t+\Delta t}(y)-V_{t+\Delta t}(x)\big)\Big\}+O(\Delta t^2)
$$
</div>

<div class="math-block">
$$
V_{t+\Delta t}(x)-V_t(x)=-\inf_{P^u}\Big\{\Delta t\sum_{y\neq x}C_t(x,y)+\Delta t\sum_{y\neq x}Q^u_t(x,y)\big(V_{t+\Delta t}(y)-V_{t+\Delta t}(x)\big)\Big\}+O(\Delta t^2)
\tag{7.31}
$$
</div>

这里我们重排 Bellman 递推，写出前向差分 @@MI565f7b742b5c44656c746120747d2878292d565f74287829@@，这会在下确界前引入一个负号。两边除以 @@MI5c44656c74612074@@ 并取极限 @@MI5c44656c746120745c746f2030@@，即得时间导数 @@MI5c7061727469616c5f7420565f74@@：

<div class="math-block">
$$
\partial_t V_t(x)=\lim_{\Delta t\to 0}\Big\{\frac{V_{t+\Delta t}(x)-V_t(x)}{\Delta t}\Big\}=-\inf_{P^u}\Big\{\sum_{y\neq x}\underbrace{\big(C_t(x,y)+Q^u_t(x,y)(V_t(y)-V_t(x))\big)}_{f(Q^u_t)}\Big\}
\tag{7.32}
$$
</div>

对所有 @@MI785c6e65712079@@，把 @@MI6628515e755f7429@@ 定义为下确界内的函数，并把 @@MI435f7428782c7929@@ 展开为 (7.27) 中的 KL 散度，再对 @@MI515e755f74@@ 求导 @@MI662728515e755f7429@@，得：

<div class="math-block">
$$
f(Q^u_t)=\Big(Q^u_t\log\frac{Q^u_t}{Q^0_t}\Big)(x,y)-Q^u_t(x,y)+Q^0_t(x,y)+Q^u_t(x,y)\big(V_t(y)-V_t(x)\big)
\tag{7.33}
$$
</div>

<div class="math-block">
$$
f'(Q^u_t)=\log\frac{Q^u_t}{Q^0_t}(x,y)+V_t(y)-V_t(x)
\tag{7.34}
$$
</div>

令 @@MI662728515e755f74293d30@@ 得到极小点 @@MI515e5c737461725f74@@：

<div class="math-block">
$$
\log\frac{Q^\star_t}{Q^0_t}(x,y)=V_t(x)-V_t(y)\quad\Longrightarrow\quad Q^\star_t(x,y)=Q^0_t(x,y)e^{V_t(x)-V_t(y)}
\tag{7.35}
$$
</div>

这正是最优生成元的形式。□

从结果 (7.35) 还可以看到，把指数写成比值，我们就得到类似于第 4.4 节所述 Doob h-变换的形式（针对 CTMC）。
**注记 7.7**（CTMC 的 Doob h-变换）最优生成元 @@MI515e5c737461725f74@@ 是参考生成元 @@MI515e305f74@@ 的 Doob h-变换，其中 @@MI68@@ 函数定义为价值函数的指数，@@MI6828782c74293a3d655e7b2d565f742878297d@@：

<div class="math-block">
$$
Q^\star_t(x,y)=Q^0_t(x,y)\frac{e^{V_t(x)}}{e^{V_t(y)}}=Q^0_t(x,y)\frac{e^{-V_t(y)}}{e^{-V_t(x)}}=:Q^0_t(x,y)\frac{h(y,t)}{h(x,t)}
\tag{7.36}
$$
</div>

它可以解释为把生成元向那些使 @@MI565f742878293a3d4a5e5c7374617228782c743b755e5c7374617229@@ 所定义的最优 cost-to-go 最小的状态 @@MI79@@ 倾斜（tilt）。

现在我们来证明价值函数满足 HJB 方程，这与我们在第 2.7 节连续状态空间中的推导相类似。关键在于，它把离散 SOC 问题定义为一个非线性 PDE，而该 PDE 可以通过取指数变换为线性方程——这一变换相当于第 2.8 节所讨论的 Hopf–Cole 变换的离散类比。

**推论 7.8**（Hamilton–Jacobi–Bellman 方程）(7.28) 中的价值函数满足 Hamilton–Jacobi–Bellman 方程，其定义为：

<div class="math-block">
$$
\partial_t V_t(x)=\sum_{y\neq x}Q^0_t(x,y)\big(e^{V_t(x)-V_t(y)}-1\big)\quad\Longleftrightarrow\quad\partial_t e^{-V_t(x)}=\sum_{y\neq x}Q^0_t(x,y)\big(e^{-V_t(x)}-e^{-V_t(y)}\big)
$$
</div>

**证明.** 为证明这一点，我们把 (Optimal Generator) 中定义的最优生成元 @@MI515e5c737461725f743d515e305f7420655e7b565f742878292d565f742879297d@@ 的最终形式代入 (7.32) 中 @@MI5c7061727469616c5f7420565f74@@ 的方程，得：

<div class="math-block">
$$
\begin{aligned}
\partial_t V_t(x)&=-\sum_{y\neq x}\Big[Q^\star_t\log\frac{Q^\star_t}{Q^0_t}-Q^\star_t+Q^0_t+Q^\star_t\big(V_t(y)-V_t(x)\big)\Big]\\
&=-\sum_{y\neq x}\Big[Q^0_t e^{V_t(x)-V_t(y)}\log\frac{Q^0_t e^{V_t(x)-V_t(y)}}{Q^0_t}-Q^0_t e^{V_t(x)-V_t(y)}+Q^0_t+Q^0_t e^{V_t(x)-V_t(y)}\big(V_t(y)-V_t(x)\big)\Big]\\
&=-\sum_{y\neq x}\Big[-Q^0_t e^{V_t(x)-V_t(y)}\big(V_t(y)-V_t(x)\big)-Q^0_t e^{V_t(y)-V_t(x)}+Q^0_t+Q^0_t(x,y)e^{V_t(x)-V_t(y)}\big(V_t(y)-V_t(x)\big)\Big]\\
&=-\sum_{y\neq x}Q^0_t\big(1-e^{V_t(x)-V_t(y)}\big)=\sum_{y\neq x}Q^0_t\big(e^{V_t(x)-V_t(y)}-1\big)
\end{aligned}
\tag{7.37}
$$
</div>

这就给出了推论中的第一个 HJB 方程。为得到第二个表达式，对 @@MI655e7b2d565f742878297d@@ 求导并应用链式法则，得：

<div class="math-block">
$$
\partial_t e^{-V_t(x)}=e^{-V_t(x)}\partial_t V_t(x)\overset{\text{(7.37)}}{=}e^{-V_t(x)}\sum_{y\neq x}Q^0_t(x,y)\big(e^{V_t(x)-V_t(y)}-1\big)=\sum_{y\neq x}Q^0_t(x,y)\big(e^{-V_t(y)}-e^{-V_t(x)}\big)
\tag{7.38}
$$
</div>

这就是推论中的第二个 HJB 方程。□

利用这一推论，我们可以推出最优路径测度，它可以用价值函数 @@MI565f74287829@@ 表示。

**命题 7.9**（最优路径测度）给定价值函数 @@MI565f74287829@@，最优路径测度 @@MI505e5c73746172@@ 可表为：

<div class="math-block">
$$
p^\star_t(x)=\frac{1}{Z_t}q_t(x)e^{-V_t(x)},\qquad Z_t:=\mathbb E_{x\sim q_t}\big[e^{-V_t(x)}\big]
\tag{7.39}
$$
</div>

**证明.** 由注记 7.7，我们可以把 @@MI505e5c73746172@@ 下状态 @@MI785c696e5c6d61746863616c2058@@ 的概率看作它在参考测度下的概率被函数 @@MI6828782c74293a3d655e7b2d565f742878297d@@ 倾斜后的结果，由此得到 @@MI5c78695f742878293d5c667261637b317d7b5a7d715f74287829655e7b2d565f742878297d@@，其中 @@MI5a@@ 是归一化因子。为说明 @@MI5c7869287829@@ 确实是最优路径测度，我们需要验证它满足最优生成元 @@MI515e5c737461725f74@@ 对应的 Kolmogorov 前向方程（见命题 7.1）。首先，求偏导得：

<div class="math-block">
$$
\partial_t\xi_t(x)=\partial_t\Big(\frac{1}{Z}q_t(x)e^{-V_t(x)}\Big)=\frac{1}{Z}\Big(e^{-V_t(x)}\partial_t q_t(x)+q_t(x)\partial_t e^{-V_t(x)}\Big)
\tag{7.40}
$$
</div>

把引理 7.1 的 Kolmogorov 前向方程用于参考路径测度 @@MI51@@，并代入推论 7.8 的 HJB 方程，我们有：

<div class="math-block">
$$
\partial_t p^0_t(x)=\sum_{x\neq y}\big(Q^0_t(y,x)q_t(y)-Q^0_t(x,y)q_t(x)\big)
\tag{7.41}
$$
</div>

<div class="math-block">
$$
\partial_t e^{-V_t(x)}=\sum_{x\neq y}Q^0_t(x,y)\big(e^{-V_t(x)}-e^{-V_t(y)}\big)
\tag{7.42}
$$
</div>

把它们代回 (7.40)，得：

<div class="math-block">
$$
\begin{aligned}
\partial_t\xi_t(x)&=\frac{1}{Z}\Big[e^{-V_t(x)}\sum_{x\neq y}\big(Q^0_t(y,x)q_t(y)-Q^0_t(x,y)q_t(x)\big)+q_t(x)\sum_{x\neq y}Q^0_t(x,y)\big(e^{-V_t(x)}-e^{-V_t(y)}\big)\Big]\\
&=\sum_{x\neq y}\Big[Q^0_t(y,x)\frac{1}{Z}q_t(y)e^{-V_t(x)}-Q^0_t(x,y)\frac{1}{Z}q_t(x)e^{-V_t(x)}+\underbrace{Q^0_t(x,y)\frac{1}{Z}q_t(x)e^{-V_t(x)}}_{=0}-Q^0_t(x,y)\frac{1}{Z}q_t(x)e^{-V_t(y)}\Big]\\
&=\sum_{x\neq y}\Big[Q^0_t(y,x)\underbrace{\frac{1}{Z}q_t(y)e^{-V_t(y)}}_{=:\xi_t(y)}e^{V_t(x)-V_t(y)}-Q^0_t(x,y)\underbrace{\frac{1}{Z}q_t(x)e^{-V_t(x)}}_{=:\xi_t(x)}e^{V_t(x)-V_t(y)}\Big]\\
&=\sum_{x\neq y}\Big[\underbrace{Q^0_t(y,x)e^{V_t(x)-V_t(y)}}_{=:Q^\star_t(y,x)}\xi_t(y)-\underbrace{Q^0_t(x,y)e^{V_t(x)-V_t(y)}}_{=:Q^\star_t(x,y)}\xi_t(x)\Big]\\
&=\sum_{x\neq y}\big(Q^\star_t(y,x)\xi_t(y)-Q^\star_t(x,y)\xi_t(x)\big)
\end{aligned}
\tag{7.43}
$$
</div>

这恰是定义最优路径测度 @@MI505e5c73746172@@ 的生成元 @@MI515e5c737461725f74@@ 的 Kolmogorov 前向方程。由于我们在引理 7.1 中已证明 Kolmogorov 前向方程的解是唯一的，故已证得 @@MI705e5c737461725f742878293d5c667261637b317d7b5a7d715f74287829655e7b2d565f742878297d@@。我们如下定出使概率分布归一化（即 @@MI5c73756d5f7b785c696e5c6d61746863616c20587d705e5c737461725f742878293d31@@）的 @@MI5a5f74@@：

<div class="math-block">
$$
\sum_{x\in\mathcal X}p^\star_t(x)=\frac{1}{Z_t}\sum_{x\in\mathcal X}q_t(x)e^{-V_t(x)}=1\quad\Longrightarrow\quad Z_t=\sum_{x\in\mathcal X}q_t(x)e^{-V_t(x)}=\mathbb E_{x\sim q_t}\big[e^{-V_t(x)}\big]
\tag{7.44}
$$
</div>

至此，最优路径测度的证明完成。□

利用最优路径测度的这一形式 @@MI705e5c737461725f742878293d5c667261637b317d7b5a7d715f74287829655e7b2d565f742878297d@@，我们现在可以推导最优路径测度与参考路径测度之间的 RND。
**命题 7.10**（最优路径测度与参考路径测度的 Radon–Nikodym 导数）生成元为 @@MI515e5c737461725f74@@ 的最优路径测度 @@MI505e5c73746172@@ 与生成元为 @@MI515e305f74@@ 的参考路径测度 @@MI51@@ 的 Radon–Nikodym 导数（RND）为：

<div class="math-block">
$$
\frac{dP^\star}{dQ}(X_{0:T})=\frac{1}{Z}e^{-\Phi(X_T)},\qquad Z:=\mathbb E_{x\sim q_T}\big[e^{-\Phi(X_T)}\big]
\tag{Optimal RND}
$$
</div>

其中 @@MI5c5068692878293a5c6d61746863616c20585c746f5c6d61746862622052@@ 是终端代价函数。

**证明.** 从命题 7.4 中两条 CTMC 路径测度之间 RND 的定义出发，可写：

<div class="math-block">
$$
\log\frac{dP^\star}{dQ}(X_{0:T})=\log\frac{p^\star_0(X_0)}{q_0(X_0)}+\sum_{t:\,X_{t^-}\neq X_t}\log\frac{Q^\star_t(X_{t^-},X_t)}{Q^0_t(X_{t^-},X_t)}+\int_0^T\sum_{y\neq X_t}(Q^0_t-Q^\star_t)(X_t,y)\,dt
\tag{7.45}
$$
</div>

现在，代入命题 7.9 的最优路径概率 @@MI705e5c737461725f302878293d5c667261637b317d7b5a7d715f30287829655e7b2d565f302878297d@@ 与命题 7.6 的最优生成元 @@MI515e5c7374617228782c79293d515e305f7428782c7929655e7b565f742878292d565f742879297d@@，得：

<div class="math-block">
$$
\begin{aligned}
\log\frac{dP^\star}{dQ}(X_{0:T})&=\log\frac{\frac{1}{Z_0}q_0e^{-V_0(X_0)}}{q_0(X_0)}+\sum_{t:\,X_{t^-}\neq X_t}\log\frac{Q^0_t(X_{t^-},X_t)e^{V_t(X_{t^-})-V_t(X_t)}}{Q^0_t(X_{t^-},X_t)}+\int_0^T\sum_{y\neq X_t}\big(Q^0_t(X_t,y)-Q^0_t(X_t,y)e^{V_t(X_t)-V_t(y)}\big)dt\\
&=-V_0(X_0)-\log Z_0+\sum_{t:\,X_{t^-}\neq X_t}\big(V_t(X_{t^-})-V_t(X_t)\big)+\int_0^T\sum_{y\neq X_t}Q^0_t(X_t,y)\big(1-e^{V_t(X_t)-V_t(y)}\big)dt
\end{aligned}
\tag{7.46}
$$
</div>

由于 CTMC 是分段 càdlàg 函数，可定义跳时刻 @@MI303d745f303c745f313c5c646f74733c745f6b3c5c646f74733c745f7b4b2d317d3c745f4b3d54@@。于是在时间区间 @@MI5b745f6b2c745f7b6b2b317d5d@@ 内状态 @@MI585f7b745f6b7d@@ 保持不动，直到左极限 @@MI585f7b745e2d5f7b6b2b317d7d@@ 处跳到状态 @@MI585f7b745f7b6b2b317d7d@@。因此，可以把所有时间步上的价值差定义为：每个时间区间 @@MI5b745f6b2c745f7b6b2b317d5d@@ 内处于状态 @@MI585f7b745f6b7d@@ 时价值的变化之和，加上状态 @@MI585f7b745f6b7d@@ 与 @@MI585f7b745f7b6b2b317d7d@@ 之间跳跃时的价值变化，即：

<div class="math-block">
$$
\begin{aligned}
V_T(X_T)-V_0(X_0)&=\sum_{k=0}^{K-1}\big(V_{t_{k+1}}(X_{t_k})-V_{t_k}(X_{t_k})\big)+\sum_{k=1}^{K-1}\big(V_{t_k}(X_{t_k})-V_{t_k}(X_{t_{k-1}})\big)\\
&=\sum_{k=0}^{K-1}\int_{t_k}^{t_{k+1}}\partial_t V_t(X_t)\,dt+\sum_{t:\,X_{t^-}\neq X_t}\big(V_t(X_t)-V_t(X_{t^-})\big)\\
&=\int_0^T\partial_t V_t(X_t)\,dt+\sum_{t:\,X_{t^-}\neq X_t}\big(V_t(X_t)-V_t(X_{t^-})\big)
\end{aligned}
\tag{7.47}
$$
</div>

把 @@MI565f3028585f3029@@ 分离出来，并代入推论 7.8 的 HJB 方程，得：

<div class="math-block">
$$
\begin{aligned}
-V_0(X_0)&=-V_T(X_T)+\int_0^T\partial_t V_t(X_t)\,dt+\sum_{t:\,X_{t^-}\neq X_t}\big(V_t(X_t)-V_t(X_{t^-})\big)\\
&=-V_T(X_T)+\int_0^T\sum_{y\neq X_t}Q^0_t(X_t,y)\big(e^{V_t(X_t)-V_t(y)}-1\big)dt+\sum_{t:\,X_{t^-}\neq X_t}\big(V_t(X_t)-V_t(X_{t^-})\big)
\end{aligned}
\tag{7.48}
$$
</div>

最后，把 (7.48) 代回 (7.46) 并消去同类项，得：

<div class="math-block">
$$
\log\frac{dP^\star}{dQ}(X_{0:T})=-V_T(X_T)-\log Z_0\quad\Longrightarrow\quad\frac{dP^\star}{dQ}(X_{0:T})=\frac{1}{Z_0}e^{-V_T(X_T)}
\tag{7.49}
$$
</div>

这就给出了求解 SOC 问题的 CTMC 与参考路径测度之间 RND 的形式。代入 @@MI565f5428585f54293d5c50686928585f5429@@ 即得最终结果。□

推出 CTMC 的随机最优控制表述之后，我们已证明：最优动力学来自对参考生成元的指数倾斜（exponential tilting），且由此得到的最优路径测度 @@MI505e5c73746172@@ 关于参考 CTMC @@MI51@@ 有一个简单的 Radon–Nikodym 导数。特别地，似然比只依赖于终端价值函数 @@MI565f5428585f5429@@，这揭示了 SOC 的解可以解释为路径空间上的熵正则化变测度（entropy-regularized change of measure）。

从这一视角看，求解 SOC 问题等价于计算路径测度的 KL 投影：最优受控过程是满足所需终端价值约束、同时最接近参考动力学的过程。这一观察与 Schrödinger 桥问题直接衔接。下一节中，我们将用 SOC 框架显式地表述离散 Schrödinger 桥，从而把第 3.3 节中发展的目标适配到离散状态空间，并给出学习最优 CTMC 动力学的实用算法。

## 7.4 用随机最优控制的离散 Schrödinger 桥

前置：第 3.3 节

基于第 7.3 节对 CTMC 的 SOC 构造，我们现在可以把 (Discrete SB Problem) 显式地写成随机最优控制泛函的形式：它包含一个运行代价，对应受控桥测度 @@MI505e75@@ 与参考测度 @@MI51@@ 之间的 KL 散度；以及一个终端代价，确保最优过程满足终端约束 @@MI585f545c73696d5c70695f54@@。

**定义 7.11**（用 SOC 表述的离散 Schrödinger 桥问题）考虑如下离散 SB 问题：@@MI515e305f74@@ 是参考 CTMC @@MI51@@ 的生成元，@@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d61746863616c205829@@ 是有限状态空间 @@MI5c6d61746863616c2058@@ 上的初始约束与终端约束。离散 Schrödinger 桥问题可以表述为一个随机最优控制（SOC）问题，它寻求受控 CTMC @@MI505e75@@ 的受控生成元 @@MI515e755f74@@，使下述泛函最小：

<div class="math-block">
$$
\inf_{P^u}\mathbb E_{X^u_{0:T}\sim P^u}\Big[\int_0^T\sum_{y\neq X^u_t}C_t(X^u_t,y)\,dt+\Phi(X^u_T)\Big],\qquad X^u_0\sim\pi_0
\tag{Discrete SB-SOC Objective}
$$
</div>

其中运行代价 @@MI435f7428782c79293a5c6d61746863616c20585c74696d65735c6d61746863616c20585c746f5c6d61746862622052@@ 与终端代价 @@MI5c5068692878293a5c6d61746863616c20585c746f5c6d61746862622052@@ 定义为：

<div class="math-block">
$$
C_t(X^u_t,y):=\mathrm{KL}(p^u_t\|q_t)=\Big(Q^u_t\log\frac{Q^u_t}{Q^0_t}-Q^u_t+Q^0_t\Big)(X^u_t,y),\qquad \Phi(X^u_T)=\log\frac{\hat\varphi(X^u_T)}{\pi_T(X^u_T)}
\tag{7.50}
$$
</div>

最优受控过程 @@MI505e5c73746172@@ 定义了 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间关于参考动力学 @@MI515e305f74@@ 的 Schrödinger 桥。

既然已经确立 SOC 问题可以在离散状态空间中求解，我们就可以容易地改编第 3.3 节定义的目标，来求解离散变量的 SB-SOC 问题（Nüsken et al., 2021; Zhu et al., 2025）。

**定义 7.12**（离散相对熵（RE）损失）受控路径测度 @@MI505e75@@ 与最优路径测度 @@MI505e5c73746172@@ 之间的相对熵（RE）损失定义为如下 KL 散度：

<div class="math-block">
$$
\mathcal L_{\mathrm{RE}}(P^u,P^\star):=\mathrm{KL}(P^u\|P^\star)=\mathbb E_{P^u}\Big[\log\frac{dP^u}{dP^\star}\Big]=\mathbb E_{P^u}\Big[\log\frac{dP^u}{dQ}-\log\frac{dP^\star}{dQ}\Big]
\tag{Discrete RE Objective}
$$
</div>

它可以用受控生成元与参考生成元 @@MI515e75@@ 与 @@MI515e30@@ 写成：

<div class="math-block">
$$
\mathcal L_{\mathrm{RE}}(Q^u):=\mathbb E_{X^u_{0:T}\sim P^u}\Big[\underbrace{\int_0^T\sum_{y\neq X^u_t}\Big(Q^u_t\log\frac{Q^u_t}{Q^0_t}+Q^0_t-Q^u_t\Big)(X^u_t,y)}_{\log\frac{dP^u}{dQ}}+\underbrace{V_T(X^u_T)+\log Z_0}_{-\log\frac{dP^\star}{dQ}}\Big]
\tag{Discrete RE Loss}
$$
</div>

正如第 3.3 节所讨论，(Discrete RE Objective) 需要对整条随机轨迹模拟做反向传播，因此我们可以用 (RERF Loss) 作为 (Discrete RE Objective) 的实用替代损失。
接下来，我们把 (CE Loss) 适配到离散状态空间。与定义 3.15 类似，训练时对最优路径测度 @@MI505e5c73746172@@ 的期望一般不可计算，因此我们改为在任意路径测度 @@MI505e76@@ 上取期望，并用 @@MI505e5c73746172@@ 与 @@MI505e76@@ 之间的 RND 对对数 RND 重加权。

**定义 7.13**（交叉熵目标）优化受控路径测度 @@MI505e75@@ 以匹配最优路径测度 @@MI505e5c73746172@@ 的交叉熵（CE）损失定义为反向 KL 散度：

<div class="math-block">
$$
\begin{aligned}
\mathcal L_{\mathrm{CE}}(P^u,P^\star)&:=\mathrm{KL}(P^\star\|P^u)=\mathbb E_{P^\star}\Big[\log\frac{dP^\star}{dP^u}\Big]=\mathbb E_{P^v}\Big[\frac{dP^\star}{dP^v}\log\frac{dP^\star}{dP^u}\Big]\\
&=\mathbb E_{P^v}\Big[\frac{dP^\star}{dP^v}\Big(\underbrace{\log\frac{dP^\star}{dQ}}_{\text{关于 }P^u\text{ 为常数}}+\log\frac{dQ}{dP^u}\Big)\Big]=\mathbb E_{P^v}\Big[\frac{dP^\star}{dP^v}\log\frac{dQ}{dP^u}\Big]+C
\end{aligned}
\tag{7.51}
$$
</div>

其中 @@MI5c6c6f675c667261637b64505e5c737461727d7b64517d@@ 关于 @@MI505e75@@ 是加性常数，因此在梯度中消失。CE 目标可以用受控生成元与参考生成元 @@MI515e75@@ 与 @@MI515e30@@ 写成：

<div class="math-block">
$$
\mathcal L_{\mathrm{CE}}(Q^u)=\frac{1}{Z}\mathbb E_{X^v_{0:T}\sim P^v}\Big[e^{W(X^v_{0:T})}\Big(\int_0^T\sum_{y\neq X^v_t}\Big(Q^0_t\log\frac{Q^0_t}{Q^u_t}+Q^u_t-Q^0_t\Big)(X_t,y)\Big)\Big]+C
\tag{7.52}
$$
</div>

其中 @@MI5728585e765f7b303a547d293a3d5c6c6f675c667261637b64505e5c737461727d7b64505e767d28585e765f7b303a547d29@@ 是一个可展开的权重：

<div class="math-block">
$$
\begin{aligned}
W(X^v_{0:T})&:=\log\frac{dP^\star}{dP^v}(X^v_{0:T})=\log\frac{dP^\star}{dQ}(X^v_{0:T})-\log\frac{dP^v}{dQ}(X^v_{0:T})\\
&=\int_0^T\sum_{y\neq X^v_t}\Big(Q^v_t\log\frac{Q^v_t}{Q^0_t}+Q^0_t-Q^v_t\Big)(X^v_t,y)+V_T(X^v_T)+\log Z_0
\end{aligned}
\tag{7.53}
$$
</div>

实践中，采样律通常定义为 stop-gradient 的采样测度 @@MI505e7b5c62617220757d@@（与 L_RERF 中的做法相同），其中 @@MI515e7b5c62617220757d3a3d5c6d617468726d7b73746f70677261647d28515e7529@@ 是不跟踪梯度的受控生成元。

第 3.3 节为连续 SOC 引入的最后一个目标是方差目标与对数方差目标。回忆：当两个分布差异较大时，最优路径测度与受控路径测度之间的 RND 会很高——在 @@MI505e5c73746172@@ 下概率大的路径在 @@MI505e75@@ 下概率小，反之亦然。反之，当两个分布相近时方差小；而当 RND 无论随机路径如何都取常数值（表明两条测度相等）时，方差恰好在零处取得最小值。由于方差目标通常数值不稳定，我们下面只定义对数方差目标。

**定义 7.14**（对数方差目标）优化受控路径测度 @@MI505e75@@ 以匹配最优路径测度 @@MI505e5c73746172@@ 的对数方差（LV）损失定义为：

<div class="math-block">
$$
\mathcal L_{\mathrm{LV}}(P^u,P^\star):=\mathrm{Var}_{P^v}\Big(\log\frac{dP^\star}{dP^u}\Big)=\mathrm{Var}_{P^v}\Big(\log\frac{dP^\star}{dQ}-\log\frac{dP^u}{dQ}\Big)
\tag{7.54}
$$
</div>

它可以用受控生成元与参考生成元 @@MI515e75@@ 与 @@MI515e30@@ 写成：

<div class="math-block">
$$
\mathcal L_{\mathrm{LV}}(Q^u)=\mathrm{Var}_{X^v_{0:T}\sim P^v}\Big(\underbrace{\int_0^T\sum_{y\neq X^v_t}\Big(Q^u_t\log\frac{Q^u_t}{Q^0_t}+Q^0_t-Q^u_t\Big)(X^v_t,y)}_{\log\frac{dP^u}{dQ}(X^v_{0:T})}+\underbrace{V_T(X^v_T)+\log Z_0}_{-\log\frac{dP^\star}{dQ}(X^v_{0:T})}\Big)
\tag{7.55}
$$
</div>

这些目标使我们能够切实求解 (Discrete SB-SOC Objective)：在离散时间步上模拟受控 CTMC @@MI505e75@@，同时计算每次跳跃在参考生成元 @@MI515e30@@ 下的转移速率，用对数 RND 的时间离散形式计算 SOC 目标，并用标准梯度下降优化 @@MI75@@。对步长为 @@MI5c44656c74612074@@ 的均匀离散时间步 @@MI303d745f303c5c646f74733c745f6b3c5c646f74733c745f4b3d54@@，用于计算损失的、离散状态 @@MI28585f7b745f6b7d295f7b6b5c696e5c7b302c5c646f74732c4b5c7d7d@@ 上的对数 RND 可计算为：

<div class="math-block">
$$
\log\frac{dP^u}{dQ}\big((X_{t_k})_{k\in\{0,\dots,K\}}\big)=\sum_{k=0}^{K-1}\Big[\Delta t\Big(Q^u_{t_k}\log\frac{Q^u_{t_k}}{Q^0_{t_k}}+Q^0_{t_k}-Q^u_{t_k}\Big)(X_{t_k},X_{t_{k+1}})\Big]+O(\Delta t^2)
\tag{Discretized Log RND}
$$
</div>

于是，我们可以给出 (Discrete SB-SOC Objective) 训练流程的一般形式（Tang et al., 2025b; Zhu et al., 2025）如下：

**离散 SB-SOC 训练框架**

用上述某个 SOC 目标训练参数化生成元 @@MI515e75@@，通常迭代以下步骤：

（i）用 proposal 生成元 @@MI515e76@@ 采样 @@MI4b@@ 步的离散化轨迹 @@MI28585e765f7b745f6b7d295f7b745c696e5c7b302c5c646f74732c4b5c7d7d@@。或者，若 proposal 生成元不是 @@MI75@@ 且轨迹可复用，则可以把样本存入 replay buffer @@MI5c6d61746863616c2042@@，随后从 @@MI5c6d61746863616c2042@@ 中采样。

（ii）对每条轨迹，计算每个区间 @@MI5b745f6b2c745f7b6b2b317d5d@@ 上的转移速率 @@MI515e305f7b745f6b7d28585f7b745f6b7d2c585f7b745f7b6b2b317d7d29@@ 与 @@MI515e755f7b745f6b7d28585f7b745f6b7d2c585f7b745f7b6b2b317d7d29@@。

（iii）对每条轨迹计算 (Discretized Log RND)，并用它计算某一个 SOC 损失 @@MI5c6d61746863616c204c28515e7529@@。

（iv）用梯度步 @@MI5c6e61626c615f755c6d61746863616c204c28515e7529@@ 优化参数化生成元 @@MI515e75@@。

（v）从步骤（i）重复。

实践中，proposal 生成元 @@MI515e76@@ 通常定义为正在优化的同一个生成元 @@MI515e75@@ 但不跟踪梯度，即 @@MI515e763a3d515e7b5c62617220757d3d5c6d617468726d7b73746f70677261647d28515e7529@@。

SOC 框架给出了一个学习 CTMC 受控生成元 @@MI515e75@@ 的实用流程：从 proposal 生成元 @@MI515e76@@ 采样离散轨迹，并对 @@MI515e75@@ 优化 SOC 目标。这一流程非常适合「拿不到目标分布 @@MI5c70695f54@@ 的样本、只能评估某样本在它之下的似然」的任务；而在配对样本或显式的最优传输映射上优化 Schrödinger 桥，则需要另一种方法。接下来，我们将描述 Markov 投影与 reciprocal 投影在离散状态空间中的推广，它使我们能够直接在初始分布与目标分布的样本上、或来自最优传输耦合 @@MI5c70695e5c737461725f7b302c547d@@ 的配对样本上优化离散 Schrödinger 桥。

## 7.5 离散 Markov 投影与 reciprocal 投影

前置：第 4.5 节

本节把 Markov 投影与 reciprocal 投影的理论推广到离散状态空间；在那里，随机过程由连续时间 Markov 链（CTMC）的生成元刻画。回忆第 4.5 节：Markov 投影在 Markov 动力学类中找出与给定 reciprocal 过程 KL 散度最小的 Markov 过程，而 reciprocal 投影则通过对边界分布条件化来施加端点约束。

<div class="math-block">
$$
M^\star:=\mathrm{proj}_M(\Pi)=\arg\min_{M\in\mathcal M}\mathrm{KL}(\Pi\|M)
\tag{Markovian Projection}
$$
</div>

<div class="math-block">
$$
\Pi^\star:=Q^{\cdot|0,T}M_{0,T}=\mathrm{proj}_R(Q)(P)=\int_{\mathbb R^d\times\mathbb R^d}Q^{\cdot|0,T}(\cdot\mid x_0,x_T)\,dM_{0,T}(x_0,x_T)
\tag{Reciprocal Projection}
$$
</div>

由于本节记号繁多，我们先确立若干记号的含义与简写。

**第 7.5 与 7.6 节的记号**

| 记号 | 含义 |
|---|---|
| @@MI51@@ | 参考 CTMC 路径测度 |
| @@MI515e305f7428782c7929@@ | 参考过程 @@MI51@@ 的生成元 |
| @@MI5c6d61746863616c204d@@ | Markov 类 @@MI5c6d61746863616c204d@@ 中的 Markov CTMC 路径测度 |
| @@MI5c5069@@ | reciprocal 类 @@MI5c6d61746863616c2052285129@@ 中的 CTMC 路径测度 |
| @@MI4d5f742c5c50695f74@@ | Markov 或 reciprocal 路径测度在时刻 @@MI74@@ 的边缘分布 |
| @@MI4d5e5c73746172@@ | reciprocal 桥测度 @@MI5c5069@@ 的 Markov 投影 |
| @@MI515e7b4d5e5c737461727d28782c7929@@ | Markov 投影 @@MI4d5e5c73746172@@ 的生成元 |
| @@MI5c50695e5c73746172@@ | Markov 测度 @@MI4d@@ 的 reciprocal 投影 |
| @@MI5c50695e7b5c63646f745c6d696420307d3d5c50695e7b5c63646f745c6d696420303d785f307d@@ | 以初始状态 @@MI585f303d785f30@@ 为条件的桥的混合。条件测度下的转移记作 @@MI515e7b5c63646f745c6d696420303d785f307d5f7b745c6d696420737d28795c6d6964207829@@，同样以 @@MI785f30@@ 为条件 |
| @@MI515e7b5c50695e7b5c63646f745c6d696420307d7d28782c79293d515e7b5c50695e7b5c63646f745c6d696420303d785f307d7d28782c7929@@ | 以某初始状态 @@MI585f303d785f30@@ 为条件的 reciprocal 过程的生成元 |
| @@MI515e7b5c63646f745c6d696420547d3d515e7b5c63646f745c6d696420543d785f547d@@ | 以终端状态 @@MI585f543d785f54@@ 为条件的参考路径测度。条件测度下的转移记作 @@MI515e7b5c63646f745c6d696420543d785f547d5f7b745c6d696420737d28795c6d6964207829@@，同样以 @@MI785f54@@ 为条件 |
| @@MI515e305f7428782c793b785f5429@@ | 以终端状态 @@MI585f543d785f54@@ 为条件的参考过程 @@MI51@@ 的生成元 |
| @@MI515e7b5c63646f745c6d696420307d3d515e7b5c63646f745c6d696420303d785f307d@@ | 以初始状态 @@MI585f303d785f30@@ 为条件的参考路径测度。条件测度下的转移记作 @@MI515e7b5c63646f745c6d696420303d785f307d5f7b745c6d696420737d28795c6d6964207829@@，同样以 @@MI785f30@@ 为条件 |
| @@MI5c74696c646520515e305f7328782c793b785f3029@@ | 以状态 @@MI585f303d785f30@@ 为条件的参考过程 @@MI51@@ 的反向时间生成元 |
| @@MI515f7b745c6d696420737d28795c6d69642078292c5c205c50695f7b745c6d696420737d28795c6d6964207829@@ | 指定路径测度下从时刻 @@MI73@@ 的状态 @@MI78@@ 到时刻 @@MI74@@ 的状态 @@MI79@@ 的转移密度。是 @@MI515f7b745c6d696420737d28585f743d795c6d696420585f733d7829@@、@@MI5c50695f7b745c6d696420737d28585f743d795c6d696420585f733d7829@@ 的简写 |

我们将推导 Markov 投影与 reciprocal 投影用 CTMC 生成元表示的显式形式，这将为把第 6.3 节的迭代 Markov 拟合（IMF）流程推广到有限状态空间提供理论基础。

（i）首先，我们定义给定 reciprocal 类中的桥测度 @@MI5c50695c696e5c6d61746863616c2052285129@@ 时 CTMC 的 Markov 投影 @@MI4d5e5c73746172@@。我们定义其生成元 @@MI515e7b4d5e5c737461727d@@ 与和 reciprocal 过程之间 KL 散度的显式形式（定义 7.15）。

（ii）我们推导以终端状态 @@MI785f54@@ 为条件的参考生成元 @@MI515e305f74@@ 的定义，它出现在 Markov 投影生成元的表达式中（引理 7.16）。

（iii）我们证明：把 reciprocal 类中的桥测度 @@MI5c50695c696e5c6d61746863616c2052285129@@ 对初始状态 @@MI585f303d785f30@@ 条件化，得到 Markov 测度，记作 @@MI5c50695e7b5c63646f747c303d785f307d@@（引理 7.17）。

（iv）我们利用条件化 reciprocal 过程的生成元 @@MI515e7b5c50695e7b5c63646f747c303d785f307d7d5f74@@ 与 Markov 过程 @@MI4d@@ 的生成元，推导 KL 散度 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d29@@ 的形式（引理 7.18）。

（v）最后，我们定义反向时间 Markov 投影，它使我们能够同时以初始分布 @@MI5c70695f30@@ 与目标分布 @@MI5c70695f54@@ 为条件，减少 IMF 流程中的误差累积（定义 7.19）。

我们从定义 CTMC 路径测度的 Markov 投影 @@MI4d5e5c73746172@@ 开始：包括它用生成元矩阵表示的显式形式，以及给定 reciprocal 测度 @@MI5c5069@@ 时给出 @@MI4d5e5c73746172@@ 的 KL 最小化目标。

**定义 7.15**（CTMC 路径测度的 Markov 投影）考虑生成元为 @@MI515e305f74@@ 的参考路径测度 @@MI51@@，以及 @@MI51@@ 的 reciprocal 类中保持该桥的测度 @@MI5c50695c696e5c6d61746863616c2052285129@@。Markov 投影 @@MI4d5e5c737461723a3d5c6d617468726d7b70726f6a7d5f4d285c506929@@ 的生成元 @@MI515e7b4d5e5c737461727d5f74@@ 定义为：在参考过程 @@MI51@@ 下对条件生成元 @@MI515e305f74285c63646f742c5c63646f743b7829@@ 取期望，形式为：

<div class="math-block">
$$
Q^{M^\star}_t(x,y)=\mathbb E_{x_T\sim Q_{T|t}(\cdot\mid x)}\big[Q^0_t(x,y;x_T)\ \big|\ X_t=x\big]
\tag{Generator of Markovian Projection}
$$
</div>

其中每个条件生成元定义为：

<div class="math-block">
$$
Q^0_t(x,y;x_T)=Q^0_t(x,y)\frac{Q_{T|t}(x_T\mid y)}{Q_{T|t}(x_T\mid x)}-1_{x=y}\sum_{z\in\mathcal X}Q^0_t(x,z)\frac{Q_{T|t}(x_T\mid z)}{Q_{T|t}(x_T\mid x)}
\tag{Endpoint-Conditioned Generator}
$$
</div>

其中 @@MI515f7b547c747d285c63646f745c6d69645c63646f7429@@ 是参考测度 @@MI51@@ 下的条件转移概率。我们还可以用推论 7.5 定义 @@MI5c5069@@ 与其 Markov 投影 @@MI4d5e5c73746172@@ 之间的 KL 散度：

<div class="math-block">
$$
\mathrm{KL}(\Pi\|M^\star)=\int_0^T\mathbb E_{\Pi_{0,t}}\Big[\sum_{y\neq X_t}\Big(Q^{\Pi^{\cdot|0}}_t\log\frac{Q^{\Pi^{\cdot|0}}_t}{Q^{M^\star}_t}+Q^{M^\star}_t-Q^{\Pi^{\cdot|0}}_t\Big)(X_t,y)\Big]dt
\tag{7.56}
$$
</div>

其中初始分布之间的 KL 散度因假设两者已对齐而消去。具体而言，我们把 @@MI5c50695e7b5c63646f747c303d785f307d@@ 定义为以 @@MI785f30@@ 为条件的桥测度，其生成元 @@MI515e7b5c50695e7b5c63646f747c303d785f307d7d5f74@@ 定义为：

<div class="math-block">
$$
Q^{\Pi^{\cdot|0=x_0}}_t(x,y)=\mathbb E_{x_T\sim\Pi_{T|0,t}}\big[Q^0_t(x,y;x_T)\mid X_0=x_0,\ X_t=x\big]
\tag{7.57}
$$
</div>

其中对任意 @@MI745c696e5b302c545d@@，边缘分布匹配 @@MI4d5f743d5c50695f74@@。

拆解定义 7.15，我们引入了若干不太熟悉的定义，包括参考过程的端点条件化生成元 @@MI515e305f7428782c793b785f5429@@、以 @@MI585f303d785f30@@ 为条件的 reciprocal 桥测度 @@MI5c50695e7b5c63646f747c303d785f307d@@ 及其生成元 @@MI515e7b5c50695e7b5c63646f747c303d785f307d7d5f74@@。在接下来的几个引理中，我们将更具体地拆解这些概念，以更好地理解 Markov 投影的离散类比。
**引理 7.16**（Markov 过程的条件生成元）考虑生成元为 @@MI515e305f74@@ 的参考路径测度 @@MI51@@ 下的 CTMC @@MI585f7b303a547d@@。把 @@MI51@@ 对终端状态 @@MI585f543d785f54@@ 条件化，得到条件路径测度，记作 @@MI515e7b5c63646f747c543d785f547d@@，它仍是 Markov 的，并由如下生成元定义：

<div class="math-block">
$$
Q^0_t(x,y;x_T)=Q^0_t(x,y)\frac{Q_{T|t}(x_T\mid y)}{Q_{T|t}(x_T\mid x)}-1_{x=y}\sum_{z\in\mathcal X}Q^0_t(x,z)\frac{Q_{T|t}(x_T\mid z)}{Q_{T|t}(x_T\mid x)}
\tag{7.58}
$$
</div>

**证明.** 为确认 @@MI515e7b5c63646f747c543d785f547d@@ 的 Markov 性，我们首先应用 Bayes 规则@@MI5e7b33317d@@得：

<div class="math-block">
$$
Q_{t|s,T}(y\mid x,x_T)=\underbrace{Q_{t|s}(y\mid x)\frac{Q_{T|t}(x_T\mid y)}{Q_{T|s}(x_T\mid x)}}_{\text{Bayes 规则}}=:Q^{\cdot|T=x_T}_{t|s}(y\mid x)
\tag{7.59}
$$
</div>

它定义了以 @@MI585f543d785f54@@ 为条件的桥过程的转移核。这表明条件化后的过程仍是 Markov 的：给定当前状态 @@MI585f733d78@@ 与固定端点 @@MI585f543d785f54@@，未来状态 @@MI585f74@@ 的分布只通过当前状态 @@MI585f73@@ 依赖于过去。

现在，应用引理 7.1 的 Kolmogorov 前向方程与引理 7.2 的 Kolmogorov 后向方程，我们得到条件过程的生成元：

<div class="math-block">
$$
\begin{aligned}
Q^0_t(x,y;x_T)&=\partial_s Q^{\cdot|T=x_T}_{t|s}(y\mid x)\Big|_{s=t}=\partial_s\Big(\frac{Q_{t|s}(y\mid x)Q_{T|t}(x_T\mid y)}{Q_{T|s}(x_T\mid x)}\Big)\Big|_{s=t}\\
&=\frac{\partial_s Q_{t|s}(y\mid x)\,Q_{T|t}(x_T\mid y)}{Q_{T|t}(x_T\mid x)}+\underbrace{Q_{t|t}(y\mid x)}_{1_{x=y}}\frac{\partial_t Q_{T|t}(x_T\mid y)}{Q_{T|t}(x_T\mid x)}\\
&=Q^0_t(x,y)\frac{Q_{T|t}(x_T\mid y)}{Q_{T|t}(x_T\mid x)}+1_{x=y}\Big[\frac{-\sum_{z\in\mathcal X}Q^0_t(x,z)Q_{T|t}(x_T\mid z)}{Q_{T|t}(x_T\mid x)}\Big]\\
&=Q^0_t(x,y)\frac{Q_{T|t}(x_T\mid y)}{Q_{T|t}(x_T\mid x)}-1_{x=y}\sum_{z\in\mathcal X}Q^0_t(x,z)\frac{Q_{T|t}(x_T\mid z)}{Q_{T|t}(x_T\mid x)}
\end{aligned}
\tag{7.60}
$$
</div>

这就恢复了参考过程 @@MI51@@ 下给定终端状态 @@MI585f543d785f54@@ 时生成元 @@MI515e305f7428782c793b785f5429@@ 的形式。□

脚注 31：Bayes 规则的标准形式为 @@MI7028795c6d6964207a293d5c667261637b70287a5c6d69642079295c63646f7420702879297d7b70287a297d@@，我们把它推广到再对第三个变量 @@MI78@@ 条件化的情形。

接下来，我们推导 reciprocal 过程 @@MI5c50695c696e5c6d61746863616c2052285129@@ 对初始状态 @@MI585f303d785f30@@ 条件化后的生成元；由命题 4.11 可知条件化后是 Markov 的。这使我们能够定义 @@MI5c5069@@ 与其 Markov 投影 @@MI4d5e5c737461723d5c6d617468726d7b70726f6a7d5f4d285c506929@@ 之间的 KL 散度，而这是优化离散 SB 所必需的。
**引理 7.17**（reciprocal 与 Markov CTMC 之间的 KL 散度）给定 reciprocal 过程 @@MI5c50695c696e5c6d61746863616c2052285129@@，对初始状态 @@MI585f303d785f30@@ 条件化得到一个 Markov 过程 @@MI5c50695e7b5c63646f747c303d785f307d@@，它由如下生成元定义：

<div class="math-block">
$$
Q^{\Pi^{\cdot|0=x_0}}_t(x,y)=\mathbb E_{x_T\sim\Pi_{T|0,t}}\big[Q^0_t(x,y;x_T)\mid X_0=x_0,\ X_t=x\big]
\tag{7.61}
$$
</div>

则对任意满足 @@MI4d5f303d5c50695f30@@ 且 @@MI5c50695c6c6c204d@@ 的 Markov 测度 @@MI4d5c696e5c6d61746863616c204d@@，@@MI5c5069@@ 与 @@MI4d@@ 之间的 KL 散度定义为：

<div class="math-block">
$$
\mathrm{KL}(\Pi\|M)=\mathbb E_{\Pi_0}\big[\mathrm{KL}(\Pi^{\cdot|0=x_0}\|M^{\cdot|0=x_0})\big]
\tag{7.62}
$$
</div>

其中 @@MI5c6d617468726d7b4b4c7d285c50695e7b5c63646f747c303d785f307d5c7c4d5e7b5c63646f747c303d785f307d29@@ 是 Markov 的「条件化 reciprocal 过程」@@MI5c50695e7b5c63646f747c303d785f307d@@ 与「条件化 Markov 测度」@@MI4d5e7b5c63646f747c303d785f307d@@ 之间的 KL 散度，展开为：

<div class="math-block">
$$
\mathrm{KL}(\Pi^{\cdot|0}\|M^{\cdot|0})=\int_0^T\mathbb E_{\Pi_{0,t}}\Big[\sum_{y\neq X_t}Q^{\Pi^{\cdot|0}}_t\log\frac{Q^{\Pi^{\cdot|0}}_t}{Q^{M^{\cdot|0}}_t}(X_t,y)+\big(Q^{\Pi^{\cdot|0}}_t-Q^{M^{\cdot|0}}_t\big)(X_t,X_t)\Big]dt
\tag{7.63}
$$
</div>

**证明.** 我们分步证明引理的各部分。首先，推导条件化 reciprocal 测度的生成元，它取引理 7.16 中导出的条件参考生成元的期望形式。

**第 1 步：推导条件生成元。** 首先，我们确认钉住（pinned-down）的桥测度 @@MI5c50695e7b5c63646f747c303d785f307d@@ 属于 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 且满足 (Reciprocal Property)：

<div class="math-block">
$$
\Pi^{\cdot|0=x_0}=\int Q^{\cdot|0,T}(\cdot\mid x_0,x_T)\,\Pi_{T|0}(dx_T\mid x_0)
\tag{Pinned-Down Bridge}
$$
</div>

我们首先用全概率定律写出条件过程下状态之间的转移概率：

<div class="math-block">
$$
\Pi^{\cdot|0=x_0}_{t|s,0}(y\mid x)=\sum_{x_T\in\mathcal X}\Pi^{\cdot|0=x_0}_{T|s}(x_T\mid x)\,\Pi^{\cdot|0=x_0}_{t|s,T}(y\mid x,x_T)
\tag{Law of Total Probability}
$$
</div>

它表示先采样终端状态 @@MI585f543d785f54@@，再从桥上采样中间时刻 @@MI585f743d79@@。鉴于 @@MI5c50695c696e5c6d61746863616c2052285129@@ 与 @@MI51@@ 共享同一个桥测度，由 (Reciprocal Property)，求和中的第二项等于：

<div class="math-block">
$$
\Pi^{\cdot|0=x_0}_{t|s,T}(y\mid x,x_T)=Q_{t|s,T}(y\mid x,x_T)=\underbrace{Q_{t|s}(y\mid x)\frac{Q_{T|t}(x_T\mid y)}{Q_{T|s}(x_T\mid x)}}_{\text{Bayes 规则}}
\tag{7.64}
$$
</div>

然后把它代回 @@MI5c50695e7b5c63646f747c303d785f307d5f7b747c732c307d28795c6d6964207829@@ 的表达式，并认识到 @@MI5c50695e7b5c63646f747c303d785f307d5f7b547c737d28785f545c6d69642078293d5c50695f7b547c732c307d28785f545c6d696420782c785f3029@@，我们有：

<div class="math-block">
$$
\begin{aligned}
\Pi^{\cdot|0=x_0}_{t|s,0}(y\mid x)&=\sum_{x_T\in\mathcal X}\Pi^{\cdot|0=x_0}_{T|s}(x_T\mid x)\frac{Q_{t|s}(y\mid x)Q_{T|t}(x_T\mid y)}{Q_{T|s}(x_T\mid x)}\\
&=Q_{t|s}(y\mid x)\sum_{x_T\in\mathcal X}\underbrace{\Pi_{T|s,0}(x_T\mid x,x_0)}_{(\star)}\frac{Q_{T|t}(x_T\mid y)}{Q_{T|s}(x_T\mid x)}
\end{aligned}
\tag{7.65}
$$
</div>

我们可以用 Bayes 规则并应用 reciprocal 性质来拆解 (⋆)，得到：

<div class="math-block">
$$
\begin{aligned}
\Pi_{T|s,0}(x_T\mid x,x_0)&=\frac{\Pi_{s|0,T}(x\mid x_0,x_T)\Pi_{T|0}(x_T\mid x_0)}{\Pi_{s|0}(x\mid x_0)}\quad\text{(Bayes 规则)}\\
&=\frac{Q_{s|0,T}(x\mid x_0,x_T)\Pi_{T|0}(x_T\mid x_0)}{\Pi_{s|0}(x\mid x_0)}\quad\text{(Reciprocal Property)}\\
&=\frac{Q_{s|0}(x\mid x_0)Q_{T|s}(x_T\mid x)}{Q_{T|0}(x_T\mid x_0)}\cdot\frac{\Pi_{T|0}(x_T\mid x_0)}{\Pi_{s|0}(x\mid x_0)}\quad\text{(Bayes 规则)}\\
&=\frac{Q_{s|0}(x\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\frac{\Pi_{T|0}(x_T\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q_{T|s}(x_T\mid x)
\end{aligned}
\tag{7.66}
$$
</div>

把 (⋆) 代回 (7.65)，消去公因式并提取与 @@MI785f54@@ 无关的项，得：

<div class="math-block">
$$
\begin{aligned}
\Pi^{\cdot|0=x_0}_{t|s}(y\mid x)&=Q_{t|s}(y\mid x)\sum_{x_T\in\mathcal X}\Big[\frac{Q_{s|0}(x\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\frac{\Pi_{T|0}(x_T\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q_{T|s}(x_T\mid x)\Big]\frac{Q_{T|t}(x_T\mid y)}{Q_{T|s}(x_T\mid x)}\\
&=\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q_{t|s}(y\mid x)\sum_{x_T\in\mathcal X}\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}Q_{T|t}(x_T\mid y)
\end{aligned}
\tag{7.67}
$$
</div>

为利用 (7.67) 推导生成元，我们在 @@MI743d73@@ 处求时间导数：

<div class="math-block">
$$
\begin{aligned}
Q^{\Pi^{\cdot|0=x_0}}_s(x,y)&=\partial_t\Pi^{\cdot|0=x_0}(X_t=y\mid X_s=x)\big|_{t=s}\\
&\overset{\text{(7.67)}}{=}\partial_t\Big(\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q_{t|s}(y\mid x)\sum_{x_T\in\mathcal X}\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}Q_{T|t}(x_T\mid y)\Big)\Big|_{t=s}\\
&=\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}\partial_t Q_{t|s}(y\mid x)\Big|_{t=s}\sum_{x_T\in\mathcal X}\Big[\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}Q_{T|t}(x_T\mid y)\Big]\\
&\quad+\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q_{s|s}(y\mid x)\sum_{x_T\in\mathcal X}\Big[\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\partial_t Q_{T|t}(x_T\mid y)\big|_{t=s}\Big]
\end{aligned}
\tag{7.68}
$$
</div>

对 @@MI5c7061727469616c5f7420515f7b547c747d28785f545c6d6964207929@@ 应用引理 7.2 的 Kolmogorov 后向方程，我们有：

<div class="math-block">
$$
\begin{aligned}
Q^{\Pi^{\cdot|0=x_0}}_s(x,y)&=\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q^0_t(x,y)\sum_{x_T\in\mathcal X}\Big[\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}Q_{T|t}(x_T\mid y)\Big]\\
&\quad+\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}1_{x=y}\sum_{x_T\in\mathcal X}\Big[\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\Big(-\sum_{z\in\mathcal X}Q^0_t(y,z)Q_{T|s}(x_T\mid z)\Big)\Big]\\
&=\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q^0_t(x,y)\sum_{x_T\in\mathcal X}\Big[\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}Q_{T|t}(x_T\mid y)\Big]\\
&\quad-1_{x=y}\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}\sum_{x_T\in\mathcal X}\Big[\sum_{z\in\mathcal X}\big(Q^0_t(y,z)Q_{T|s}(x_T\mid z)\big)\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\Big]
\end{aligned}
\tag{7.69}
$$
</div>

提出 @@MI5c667261637b515f7b737c307d28785c6d696420785f30297d7b5c50695f7b737c307d28785c6d696420785f30297d@@ 与 @@MI5c667261637b5c50695f7b547c307d28785f545c6d696420785f30297d7b515f7b547c307d28785f545c6d696420785f30297d@@，并认出引理 7.16 中定义的 Markov 过程的 (Endpoint-Conditioned Generator)，得：

<div class="math-block">
$$
\begin{aligned}
Q^{\Pi^{\cdot|0=x_0}}_s(x,y)&=\sum_{x_T\in\mathcal X}\frac{Q_{s|0}(x\mid x_0)}{\Pi_{s|0}(x\mid x_0)}\underbrace{\Big[Q^0_t(x,y)Q_{T|t}(x_T\mid y)-1_{x=y}\sum_{z\in\mathcal X}Q^0_t(y,z)Q_{T|s}(x_T\mid z)\Big]}_{=:Q^0_s(x,y;x_T)\,Q_{T|s}(x_T\mid x)}\frac{\Pi_{T|0}(x_T\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\\
&=\sum_{x_T\in\mathcal X}\underbrace{\frac{Q_{s|0}(x\mid x_0)}{Q_{T|0}(x_T\mid x_0)}\frac{\Pi_{T|0}(x_T\mid x_0)}{\Pi_{s|0}(x\mid x_0)}Q_{T|s}(x_T\mid x)}_{=:\Pi^{\cdot|0=x_0}(X_T=x_T\mid X_s=x)}Q^0_s(x,y;x_T)\\
&=\sum_{x_T\in\mathcal X}\Pi^{\cdot|0=x_0}(X_T=x_T\mid X_s=x)Q^0_s(x,y;x_T)=\mathbb E_{x_T\sim\Pi_{T|0,t}}\big[Q^0_t(x,y;x_T)\mid X_0=x_0,\ X_t=x\big]
\end{aligned}
\tag{7.70}
$$
</div>

这就给出了条件生成元的最终形式。□
**第 2 步：推导 KL 散度。** 在推论 7.5 中，我们导出了 CTMC 之间 KL 散度的表达式，它依赖 Markov 结构。为导出非 Markov 的 reciprocal 过程 @@MI5c5069@@ 与 Markov 测度 @@MI4d@@ 之间的 KL 散度，我们应用引理 1.4 的 (KL Divergence Chain Rule)，把 KL 散度分解为初始边缘的 KL 散度与条件测度 KL 散度的期望之和：

<div class="math-block">
$$
\mathrm{KL}(\Pi\|M)=\underbrace{\mathrm{KL}(\Pi_0\|M_0)}_{=0\ (\Pi_0=M_0)}+\mathbb E_{\Pi_0}\big[\mathrm{KL}(\Pi^{\cdot|0=x_0}\|M^{\cdot|0=x_0})\big]=\mathbb E_{\Pi_0}\big[\mathrm{KL}(\Pi^{\cdot|0=x_0}\|M^{\cdot|0=x_0})\big]
\tag{7.71}
$$
</div>

其中初始边缘之间的 KL 因我们定义 @@MI5c50695f303d4d5f30@@ 而为零。我们已在命题 4.11 中证明：把 reciprocal 过程对端点 @@MI585f303d785f30@@ 条件化得到 Markov 过程；而两条 Markov 测度之间的 KL 散度由推论 7.5 定义。因此我们可以进一步把 (7.71) 展开为：

<div class="math-block">
$$
\mathrm{KL}(\Pi\|M)\overset{\text{(7.20)}}{=}\int_0^T\mathbb E_{\Pi_{0,t}}\Big[\sum_{y\neq X_t}Q^{\Pi^{\cdot|0}}_t\log\frac{Q^{\Pi^{\cdot|0}}_t}{Q^{M^{\cdot|0}}_t}(X_t,y)+\big(Q^{\Pi^{\cdot|0}}_t-Q^{M^{\cdot|0}}_t\big)(X_t,X_t)\Big]ds
\tag{7.72}
$$
</div>

这恰好是命题中定义的 reciprocal 与 Markov 测度之间 KL 散度的形式。□

**引理 7.18**（Markov 投影的生成元）reciprocal 测度 @@MI5c50695c696e5c6d61746863616c2052285129@@ 的 Markov 投影 @@MI4d5e5c737461723a3d5c6d617468726d7b70726f6a7d5f4d285c506929@@ 使 KL 散度 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d29@@ 最小，它由如下生成元定义：

<div class="math-block">
$$
Q^{M^\star}_t(x,y)=\mathbb E_{x_T\sim\Pi_{T|t}}\big[Q^0_t(x,y;x_T)\mid X_t=x\big]
\tag{Markovian Projection Generator}
$$
</div>

**直觉.** 目标是在 Markov 类中找出离 reciprocal 测度 @@MI5c50695c696e5c6d61746863616c2052285129@@ 最近的 Markov 过程；@@MI5c5069@@ 不是 Markov 的，且依赖于未来状态 @@MI585f54@@。由于 Markov 测度只能依赖现在，我们可以通过对端点条件分布的期望来消除对 @@MI585f54@@ 的依赖。由此得到如下候选的 Markov 生成元形式：

<div class="math-block">
$$
Q^M_t(x,y)=\mathbb E_{x_T\sim\Pi_{T|t}}\big[Q^0_t(x,y;x_T)\mid X_t=x\big]
\tag{7.73}
$$
</div>

下面我们将证明，这确实是使与 @@MI5c5069@@ 的 KL 散度最小的 Markov 投影 @@MI4d5e5c73746172@@ 的生成元。

**证明.** 首先，我们假设对所有 @@MI785c6e65712079@@、@@MI785f545c696e5c6d61746863616c2058@@ 及 @@MI745c696e5b302c5429@@，有 @@MI515e3028782c793b785f54293d305c69666620515e305f7428782c79293d30@@。为证明 (7.73) 是 @@MI4d5e5c73746172@@ 的生成元，我们先把其分解如下：

<div class="math-block">
$$
Q^M_t(x,y)=\mathbb E_{x_T\sim\Pi_{T|t}}\big[Q^0_t(x,y;x_T)\mid X_t=x\big]=\sum_{x_T\in\mathcal X}\Pi_{T|t}(x_T\mid x)Q^0_t(x,y;x_T)
\tag{7.74}
$$
</div>

由于 reciprocal 过程除了目标状态之外还依赖初始状态，我们应用全期望定律插入对 @@MI585f303d785f30@@ 的条件化，得：

<div class="math-block">
$$
\begin{aligned}
Q^M_t(x,y)&=\sum_{x_T\in\mathcal X}\sum_{x_0\in\mathcal X}\Pi_{0,T|t}(x_0,x_T\mid x)Q^0_t(x,y;x_T)\\
&=\sum_{x_0\in\mathcal X}\Pi_{0|t}(x_0\mid x)\Big[\underbrace{\sum_{x_T\in\mathcal X}\Pi_{T|0,t}(x_T\mid x_0,x)Q^0_t(x,y;x_T)}_{=:\mathbb E_{\Pi_{T|0,t}}[Q^0_t(x,y;x_T)\mid X_0=x_0,\,x]}\Big]\\
&=\sum_{x_0\in\mathcal X}\Pi_{0|t}(x_0\mid x)Q^{\Pi^{\cdot|0=x_0}}_t(x,y)=\mathbb E_{\Pi_{0|t}}\big[Q^{\Pi^{\cdot|0=x_0}}_t(X_t,y)\mid X_t=x\big]
\end{aligned}
\tag{7.75}
$$
</div>

这就证明了生成元 @@MI515e4d5f7428782c7929@@ 是「以初始状态为条件的桥生成元」的期望，即若干桥在 @@MI78@@ 处的混合。

**第 2 步：证明该 Markov 生成元使 KL 散度最小。** 设 @@MI4d5c696e5c6d61746863616c204d@@ 是任意的 Markov 测度，其生成元由 (Markovian Projection Generator) 定义。那么由 @@MI4d5e5c73746172@@ 的最优性，有 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d295c67655c6d617468726d7b4b4c7d285c50695c7c4d5e5c7374617229@@。我们旨在证明该不等式取等号，即 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d293d5c6d617468726d7b4b4c7d285c50695c7c4d5e5c7374617229@@。

利用 (7.63) 中 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d29@@ 的定义并做一些代数整理，我们可以把差 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d5e5c73746172292d5c6d617468726d7b4b4c7d285c50695c7c4d29@@ 写成：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\Pi\|M^\star)-\mathrm{KL}(\Pi\|M)&=\mathbb E_{\Pi_0}\Big[\int_0^T\sum_{y\neq X_t}\Big(Q^{\Pi^{\cdot|0=x_0}}_t\log\frac{Q^M_t}{Q^{M^\star}_t}+Q^{M^\star}_t-Q^M_t\Big)(X_t,y)\,dt\Big]\\
&=\int_0^T\sum_{y\neq X_t}\Big(\underbrace{\mathbb E_{\Pi_{0|t}}\big[Q^{\Pi^{\cdot|0=x_0}}_t\mid X_t\big]}_{(\star)}\log\frac{Q^M_t}{Q^{M^\star}_t}+Q^{M^\star}_t-Q^M_t\Big)(X_t,y)\,dt\\
&=\int_0^T\sum_{y\neq X_t}\Big(Q^M_t\log\frac{Q^M_t}{Q^{M^\star}_t}+Q^{M^\star}_t-Q^M_t\Big)(X_t,y)\,dt=\mathrm{KL}(M\|M^\star)\ge 0
\end{aligned}
\tag{7.76}
$$
</div>

既然 @@MI4d5e5c73746172@@ 是最优的，按定义有 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d5e5c73746172292d5c6d617468726d7b4b4c7d285c50695c7c4d295c6c652030@@。然而我们已经证明 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d5e5c73746172292d5c6d617468726d7b4b4c7d285c50695c7c4d293d5c6d617468726d7b4b4c7d284d5c7c4d5e5c7374617229@@，而由 KL 散度的非负性有 @@MI5c6d617468726d7b4b4c7d284d5c7c4d5e5c73746172295c67652030@@。因此可以断定 @@MI5c6d617468726d7b4b4c7d285c50695c7c4d5e5c73746172293d5c6d617468726d7b4b4c7d285c50695c7c4d29@@，且 @@MI4d3d4d5e5c73746172@@ 几乎必然成立。□
现在我们已经看到，使与 reciprocal 测度 @@MI5c5069@@ 的 KL 散度最小的 Markov 投影 @@MI4d5e5c737461723a3d5c6d617468726d7b70726f6a7d5f52285129285c506929@@，由 (Generator of Markovian Projection) 显式地定义。然而，回忆第 6.3 节关于迭代 Markov 拟合的讨论：在前向时间模拟 Markov SDE 可能在匹配目标分布 @@MI5c70695f54@@ 时累积误差，这促使我们同时模拟一个相应的反向时间 Markov 投影。因此，我们也要把反向时间 Markov 投影的思想推广到 CTMC。

**定义 7.19**（反向时间 Markov 投影）反向时间 Markov 投影 @@MI5c74696c6465204d5e5c73746172@@ 的生成元由下式给出：

<div class="math-block">
$$
\tilde Q^{M^\star}_t(x,y)=\mathbb E_{x_0\sim Q_{0|t}(\cdot\mid x)}\big[\tilde Q^0_t(x,y;x_0)\ \big|\ \tilde X_t=x\big]
\tag{Reverse-Time Markov Generator}
$$
</div>

其中每个条件生成元定义为：

<div class="math-block">
$$
\tilde Q^0_t(x,y;x_0)=\partial_s Q^{\cdot|0=x_0}(X_t=y\mid X_s=x)\Big|_{s=t}=Q^0_{T-t}(x,y)\frac{Q_{T-t|0}(y\mid x_0)}{Q_{T-t|0}(x\mid x_0)}-1_{x=y}\sum_{z\in\mathcal X}Q^0_{T-t}(z,x)\frac{Q_{T-t|0}(z\mid x_0)}{Q_{T-t|0}(y\mid x_0)}
\tag{7.77}
$$
</div>

其中 @@MI515f7b542d747c307d285c63646f745c6d69645c63646f74293d5128585f7b542d747d3d5c63646f745c6d696420585f303d5c63646f7429@@ 是参考测度 @@MI51@@ 下的条件转移概率。于是，在 Markov 投影 @@MI4d5e5c73746172@@ 下被最小化的反向时间 KL 散度由下式给出：

<div class="math-block">
$$
\mathrm{KL}(\Pi\|M^\star)=\int_0^T\mathbb E_{\Pi_{t,T}}\Big[\sum_{y\neq\tilde X_t}\Big(\tilde Q^{\Pi^{\cdot|T}}_t\log\frac{\tilde Q^{\Pi^{\cdot|T}}_t}{\tilde Q^{M^\star}_t}\Big)(\tilde X_t,y)+\big(\tilde Q^{M^\star}_t-\tilde Q^{\Pi^{\cdot|T}}_t\big)(\tilde X_t,\tilde X_t)\Big]dt
\tag{7.78}
$$
</div>

其中时刻 @@MI54@@ 处终端分布之间的 KL 散度因我们初始化 @@MI4d5f543d5c50695f54@@ 而消去。具体而言，我们把 @@MI5c50695e7b5c63646f747c547d@@ 定义为以 @@MI585f543d785f54@@ 为条件的桥测度，其反向时间生成元 @@MI5c74696c646520515e7b5c50695e7b5c63646f747c543d785f547d7d5f74@@ 定义为：

<div class="math-block">
$$
\tilde Q^{\Pi^{\cdot|T=x_T}}_t(x,y)=\mathbb E_{x_T\sim\Pi_{T|0,t}}\big[\tilde Q^0_t(x,y;x_T)\mid\tilde X_t=x,\ \tilde X_0=x_T\big]
\tag{7.79}
$$
</div>

其中对任意 @@MI745c696e5b302c545d@@，边缘分布匹配 @@MI4d5e5c737461725f743d5c50695f74@@。

**证明梗概.** 该结果沿用与正向时间 Markov 投影相同的证明路线：推导反向时间坐标下条件生成元的形式（引理 7.16）、证明对初始状态 @@MI5c74696c646520585f303d785f54@@ 条件化后的 reciprocal 过程是 Markov 的（引理 7.17）、再推导 Markov 投影的最优反向时间生成元的形式（引理 7.18）。

这一类比证明成立，是因为在时间反演下路径的概率不变，唯一的差别是生成元的方向。因此，只需在时间反演的 CTMC 过程 @@MI5c74696c646520585f743a3d585f7b542d747d@@ 上按 (Reverse-Time Markov Generator) 定义反向时间生成元，我们就能沿反转轨迹 @@MI5c74696c646520585f7b303a547d@@ 计算「以时刻 @@MI54@@ 的状态为条件的 reciprocal 过程 @@MI5c50695e7b5c63646f747c547d@@ 的生成元」与「Markov 过程 @@MI4d@@ 的生成元」之间的 KL 散度。对反转路径测度 @@MI5c74696c646520585f7b303a547d5c73696d5c5069@@ 的轨迹取期望，即得反向 KL 散度。□

现在我们已经用 CTMC 生成元显式地写出了 Markov 投影与 reciprocal 投影，于是可以把第 6.3 节所述的迭代 Markov 拟合（IMF）流程推广到离散状态空间：在那里，我们不再参数化前向与反向的 Markov 漂移，而是参数化前向与反向的 Markov 生成元 @@MI515e7b4d5f5c74686574617d@@ 与 @@MI515e7b4d5f5c7068697d@@。

## 7.6 离散扩散 Schrödinger 桥匹配

前置：第 4.5、6.3 节

利用 CTMC 的 Markov 投影与 reciprocal 投影这些理论基础，我们可以定义第 6.3 节迭代 Markov 拟合（IMF）算法的离散状态空间类比，称为**离散扩散 Schrödinger 桥匹配**（DDSBM）（Kim et al., 2024）。与 IMF 算法一样，DDSBM 在执行 Markov 投影以得到 Markov 生成元、与执行 reciprocal 投影以保持边缘约束之间交替进行。具体而言，算法概述如下。

**离散扩散 Schrödinger 桥匹配**

DDSBM 从 @@MI5c50695e303a3d5c70695f7b302c547d515e7b5c63646f747c302c547d@@ 出发，生成 Markov 与 reciprocal 测度序列 @@MI284d5e6e2c5c50695e6e295f7b6e5c696e5c6d6174686262204e7d@@，其方式是在下列步骤之间交替：

（1a）求解前向时间 Markov 投影 @@MI4d5e7b326e2b317d3a3d5c6d617468726d7b70726f6a7d5f4d285c50695e7b326e7d29@@：更新参数化生成元 @@MI515e7b4d5f5c74686574617d@@，使 @@MI4c5f7b5c6d617468726d7b444453424d7d7d285c7468657461293a3d5c6d617468726d7b4b4c7d285c50695e7b326e7d5c7c4d5f5c746865746129@@ 最小化。

（1b）定义 reciprocal 投影 @@MI5c50695e7b326e2b317d3a3d4d5e7b326e2b317d515e7b5c63646f747c302c547d@@。

（2a）求解反向时间 Markov 投影 @@MI4d5e7b326e2b327d3a3d5c6d617468726d7b70726f6a7d5f4d285c50695e7b326e2b317d29@@：更新参数化生成元 @@MI5c74696c646520515e7b4d5f5c7068697d@@，使 @@MI4c5f7b5c6d617468726d7b444453424d7d7d285c706869293a3d5c6d617468726d7b4b4c7d285c50695e7b326e2b317d5c7c4d5f5c70686929@@ 最小化。

（2b）定义 reciprocal 投影 @@MI5c50695e7b326e2b327d3a3d4d5e7b326e2b327d515e7b5c63646f747c302c547d@@。

这一算法的高层形式虽然直接，下面我们通过分析每一步来更深入地理解它在实践中如何实现。

**步骤 1a：前向时间 Markov 投影。** 为得到 Markov 投影 @@MI4d5e7b326e2b317d3d5c6d617468726d7b70726f6a7d5f4d285c50695e7b326e7d29@@，我们最小化引理 7.17 中导出的、上一轮迭代的 reciprocal 测度 @@MI5c50695e7b326e7d3d4d5e5c7068695f7b302c547d515e7b5c63646f747c302c547d@@ 与 @@MI4d5f5c7468657461@@ 之间的 KL 散度 @@MI5c6d617468726d7b4b4c7d285c50695e7b326e7d5c7c4d5f5c746865746129@@。

为此，我们定义损失函数 @@MI4c285c746865746129@@，它在最优时给出 @@MI4d5f5c74686574613d5c6d617468726d7b70726f6a7d5f4d285c50695e7b326e7d29@@：

<div class="math-block">
$$
L_{\mathrm{DDSBM}}(\theta):=\mathrm{KL}(\Pi^{2n}\|M_\theta)=\int_0^T\mathbb E_{\Pi^{2n}_{t,T}}\Big[\sum_{y\neq X_t}Q^{Q^{\cdot|T}}_t\log\frac{Q^{Q^{\cdot|T}}_t}{Q^{M_\theta}_t}(X_t,y)+\big(Q^{Q^{\cdot|T}}_t-Q^{M_\theta}_t\big)(X_t,X_t)\Big]dt
\tag{7.80}
$$
</div>

其中 @@MI5c50695e7b326e7d3d4d5e5c7068695f7b302c547d515e7b5c63646f747c302c547d@@。为从 @@MI5c50695e7b326e7d@@ 采样，我们先通过模拟反向时间 Markov 生成元 @@MI4d5e5c706869@@ 采样端点 @@MI28785f302c785f54295c73696d204d5e5c7068695f7b302c547d@@，再采样参考桥 @@MI585f745c73696d2051285c63646f745c6d696420785f302c785f5429@@。

对每个中间样本 @@MI585f745c73696d2051285c63646f745c6d696420785f302c785f5429@@，我们按引理 7.16 把前向时间参考生成元对 @@MI585f543d785f54@@ 条件化：

<div class="math-block">
$$
Q^{Q^{\cdot|T}}_t(X_t,y)=\mathbb E_{X_T\sim\Pi_{T|0,t}}\big[Q^0_t(X_t,y;X_T)\mid X_t,X_0\big]
\tag{7.81}
$$
</div>

**步骤 1b：前向时间 reciprocal 投影。** 接着，我们定义相应的 reciprocal 投影 @@MI5c50695e7b326e2b317d3d5c6d617468726d7b70726f6a7d5f52285129284d5e7b326e2b317d29@@，它是参考测度下、以 @@MI4d5f5c7468657461@@ 的端点律为条件的桥的混合：

<div class="math-block">
$$
\Pi^{2n+1}=M^\theta_{0,T}Q^{\cdot|0,T}
\tag{7.82}
$$
</div>

尽管我们在理论上证明了 Markov 投影保持桥测度 @@MI4d5f743d5c50695f74@@（命题 4.10），但在实践中，用神经网络 @@MI5c7468657461@@ 参数化前向 CTMC 的生成元，可能在 @@MI743d54@@ 处造成终端边缘约束失配。因此，与第 6.3 节的 DSBM 算法类似，我们还要参数化一个显式约束终端边缘的反向时间 Markov 投影。

**步骤 2a：反向时间 Markov 投影。** 为得到由反向生成元 @@MI5c706869@@ 参数化的反向时间 Markov 投影 @@MI4d5e7b326e2b327d3d5c6d617468726d7b70726f6a7d5f4d285c50695e7b326e2b317d29@@，我们最小化上一轮迭代的 reciprocal 测度 @@MI5c50695e7b326e2b317d3d4d5e5c74686574615f7b302c547d515e7b5c63646f747c302c547d@@ 与 @@MI4d5f5c706869@@ 之间的 KL 散度 @@MI5c6d617468726d7b4b4c7d285c50695e7b326e2b317d5c7c4d5f5c70686929@@，并定义损失函数 @@MI4c285c70686929@@，它在最优时给出 @@MI4d5f5c7068693d5c6d617468726d7b70726f6a7d5f4d285c50695e7b326e2b317d29@@：

<div class="math-block">
$$
L_{\mathrm{DDSBM}}(\phi):=\mathrm{KL}(\Pi^{2n+1}\|M_\phi)=\int_0^T\mathbb E_{\Pi^{2n+1}_{0,t}}\Big[\sum_{y\neq X_t}\tilde Q^{Q^{\cdot|0}}_t\log\frac{\tilde Q^{Q^{\cdot|0}}_t}{\tilde Q^{M_\phi}_t}(X_t,y)+\big(\tilde Q^{Q^{\cdot|0}}_t-\tilde Q^{M_\phi}_t\big)(X_t,X_t)\Big]dt
\tag{7.83}
$$
</div>

其中期望取自 @@MI5c50695e7b326e2b317d3d4d5e5c74686574615f7b302c547d515e7b5c63646f747c302c547d@@ 的样本。@@MI5c50695e7b326e2b317d@@ 的每个样本通过模拟前向时间 Markov 生成元 @@MI4d5e5c7468657461@@ 得到端点 @@MI28785f302c785f54295c73696d204d5e5c74686574615f7b302c547d@@，再采样参考桥 @@MI585f745c73696d2051285c63646f745c6d696420785f302c785f5429@@ 而获得。

对每个中间样本 @@MI585f745c73696d2051285c63646f745c6d696420785f302c785f5429@@，我们按与正向生成元类似的方式，把反向时间参考生成元对 @@MI585f303d785f30@@ 条件化：

<div class="math-block">
$$
\tilde Q^{Q^{\cdot|0}}_t(\tilde X_t,y)=\mathbb E_{X_0\sim\Pi_{0|t,T}}\big[Q^0_t(\tilde X_t,y;X_T)\mid\tilde X_t,X_0\big]
\tag{7.84}
$$
</div>

**步骤 2b：反向时间 reciprocal 投影。** 接着，我们定义相应的 reciprocal 投影 @@MI5c50695e7b326e2b327d3d5c6d617468726d7b70726f6a7d5f52285129284d5e7b326e2b327d29@@，它是参考测度下、以 @@MI4d5f5c706869@@ 的端点律为条件的桥的混合：

<div class="math-block">
$$
\Pi^{2n+2}=M^\phi_{0,T}Q^{\cdot|0,T}
\tag{7.85}
$$
</div>

现在我们已经理解离散扩散 SBM 算法在实践中如何实现，自然要问：它是否具有与 IMF 流程相同的收敛保证？由于我们已在第 4.5 节为 @@MI5c6d617468626220525e64@@ 中的 IMF 流程建立了收敛性的直觉与形式化证明，离散状态空间的类比遵循类似的直觉：IMF 序列与最优桥 @@MI505e5c73746172@@ 之间的 KL 散度单调下降，并在迭代次数趋于无穷时趋于零@@MI5e7b33327d@@。

脚注 32：显式使用 CTMC 生成元的严格证明见 (Kim et al., 2024) 的 Theorem 3.3。

**注记 7.20**（离散 SB-SOC 与 DDSBM 的比较）离散扩散 Schrödinger 桥方法（DDSBM）与离散随机最优控制（SOC）表述的一个关键区别，在于它们对目标样本的依赖。DDSBM 算法把 reciprocal 测度初始化为 @@MI5c50695e303a3d5c70695f7b302c547d515e7b5c63646f747c302c547d@@，这需要能够取到两个边缘分布的配对样本；然后，在优化前向时间 Markov 投影时从 @@MI5c70695f30@@ 采样，在优化反向时间 Markov 投影时从 @@MI5c70695f54@@ 采样。

相比之下，离散 SB-SOC 框架（Box 7.4）只需要计算「最优受控路径测度」与「由当前控制生成的路径测度」之间的 RND，因此能够匹配未知的目标分布，例如温度退火（temperature-annealed）分布或奖励倾斜（reward-tilted）分布。

## 7.7 第 7 章结语

本节引入了连续时间 Markov 链（CTMC）的理论。在离散状态空间 @@MI5c6d61746863616c20583d5c7b312c5c646f74732c645c7d@@ 中为随机过程建模时，它正是随机微分方程的自然类比。在这一设定下，控制漂移的角色由生成元（即转移速率矩阵）@@MI515e755f74@@ 取代，后者支配过程的跳跃动力学。借助这一表示，我们定义了离散 Schrödinger 桥问题：它寻求生成元为 @@MI515e755f74@@ 的受控 CTMC 路径测度 @@MI505e75@@，使其在 KL 散度意义下与生成元为 @@MI515e305f74@@ 的参考路径测度 @@MI51@@ 最接近，同时满足边缘约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@。

在这一表述的基础上，我们引入了求解离散 Schrödinger 桥问题的两个框架：随机最优控制（SOC）与迭代 Markov 拟合（IMF）。这两种方法与它们的连续状态对应物相镜像，把受控 SDE 与路径空间投影的思想翻译到由 CTMC 生成元支配的跳跃过程这一设定中。

综合来看，我们已表明 Schrödinger 桥框架可以从连续空间中的扩散过程自然地推广到离散状态空间中的跳跃过程。有了这一理论基础，我们现在已准备好探索本指南中发展出的这些思想如何在实践中应用于解决真实的数据驱动问题与科学问题。在最后一部分，我们考察 Schrödinger 桥生成式建模的若干应用，说明本指南中发展的理论工具如何被用来在多种领域中构造实用的生成模型。
