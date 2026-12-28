---
title: "薛定谔桥基础 第 2 章：动态 Schrödinger 桥问题"
date: 2026-12-29 10:02:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 2 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch1-static-schrodinger-bridge/)　·　[下一章](/2026/12/29/sb-ch3-optimal-control/)

在建立了最优传输与熵正则化耦合之间的联系之后，我们现在转向 Schrödinger 桥（SB）问题的动态表述。最优传输关注的是分布之间的静态耦合，而动态 SB 把问题提升到随机过程的层面。我们不再直接搬运质量，而是寻找一个随机系统在时间演化中把初始分布变换为目标分布的最可能演化。在本章中，我们形式化这一动态视角，并发展分析与求解动态 SB 问题所需的随机分析工具，包括路径测度、Itô 过程与测度变换技术。

## 2.1 动态最优传输问题

正如静态 Schrödinger 桥问题可以追溯到 Monge–Kantorovich 最优质量传输问题，我们关于动态 Schrödinger 桥问题的讨论从 Benamou–Brenier（动态）最优传输问题（Benamou et al., 2000）开始。动态问题区别于静态问题的关键，在于其背后的直觉：质量是在一个时间区间上以连续流的方式搬运，而不是在边缘分布之间建立静态耦合。具体地，给定 @@MI743d30@@ 时刻的初始分布 @@MI5c70695f305c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 与 @@MI743d54@@ 时刻的目标分布 @@MI5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@，动态表述旨在确定边缘概率密度 @@MI705f745c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 的连续时间演化，使其在 @@MI745c696e5b302c545d@@ 上把质量从 @@MI5c70695f30@@ 搬运到 @@MI5c70695f54@@。

回忆（Kantorovich 的 OMT 问题）旨在最小化把状态 @@MI785f305c73696d5c70695f30@@ 运输到 @@MI785f545c73696d5c70695f54@@ 的代价，该代价定义为 @@MI6328785f302c785f5429@@。一个自然的代价函数是欧氏距离 @@MI6328785f302c785f54293a3d5c7c785f542d785f305c7c5e32@@，即 @@MI785f30@@ 与 @@MI785f54@@ 之间的直线距离。为了把它改写成动态传输问题，我们可以考虑让连续状态 @@MI78@@ 沿直线运输，其走过的总距离为 @@MI5c7c785f542d785f305c7c5e32@@。具体地，从 @@MI785f30@@ 到 @@MI785f54@@ 的二次运输代价，等价于在 @@MI745c696e5b302c545d@@ 上对能量最小化的速度场 @@MI765f742878293a3d5c667261637b647d7b64747d785f74@@ 作积分：

<div class="math-block">
$$
\|x_T-x_0\|^2=\inf_{x_t:\,x_0\to x_T}\int_0^T\|v_t(x)\|^2\,dt\tag{2.1}
$$
</div>

利用这一恒等式，我们可以把静态 OT 问题重新表述为：最小化把粒子从分布 @@MI5c70695f30@@ 搬运出去的总动能，其中位于 @@MI78@@ 的粒子以速度 @@MI765f74287829@@ 运动，并按粒子的概率质量 @@MI705f74287829@@ 加权（图 3）。联合地对速度与边缘概率路径 @@MI28765f742c705f7429@@ 最小化，便得到动态 OT 问题。

**定义 2.1**（动态最优传输（OT）问题）给定两个边缘约束 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@，动态最优传输（OT）问题旨在寻找最优概率流 @@MI705e5c737461725f743a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 与速度场 @@MI765e5c737461725f743a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@，@@MI745c696e5b302c545d@@，使得

<div class="math-block">
$$
\inf_{(p_t,v_t)}\left\{\int_0^T\int_{\mathbb R^d}\|v_t(x)\|^2 p_t(x)\,dx\,dt\right\}\quad\text{s.t.}\quad\begin{cases}\partial_t p_t+\nabla\cdot(p_t v_t)=0\\ p_0=\pi_0,\ p_T=\pi_T\end{cases}\tag{Dynamic OT Problem}
$$
</div>

其中连续性方程 @@MI5c7061727469616c5f7420705f742b5c6e61626c615c63646f7428705f74765f74293d30@@ 保证概率质量在连续流上守恒。

式 (Dynamic OT Problem) 的解是最优传输映射 @@MI4d5e5c73746172@@ 的时间插值，定义为：

<div class="math-block">
$$
M^\star_t(x_0)=(1-t)x_0+tM^\star(x_0),\quad x_0\sim\pi_0,\quad t\in[0,T]\tag{Optimal Transport Map}
$$
</div>

它给出最优边缘密度 @@MI705e5c737461725f74@@，即 @@MI5c70695f30@@ 经时刻 @@MI745c696e5b302c545d@@ 的传输映射推前所得，记为 @@MI705e5c737461725f743d284d5e5c737461725f74295f5c235c70695f30@@。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_3.webp" alt="图 3" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 3</span>静态与动态最优传输的比较。图示两个边缘分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间最优传输的静态表述与动态表述之间的关系。静态表述通过二次代价 @@MI5c7c785f542d785f305c7c5e32@@ 直接最小化端点之间的运输代价，而动态（Benamou–Brenier）表述则寻找一个时间依赖的速度场 @@MI765f74287829@@，在最小化动能 @@MI5c696e745f305e545c7c765f742878295c7c5e326474@@ 的同时把质量从 @@MI5c70695f30@@ 连续地输运到 @@MI5c70695f54@@。白色轨迹表示最优流之下的一个粒子路径，说明动态 OT 如何通过连续的质量演化实现与静态 OT 相同的最优耦合。</figcaption>
</figure>

这一 Benamou–Brenier（动态）表述刻画的最优传输，是在满足连续性方程的直线、确定性流之上对动能的最小化。然而大多数现实系统并不会自然地沿直线演化，而是沿着穿越非线性流形的随机路径演化。这自然引导我们走向动态 Schrödinger 桥问题，它所考虑的最优传输问题中，底层动力学是随机的而非确定的。

## 2.2 动态 Schrödinger 桥问题

动态最优传输（OT）表述刻画的是在两个分布之间搬运概率质量的最有效确定性流，而许多现实系统是在内在随机性下演化的。这促使我们思考动态 OT 的随机推广，从而引出动态 Schrödinger 桥（SB）问题。SB 表述不再在确定性速度场中搜索，而是提出这样的问题：在所有把初始分布变换为目标分布、时间跨度为 @@MI5b302c545d@@ 的随机演化中，相对于给定的参考动力学，哪一个是"最可能"的？

为了回答这个问题，动态 SB 问题引入一个参考路径测度 @@MI51@@，它描述系统基线的随机动力学。随后，动态 Schrödinger 桥问题在所有与指定初始、终端边缘分布相匹配的过程中，选出在相对熵意义下偏离参考过程最小的那一个。

**定义 2.2**（动态 Schrödinger 桥问题）设 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 是状态空间 @@MI5c6d617468626220525e64@@ 上的概率测度，并设 @@MI515c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@ 为参考路径测度，其中 @@MI5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@ 是 @@MI5c6d617468626220525e64@@ 上路径概率的空间。

动态 Schrödinger 桥（SB）问题寻求一个新的路径测度 @@MI505c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@，其初始与终端边缘分布分别满足 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@，并使相对于 @@MI51@@ 的相对熵最小：

<div class="math-block">
$$
P^\star=\operatorname*{arg\,min}_{P\in\mathcal P(C([0,T];\mathbb R^d))}\big\{\mathrm{KL}(P\|Q)\ :\ p_0=\pi_0,\ p_T=\pi_T\big\}\tag{Dynamic SB Problem}
$$
</div>

其中 @@MI5c6d617468726d7b4b4c7d285c63646f745c7c5c63646f7429@@ 表示路径空间上的 KL 散度，其定义为：

<div class="math-block">
$$
\mathrm{KL}(P\|Q)=\mathbb E_P\left[\log\frac{dP}{dQ}\right]\tag{2.2}
$$
</div>

这一视角揭示了 Schrödinger 桥是式 (Dynamic OT Problem) 的熵正则化类比。在噪声趋于零的极限下，该问题退化为经典的最优传输；而在噪声为正时，它又具备丰富的随机结构。特别地，当参考动力学是 Brownian 运动时，最优路径测度继承 Markov 结构，并可以刻画为对参考过程做时间依赖的漂移修正。在本章中，我们将拆解这些想法：先讨论路径测度与 Itô 过程，再推导路径空间上的 KL 散度，最后通过 Hamilton–Jacobi–Bellman 与 Fokker–Planck 方程组以及 Hopf–Cole 变换来探讨动态 SB 问题。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_4.webp" alt="图 4" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 4</span>Brownian 运动与受控 Itô 过程。图示由两个随机微分方程（SDE）从 @@MI585f303d30@@ 出发、在时间区间 @@MI745c696e5b302c315d@@ 上生成的一维随机轨迹。左：形式为 @@MI64585f743d5c7369676d615f742064425f74@@ 的纯 Brownian 运动样本路径，其增量服从 Gaussian 分布，方差与时间步长成正比，即 @@MI425f7b742b5c44656c746120747d3d425f742b5c737172747b5c44656c746120747d5c2c7a@@，@@MI7a5c73696d5c6d61746863616c204e28302c495f6429@@。右：形式为 @@MI64585f743d286628585f742c74292b5c7369676d615f74207528585f742c7429292b5c7369676d615f742064425f74@@ 的受控 Itô 过程样本路径，其中取 @@MI665c657175697630@@，控制 @@MI7528782c74293a3d5c667261637b322d787d7b542d742b5c657073696c6f6e7d@@ 把过程拉向 @@MI585f543d32@@。</figcaption>
</figure>

## 2.3 路径测度与 Itô 过程

在深入 Schrödinger 桥理论之前，我们先建立路径测度与 Itô 过程的基础，它们将帮助我们求解 SB 问题。首先，我们把随机过程定义为一个随时间 @@MI745c696e5b302c545d@@ 演化的随机变量 @@MI585f745c696e5c6d617468626220525e64@@，记作 @@MI585f7b303a547d3a3d28585f74295f7b745c696e5b302c545d7d@@。大量这样的随机变量的分布服从一个时间依赖的边缘概率分布，记为 @@MI705f745c696e5c6d61746863616c2050285c6d617468626220525e6429@@。

具体来说，我们只考虑那些仅依赖系统过去与当前状态的随机过程 @@MI585f7b303a547d@@，形式化地说，它们适应于滤子 @@MI285c6d61746863616c20465f74295f7b745c696e5b302c545d7d@@。滤子 @@MI285c6d61746863616c20465f74295f7b745c696e5b302c545d7d@@ 就是一列事件 @@MI5c6d61746863616c20465f74@@，其排序满足：对任意 @@MI735c6c652074@@，@@MI5c6d61746863616c20465f73@@ 中的一切事件也在 @@MI5c6d61746863616c20465f74@@ 中，即 @@MI5c6d61746863616c20465f735c73756273657465715c6d61746863616c20465f74@@（@@MI735c6c652074@@）。这一概念使我们能够定义 @@MI5c6d61746863616c20465f74@@-适应过程，它只依赖过去与当前的事件。

**定义 2.3**（@@MI5c6d61746863616c20465f74@@-适应过程）若随机变量 @@MI585f74@@ 对一切 @@MI745c696e5b302c545d@@ 都是 @@MI5c6d61746863616c20465f74@@-可测的，则称随机过程 @@MI585f7b303a547d@@ 是 @@MI5c6d61746863616c20465f74@@-适应的，其中

<div class="math-block">
$$
\mathcal F_t:=\sigma(X_\tau:0\le\tau\le t)\tag{2.3}
$$
</div>

它是由该过程截至时刻 @@MI74@@ 的历史所生成的 sigma-代数<sup>a</sup>，也就是截至时刻 @@MI74@@ 从该过程可获得的一切信息。等价地，这意味着对状态空间上的一切可测集 @@MI535c696e5c6d61746863616c2053285c6d617468626220525e6429@@，过程 @@MI585f7b303a547d@@ 满足

<div class="math-block">
$$
\{X_t\in S\}\in\mathcal F_t\tag{2.4}
$$
</div>

这是把"所有取值 @@MI585f745c696e2053@@ 都能仅凭截至时刻 @@MI74@@ 的信息确定"这一说法形式化的表述。

> 原注 a：不要与表示扩散系数的 @@MI5c7369676d61@@ 记号混淆。我们只会在很少的场合用 @@MI5c7369676d61@@ 表示 sigma-代数。

我们将会频繁遇到的一个具体随机过程是 Brownian 运动，或称 @@MI5c6d61746863616c20465f74@@-适应的 Wiener 过程，它从原点出发，以方差与时间增量成正比的独立 Gaussian 步演化。

**定义 2.4**（Brownian 运动）Brownian 运动 @@MI28425f74295f7b745c696e5b302c545d7d@@ 是一类随机过程，它从 @@MI425f303d30@@ 出发，通过独立 Gaussian 增量演化，定义为

<div class="math-block">
$$
B_{t+\Delta t}=B_t+\sqrt{\Delta t}\,z,\qquad z\sim\mathcal N(0,I_d)\tag{2.5}
$$
</div>

其中 @@MI7a@@ 在所有时间步上独立地从零均值、单位各向同性 Gaussian 分布中采样。这意味着每个增量都是 Gaussian 的，@@MI425f7b742b5c44656c746120747d2d425f745c73696d5c6d61746863616c204e28302c5c44656c7461207420495f6429@@，且与 @@MI5c6d61746863616c20465f74@@ 独立。

在定义了随机过程与 Brownian 运动的概念之后，我们可以定义 Itô 过程：这一类随机过程是绝大多数生成建模框架的基础，从 diffusion 到 flow matching 再到 Schrödinger bridge matching。

**定义 2.5**（Itô 过程）Itô 过程是一个随机过程 @@MI28585f74295f7b745c696e5b302c545d7d@@，其状态 @@MI585f74@@ 可以写成

<div class="math-block">
$$
X_t=X_0+\int_0^t f(X_t,t)\,ds+\int_0^t\Sigma_t\,dB_t\tag{2.6}
$$
</div>

它等价地也可以定义为如下形式的随机微分方程（SDE）的解：

<div class="math-block">
$$
dX_t=f(X_t,t)\,dt+\Sigma_t\,dB_t\tag{2.7}
$$
</div>

其中 @@MI6628585f742c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 称为漂移（drift），@@MI5c5369676d615f745c696e5c6d617468626220525e7b645c74696d657320647d@@ 是扩散系数矩阵。在大多数应用中，扩散系数是一个常数或时间依赖的标量 @@MI5c7369676d615f743a5b302c545d5c746f5c6d617468626220525f7b5c6765307d@@<sup>a</sup>，这使 SDE 简化为 @@MI64585f743d6628585f742c742964742b5c7369676d615f742064425f74@@。

> 原注 a：虽然我们在介绍路径测度理论时使用一般的协方差矩阵 @@MI5c5369676d615f74@@，但在本指南的其余部分，我们都会简化为标量、时间依赖的扩散系数 @@MI5c7369676d615f74@@，因为这是文献中最常用的形式。

接下来我们考虑这样的随机动力学：存在某些外部影响，通过控制漂移（control drift）扰动过程的漂移。这类受控 Itô 过程可以用受控随机微分方程（SDE）来建模，其中时间依赖的控制速度 @@MI7528782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 在扩散系数 @@MI5c7369676d615f74@@ 所张成的方向上进入漂移。

**定义 2.6**（受控 Itô 过程）受控 Itô 过程是通过引入控制 @@MI7528782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@<sup>a</sup> 得到的：该控制在扩散系数所张成的方向上修改漂移，从而给出如下形式的受控随机微分方程（SDE）：

<div class="math-block">
$$
dX^u_t=\big(f(X^u_t,t)+\Sigma_t u(X^u_t,t)\big)\,dt+\Sigma_t\,dB_t\tag{Controlled SDE}
$$
</div>

其中 @@MI6628782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 是参考漂移，@@MI5c5369676d615f743a5b302c545d5c746f5c6d617468626220525e7b645c74696d657320647d@@ 是扩散系数。等价地，受控过程可以写成

<div class="math-block">
$$
X^u_t=X_0+\int_0^t\big(f(X^u_\tau,\tau)+\Sigma_\tau u(X^u_\tau,\tau)\big)\,d\tau+\int_0^t\Sigma_\tau\,dB_\tau\tag{2.8}
$$
</div>

> 原注 a：在本指南的其余部分，当定义域与值域（@@MI5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@）在上下文中显而易见时，我们不再显式写出它们。

注意，控制是以扩散系数 @@MI5c5369676d615f742075@@ 缩放的形式出现的，而不是独立相加。受控 SDE 的这种参数化保证了受控过程相对于由扩散项 @@MI5c7369676d615f742064425f74@@ 定义的参考路径测度 @@MI51@@ 绝对连续。这一性质确保动态 SB 目标中使用的相对熵具有可处理的形式，我们将在第 2.5 节显式说明这一点。直观地说，用扩散系数进行缩放保证控制漂移只在随机噪声所支撑的空间内引导过程；而如果把控制漂移独立地、不作缩放地加上去，就可能把过程推向噪声没有支撑的方向。

在理解了无控制与受控 Itô 过程之后，我们现在推导 Itô 过程的一个关键性质：对状态施加某个函数后，在变换后的坐标下会得到另一个 Itô 过程。这一性质由 Itô 公式刻画。

**定理 2.7**（@@MI5c6d617468626220525e64@@ 中的 Itô 公式）考虑 Itô 过程 @@MI28585f745c696e5c6d617468626220525e64295f7b745c696e5b302c545d7d@@ 与一个标量函数 @@MI5c76617270686928782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@，它二次连续可微，@@MI5c7661727068695c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@<sup>a</sup>。则变换后的随机变量 @@MI5c76617270686928585f742c7429@@ 也是一个 Itô 过程，它按如下 SDE 演化：

<div class="math-block">
$$
d\varphi(X_t,t)=\partial_t\varphi(X_t,t)+\nabla\varphi(X_t,t)\,dX_t+\frac12 dX_t^\top\big(\nabla^2\varphi(X_t,t)\big)dX_t\tag{2.9}
$$
</div>

代入 @@MI64585f743d6628585f742c742964742b5c5369676d615f742064425f74@@，可把该公式改写为：

<div class="math-block">
$$
dY_t=\Big[\partial_t\varphi(X_t,t)+f(X_t,t)^\top\nabla\varphi(X_t,t)+\frac12\operatorname{Tr}\big(\Sigma_t\Sigma_t^\top\nabla^2\varphi(X_t,t)\big)\Big]dt+\nabla\varphi(X_t,t)^\top\Sigma\,dB_t\tag{Itô's Formula}
$$
</div>

这意味着 Itô 过程的集合在二次可微函数的复合下是封闭的。

如果 @@MI5c7661727068692878293a5c6d617468626220525e645c746f5c6d617468626220525c696e20435e32285c6d617468626220525e6429@@ 是只依赖 @@MI78@@ 的标量函数，那么偏导数 @@MI5c7061727469616c5f745c766172706869@@ 消失，@@MI5c76617270686928585f7429@@ 服从 SDE：

<div class="math-block">
$$
d\varphi(X_t)=\Big[f(X_t,t)^\top\nabla\varphi(X_t,t)+\frac{\sigma_t^2}{2}\Delta\varphi(X_t)\Big]dt+\nabla\varphi(X_t)^\top\sigma_t dB_t\tag{2.10}
$$
</div>

> 原注 a：Hessian 中的函数连续，并产生一个平方可积的随机变量 @@MI5c76617270686928585f742c74295c696e204c5e32@@（即 @@MI5c6d617468626220455b7c5c76617270686928585f742c74297c5e325d3c5c696e667479@@）。

**证明。** 在这个证明中，我们拆解从式 (2.9) 到式 (Itô's Formula) 的每一步。代入 @@MI64585f743d665f7464742b5c5369676d615f742064425f74@@（为简洁起见记 @@MI665f745c6571756976206628585f742c7429@@）之后，我们得到：

<div class="math-block">
$$
d\varphi(X_t,t)=\partial_t\varphi(X_t,t)+\nabla\varphi(X_t,t)^\top(f_tdt+\Sigma_t dB_t)+\frac12(f_tdt+\Sigma_t dB_t)^\top\big(\nabla^2\varphi(X_t,t)\big)(f_tdt+\Sigma_t dB_t)\tag{2.11}
$$
</div>

Itô 微积分规定 @@MI647464743d425f743d30@@ 以及 @@MI286474295e323d30@@，因此第二项可以化简为：

<div class="math-block">
$$
d\varphi(X_t,t)=\partial_t\varphi(X_t,t)+\nabla\varphi(X_t,t)^\top(f_tdt+\Sigma_t dB_t)+\underbrace{\frac12(\Sigma_t dB_t)^\top\big(\nabla^2\varphi(X_t,t)\big)(\Sigma_t dB_t)}_{(\star)}\tag{2.12}
$$
</div>

现在我们来化简式中的 @@MI285c7374617229@@ 项。回忆 @@MI5c5369676d615f745c696e5c6d617468626220525e7b645c74696d657320647d@@、@@MI64425f745c696e5c6d617468626220525e64@@、@@MI5c6e61626c615e325c76617270686928585f742c74295c696e5c6d617468626220525e7b645c74696d657320647d@@，把它按分量形式展开。将矩阵—向量积的分量形式 @@MI285c5369676d615f742064425f74295f693d5c73756d5f7b6b3d317d5e645c5369676d615e7b696b7d5f742064425e6b5f74@@ 代入 @@MI285c7374617229@@，我们得到：

<div class="math-block">
$$
\begin{aligned}(\Sigma_t dB_t)^\top\big(\nabla^2\varphi(X_t,t)\big)(\Sigma_t dB_t)=&\sum_{i,j=1}^d\left[\left(\sum_{k=1}^d\Sigma^{ik}_t dB^k_t\right)\big(\nabla^2\varphi(X_t,t)\big)_{ij}\left(\sum_{\ell=1}^d\Sigma^{j\ell}_t dB^\ell_t\right)\right]\\=&\sum_{i,j,k,\ell}\Sigma^{ik}_t\Sigma^{j\ell}_t\big(\nabla^2\varphi(X_t,t)\big)_{ij}\underbrace{dB^k_t dB^\ell_t}_{\delta_{k\ell}dt}\\=&\sum_{i,j,k}\underbrace{\Sigma^{ik}_t\Sigma^{jk}_t}_{(\Sigma\Sigma^\top)^{ij}}\big(\nabla^2\varphi(X_t,t)\big)_{ij}dt\\=&\sum_{i,j}\underbrace{\big(\nabla^2\varphi(X_t,t)\big)_{ij}(\Sigma\Sigma^\top)_{ij}}_{\operatorname{Tr}(\Sigma\Sigma^\top\nabla^2\varphi(X_t,t))}dt=\operatorname{Tr}\big(\Sigma\Sigma^\top\nabla^2\varphi(X_t,t)\big)dt\end{aligned}\tag{2.13}
$$
</div>

把化简后的 @@MI285c7374617229@@ 代回式 (2.12)，我们得到变换后 Itô 过程的 SDE 的最终形式：

<div class="math-block">
$$
\begin{aligned}d\varphi(X_t,t)=&\ \partial_t\varphi(X_t,t)+\nabla\varphi(X_t,t)^\top(f_tdt+\Sigma_t dB_t)+\frac12\operatorname{Tr}\big(\Sigma_t\Sigma_t^\top\nabla^2\varphi(X_t,t)\big)dt\\=&\ \Big[\partial_t\varphi(X_t,t)+f(X_t,t)^\top\nabla\varphi(X_t,t)+\frac12\operatorname{Tr}\big(\Sigma_t\Sigma_t^\top\nabla^2\varphi(X_t,t)\big)\Big]dt+\nabla\varphi(X_t,t)^\top\Sigma_t dB_t\end{aligned}\tag{2.14}
$$
</div>

这就是对任意二次连续函数 @@MI5c76617270686928782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@ 与 SDE @@MI64585f743d6628585f742c742964742b5c5369676d615f742064425f74@@ 的 Itô 公式。

当 @@MI5c766172706869@@ 不依赖 @@MI74@@、只是状态的函数 @@MI5c7661727068692878293a5c6d617468626220525e645c746f5c6d61746862622052@@ 时，有 @@MI5c7061727469616c5f745c7661727068692878293d30@@。此外，当扩散是各向同性 Gaussian、即 @@MI5c5369676d615f743d5c7369676d615f7420495f64@@ 时，迹项化简为：

<div class="math-block">
$$
\operatorname{Tr}\big(\Sigma_t\Sigma_t^\top\nabla^2\varphi(X_t,t)\big)=\operatorname{Tr}\big(\sigma_t^2 I_d I_d^\top\nabla^2\varphi(X_t,t)\big)=\sigma_t^2\operatorname{Tr}\big(\nabla^2\varphi(X_t,t)\big)=\sigma_t^2\Delta\varphi(X_t,t)\tag{2.15}
$$
</div>

经过这些化简，Itô 公式变为：

<div class="math-block">
$$
d\varphi(X_t,t)=\Big[f(X_t,t)^\top\nabla\varphi(X_t,t)+\frac{\sigma_t^2}{2}\Delta\varphi(X_t)\Big]dt+\nabla\varphi(X_t,t)^\top\sigma_t dB_t\tag{Simplified Itô Process}
$$
</div>

它是本指南中若干推导与证明的关键要素。□

由于 Schrödinger 桥问题研究的是受控随机过程，我们建立如下推论：它直接来自我们对式 (Itô's Formula) 的证明，只是把无控制 SDE 的漂移 @@MI6628585f742c7429@@ 换成定义 2.6 中受控 SDE 的漂移 @@MI286628585f742c74292b5c7369676d615f74207528585f742c742929@@。

**推论 2.8**（受控 SDE 的 Itô 公式）考虑由如下受控 SDE 生成的受控随机过程 @@MI28585f745c696e5c6d617468626220525e64295f7b745c696e5b302c545d7d@@：

<div class="math-block">
$$
dX_t=(f(X_t,t)+\sigma_t u(X_t,t))dt+\sigma_t dB_t\tag{Controlled SDE}
$$
</div>

其中 @@MI7528782c7429@@ 是控制漂移，@@MI5c7369676d615f74@@ 是标量扩散系数。对任意标量函数 @@MI5c76617270686928782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@<sup>a</sup>，由 @@MI5c76617270686928585e755f742c7429@@ 定义的变换后随机过程服从 SDE：

<div class="math-block">
$$
d\varphi(X^u_t,t)=\Big[\partial_t\varphi(X^u_t,t)+(f+\sigma u)(X^u_t,t)^\top\nabla\varphi(X^u_t,t)+\frac{\sigma_t^2}{2}\Delta\varphi(X^u_t,t)\Big]dt+\nabla\varphi(X^u_t,t)^\top\sigma_t dB_t\tag{Controlled Itô Formula}
$$
</div>

如果 @@MI5c7661727068692878293a5c6d617468626220525e645c746f5c6d617468626220525c696e20435e32285c6d617468626220525e6429@@ 是只依赖 @@MI78@@ 的标量函数，那么偏导数 @@MI5c7061727469616c5f745c766172706869@@ 消失，@@MI5c76617270686928585e755f7429@@ 服从 SDE：

<div class="math-block">
$$
d\varphi(X^u_t)=\Big[(f+\sigma u)(X^u_t)^\top\nabla\varphi(X^u_t,t)+\frac{\sigma_t^2}{2}\Delta\varphi(X^u_t)\Big]dt+\nabla\varphi(X^u_t)^\top\sigma_t dB_t\tag{2.16}
$$
</div>

> 原注 a：@@MI435e7b312c327d@@ 表示该函数对 @@MI74@@ 连续可微、对 @@MI78@@ 二次连续可微。

受控 Itô 公式表明，对任意充分光滑的 test function，变换后过程的漂移项由作用在该函数上的一个线性微分算子决定。这个算子称为 SDE 的无穷小生成元 @@MI5c6d61746863616c20415f74@@，它描述 @@MI5c76617270686928585f742c7429@@ 的期望值在时刻 @@MI74@@ 的瞬时变化率，显式写作：

<div class="math-block">
$$
(\mathcal A_t\varphi)(x,t)=\lim_{\Delta t\to0}\left[\frac{\mathbb E[\varphi(X_{t+\Delta t},t+\Delta t)\mid X_t=x]-\varphi(x,t)}{\Delta t}\right]\tag{Infinitesmal Generator}
$$
</div>

它在描述可观测量的局部演化中起核心作用。

**定义 2.9**（Itô 过程的无穷小生成元）对任意 test function @@MI5c76617270686928782c74295c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@，无控制 SDE 的无穷小生成元是如下定义的算子 @@MI5c6d61746863616c20415f74@@：

<div class="math-block">
$$
(\mathcal A_t\varphi)(x,t):=f(x,t)^\top\nabla\varphi(x,t)+\frac{\sigma_t^2}{2}\Delta\varphi(x,t)\tag{Uncontrolled Generator}
$$
</div>

而受控 SDE 的无穷小生成元是如下定义的算子 @@MI5c6d61746863616c20415e755f74@@：

<div class="math-block">
$$
(\mathcal A^u_t\varphi)(x,t):=(f(x,t)+\sigma_t u(x,t))^\top\nabla\varphi(x,t)+\frac{\sigma_t^2}{2}\Delta\varphi(x,t)\tag{Controlled Generator}
$$
</div>

等价地，展开散度后，受控生成元可以用无控制生成元表示：

<div class="math-block">
$$
\begin{aligned}(\mathcal A^u_t\varphi)(x,t)&=f(x,t)^\top\nabla\varphi(x,t)+\frac{\sigma_t^2}{2}\Delta\varphi(x,t)+\sigma_t u(x,t)^\top\nabla\varphi(x,t)\\&=(\mathcal A_t\varphi)(x,t)+u(x,t)^\top\nabla\varphi(x,t)\end{aligned}\tag{2.17}
$$
</div>

无穷小生成元的这一定义可用于把无控制与受控 SDE 的 Itô 公式改写为：

<div class="math-block">
$$
d\varphi(X_t,t)=(\partial_t+\mathcal A_t)\varphi(X_t,t)dt+\sigma_t\nabla\varphi(X_t,t)^\top dB_t\tag{Uncontrolled Itô Formula with @@MI5c6d61746863616c20415f74@@}
$$
</div>

<div class="math-block">
$$
d\varphi(X^u_t,t)=(\partial_t+\mathcal A^u_t)\varphi(X^u_t,t)dt+\sigma_t\nabla\varphi(X^u_t,t)^\top dB_t\tag{Controlled Itô Formula with @@MI5c6d61746863616c20415e755f74@@}
$$
</div>

利用无穷小生成元，我们可以定义一类特殊的随机过程，称为鞅。

**定义 2.10**（鞅）@@MI5c6d61746863616c20465f74@@-适应随机过程 @@MI595f7b303a547d3a3d28595f74295f7b745c696e5b302c545d7d@@ 称为鞅，如果它对一切 @@MI745c696e5b302c545d@@ 可积（即 @@MI5c6d617468626220455b7c595f747c5d3c5c696e667479@@）且满足鞅性质：

<div class="math-block">
$$
\mathbb E[Y_t\mid\mathcal F_s]=Y_s\ \Longrightarrow\ \mathbb E[Y_t]=\mathbb E[Y_s],\qquad\forall\,0\le s\le t\tag{Martingale Property}
$$
</div>

也就是说，其期望不随时间改变。

此外，若 @@MI595f743a3d5c76617270686928585f742c7429@@ 是由函数 @@MI5c76617270686928782c74295c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@ 生成的鞅过程，则无控制生成元消失，即：

<div class="math-block">
$$
(\mathcal A_t\varphi)(X_t,t)=f(X_t,t)^\top\nabla\varphi(X_t,t)+\frac{\sigma_t^2}{2}\Delta\varphi(X_t,t)=0\tag{2.18}
$$
</div>

给定 Itô 过程作为带漂移项和扩散项的随机微分方程的定义，我们观察到：由于扩散项的非确定性，同一 SDE 之下存在无穷多条可能的路径——扩散项给每条轨迹注入了随机性；不过在给定漂移下，某些路径比其他路径更可能发生。

对某个特定 SDE 采样无穷多条路径，会在路径空间上形成一个概率分布，称为路径测度 @@MI505c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@：给定一个 Itô 过程 @@MI585f7b303a547d5c696e2043285b302c545d3b5c6d617468626220525e6429@@，它返回该过程由该 SDE 生成的概率。具体来说，我们考虑带控制漂移 @@MI7528782c7429@@ 的一般受控路径测度空间，其中 @@MI755c657175697630@@ 给出参考路径测度 @@MI51@@。

**定义 2.11**（受控路径测度）受控路径测度 @@MI505e755c696e2043285b302c545d3b5c6d617468626220525e6429@@ 是路径空间 @@MI43285b302c545d3b5c6d617468626220525e6429@@ 上的一个概率测度，它由带控制 @@MI5c7369676d615f74207528782c7429@@ 的随机微分方程（SDE）（见式 (Controlled SDE)）诱导。对任意可测的轨迹集合 @@MI535c73756273657465712043285b302c545d3b5c6d617468626220525e6429@@，@@MI505e75285329@@ 是该集合中轨迹在受控 SDE 之下被生成的概率：

<div class="math-block">
$$
P^u(S)=\Pr\big(X_{0:T}\in S\ \text{under the controlled SDE of }P^u\big)\tag{2.19}
$$
</div>

在本指南中，我们会稍作记号上的滥用，把一条随机路径在 @@MI505e75@@ 下的概率记为 @@MI505e7528585f7b303a547d29@@。

接下来，我们借助 Fokker–Planck 方程来定义边缘密度在连续时间区间上如何演化：它把路径测度表示为确定性的偏微分方程，而非非确定性的 SDE。

## 2.4 Fokker–Planck 方程与 Feynman–Kac 方程

用 SDE 定义路径测度，只能刻画单个粒子沿路径测度所支撑的轨迹的演化，而对大量粒子在某个路径测度下生成的分布的演化一无所知。Fokker–Planck 方程让我们能够定义粒子在每一时刻 @@MI745c696e5b302c545d@@ 的概率分布 @@MI705f74@@ 的行为，使得由式 (2.7) 中的 SDE 模拟出的单个状态是样本 @@MI585f745c73696d20705f74@@。

**定理 2.12**（Fokker–Planck 方程）设 @@MI585f7b303a547d@@ 是由如下 SDE 支配的随机过程：

<div class="math-block">
$$
dX_t=f(X_t,t)dt+\sigma_t dB_t\tag{2.20}
$$
</div>

其中 @@MI6628782c7429@@ 是漂移，@@MI5c7369676d615f745c696e5c6d61746862622052@@ 是标量扩散系数。则由该 SDE 生成的粒子的边缘密度 @@MI705f745c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 按如下定义的 Fokker–Planck 方程演化：

<div class="math-block">
$$
\partial_t p_t(x)=-\nabla\cdot\big(f(x,t)p_t(x)\big)+\frac{\sigma_t^2}{2}\Delta p_t(x)\tag{Fokker-Planck Equation}
$$
</div>

其中 @@MI585f745c73696d20705f74@@。等价地，@@MI705f74@@ 是 @@MI585f74@@ 的概率律，记为 @@MI5c6d617468726d7b4c61777d28585f74293d705f74@@。

**直觉。** 在显式推导 Fokker–Planck 方程之前，我们先考虑这样一个问题：在无法直接访问密度 @@MI705f74@@ 的情况下，如何刻画由 SDE 生成的粒子分布。由 Itô 公式（定理 2.7），我们可以借助状态空间 @@MI5c6d617468626220525e64@@ 上的二次可微函数来定义 SDE 样本的演化。

有了用任意光滑函数（称为 test function @@MI5c7661727068692878293a5c6d617468626220525e645c746f5c6d61746862622052@@）研究随机变量的能力，我们就可以通过取期望 @@MI5c6d617468626220455f7b705f747d5b5c76617270686928585f74295d@@ 来提取关于分布 @@MI705f74@@ 的不同信息。例如，恒等函数 @@MI5c7661727068692878293d78@@ 的期望度量分布的均值如何随时间演化，平方函数 @@MI5c7661727068692878293d785e32@@ 的期望则度量方差如何随时间演化。与推导 Itô 公式时所用的 test function 不同，我们这里不要求它依赖时间，因为我们只用它来探测每个时刻密度的空间结构。直观地说，通过分析 @@MI585f74@@ 上任意光滑函数的演化，我们就能导出密度 @@MI705f74@@ 的演化。

**推导。** 考虑一个二次可微且具有紧支撑的 test function @@MI5c7661727068692878295c696e20435f635e32285c6d617468626220525e6429@@，使得分部积分中的边界项消失。由式 (Simplified Itô Process) 中的 Itô 公式，随机变量 @@MI5c76617270686928585f7429@@ 是一个 Itô 过程，按如下 SDE 演化：

<div class="math-block">
$$
d\varphi(X_t)=\Big[\underbrace{f(X_t,t)^\top\nabla\varphi(X_t)}_{\text{漂移贡献}}+\underbrace{\frac{\sigma_t^2}{2}\Delta\varphi(X_t)}_{\text{扩散贡献}}\Big]dt+\underbrace{\sigma_t\nabla\varphi(X_t)^\top dB_t}_{\text{随机项}}\tag{2.21}
$$
</div>

由于我们要在分布层面定义演化，我们对两边取期望；由于 Itô 积分的期望为零，随机项被消去：

<div class="math-block">
$$
\begin{aligned}\mathbb E_{p_t}[d\varphi(X_t)]&=\mathbb E_{p_t}\Big[f(X_t,t)^\top\nabla\varphi(X_t)+\frac{\sigma_t^2}{2}\Delta\varphi(X_t)\Big]dt+\underbrace{\mathbb E_{p_t}\big[\sigma_t\nabla\varphi(X_t)^\top dB_t\big]}_{=0}\\&=\mathbb E_{p_t}\Big[f(X_t,t)^\top\nabla\varphi(X_t)+\frac{\sigma_t^2}{2}\Delta\varphi(X_t)\Big]dt\end{aligned}\tag{2.22}
$$
</div>

两边同除以 @@MI6474@@，得到：

<div class="math-block">
$$
\partial_t\mathbb E_{p_t}[\varphi(X_t)]=\mathbb E_{p_t}\Big[f(X_t,t)^\top\nabla\varphi(X_t)+\frac{\sigma_t^2}{2}\Delta\varphi(X_t)\Big]\tag{2.23}
$$
</div>

按定义，期望可以写成积分形式 @@MI5c6d617468626220455f7b705f742878297d5b5c63646f745d3d5c696e745f7b5c6d617468626220525e647d285c63646f7429705f745c2c6478@@，于是：

<div class="math-block">
$$
\partial_t\int_{\mathbb R^d}\varphi(x)p_t(x)dx=\int_{\mathbb R^d}\Big[f(x,t)^\top\nabla\varphi(x)+\frac{\sigma_t^2}{2}\Delta\varphi(x)\Big]p_t(x)dx\tag{2.24}
$$
</div>

<div class="math-block">
$$
\int_{\mathbb R^d}\varphi(x)\partial_t p_t(x)dx=\underbrace{\int_{\mathbb R^d}f(x,t)^\top\nabla\varphi(x)p_t(x)dx}_{\text{漂移项}}+\frac12\underbrace{\int_{\mathbb R^d}\sigma_t^2\Delta\varphi(x)p_t(x)dx}_{\text{扩散项}}\tag{2.25}
$$
</div>

对于漂移项，由于 @@MI6628782c74295c696e5c6d617468626220525e64@@、@@MI5c6e61626c615c7661727068692878295c696e5c6d617468626220525e64@@，我们可以对每个坐标分别做分部积分，得到：

<div class="math-block">
$$
\begin{aligned}\int_{\mathbb R^d}f(x,t)\cdot\nabla\varphi(x)p_t(x)dx&=\int_{\mathbb R^d}\sum_{i=1}^d f_i(x,t)\frac{\partial\varphi(x)}{\partial x_i}p_t(x)dx\\&=\int_{\mathbb R^d}\sum_{i=1}^d\underbrace{\frac{\partial\varphi(x)}{\partial x_i}}_{dv}\underbrace{\big(f_i(x,t)p_t(x)\big)}_{u}dx\quad\text{（第 1 次分部积分）}\\&=-\int_{\mathbb R^d}\sum_{i=1}^d\underbrace{\varphi(x)}_{v}\underbrace{\frac{\partial}{\partial x_i}\big(f_i(x,t)p_t(x)\big)}_{du}dx\quad\text{（第 2 次分部积分）}\\&=-\int_{\mathbb R^d}\varphi(x)\underbrace{\sum_{i=1}^d\frac{\partial}{\partial x_i}\big(f_i(x,t)p_t(x)\big)}_{=\nabla\cdot(f(x,t)p_t(x))}dx\\&=-\int_{\mathbb R^d}\varphi(x)\nabla\cdot\big(f(x,t)p_t(x)\big)dx\quad\text{（漂移项）}\end{aligned}
$$
</div>

其中所有边界项都因 @@MI5c766172706869@@ 具有紧支撑而消失。

对于扩散项，我们做两次分部积分如下：

<div class="math-block">
$$
\begin{aligned}\frac12\int_{\mathbb R^d}\sigma_t^2\Delta\varphi(x)p_t(x)dx&=\frac{\sigma_t^2}{2}\int_{\mathbb R^d}p_t(x)\sum_{i=1}^d\frac{\partial^2}{\partial x_i\partial x_i}\varphi(x)dx\\&=\frac{\sigma_t^2}{2}\sum_{i=1}^d\int_{\mathbb R^d}\underbrace{p_t(x)}_{u}\underbrace{\frac{\partial}{\partial x_i}\Big(\frac{\partial}{\partial x_i}\varphi(x)\Big)}_{dv}dx\quad\text{（第 1 次分部积分）}\\&=-\frac{\sigma_t^2}{2}\sum_{i=1}^d\int_{\mathbb R^d}\underbrace{\frac{\partial}{\partial x_i}p_t(x)}_{u}\underbrace{\frac{\partial}{\partial x_i}\varphi(x)}_{dv}dx\quad\text{（第 2 次分部积分）}\\&=\frac{\sigma_t^2}{2}\sum_{i=1}^d\int_{\mathbb R^d}\varphi(x)\frac{\partial^2}{\partial x_i\partial x_i}p_t(x)dx\\&=\frac{\sigma_t^2}{2}\int_{\mathbb R^d}\varphi(x)\underbrace{\sum_{i=1}^d\frac{\partial^2}{\partial x_i\partial x_i}p_t(x)}_{\Delta p_t(x)}dx\\&=\frac{\sigma_t^2}{2}\int_{\mathbb R^d}\varphi(x)\Delta p_t\,dx\quad\text{（扩散项）}\end{aligned}
$$
</div>

把化简后的漂移项与扩散项代回式 (2.25)，我们得到：

<div class="math-block">
$$
\begin{aligned}\partial_t\int_{\mathbb R^d}\varphi(x)p_t(x)dx&=-\underbrace{\int_{\mathbb R^d}\varphi(x)\nabla\cdot\big(f(x,t)p_t(x)\big)dx}_{\text{漂移项}}+\frac12\underbrace{\int_{\mathbb R^d}\varphi(x)\sigma_t^2\Delta p_t(x)dx}_{\text{扩散项}}\\&=\int_{\mathbb R^d}\varphi(x)\Big(-\nabla\cdot\big(f(x,t)p_t(x)\big)+\frac{\sigma_t^2}{2}\Delta p_t(x)\Big)dx\end{aligned}\tag{2.26}
$$
</div>

由于我们对 @@MI5c766172706869287829@@ 的定义使这一等式对任意 test function 都成立，所以被积函数必须相等，这就重新得到 Fokker–Planck（FP）方程：

<div class="math-block">
$$
\partial_t p_t(x)=-\nabla\cdot\big(f(x,t)p_t(x)\big)+\frac{\sigma_t^2}{2}\Delta p_t(x)\tag{Fokker-Planck Equation}
$$
</div>

此外，给定固定的初始条件，解 FP 方程的密度 @@MI705f74@@ 是唯一的<sup>9</sup>。□

> 原注 9：关于唯一性的严格证明，见 Bogachev et al. (2021)。

通过用任意光滑的 test function 作检验并令被积函数相等，我们得到了支配密度 @@MI705f74287829@@ 时间演化的 Fokker–Planck 方程。我们看到，漂移项 @@MI6628782c7429@@ 通过散度诱导质量的输运，而扩散系数 @@MI5c7369676d615f74@@ 通过 Laplacian 算子带来平滑。因此 Fokker–Planck 方程给出了随机动力学的前向时间描述，与底层的随机微分方程互为补充。

**注记 2.13**（Fokker–Planck 方程推广了连续性方程）Fokker–Planck 方程可以解释为式 (Dynamic OT Problem) 中经典连续性方程的随机推广——连续性方程保证概率质量守恒，定义为：

<div class="math-block">
$$
\partial_t p_t(x)+\nabla\cdot\big(p_t(x)v(x,t)\big)=0\tag{Continuity Equation}
$$
</div>

它表达的是概率质量沿着速度 @@MI7628782c7429@@ 诱导的流被输运。Fokker–Planck 方程等于连续性方程再加上一个 Laplacian 项 @@MI5c667261637b5c7369676d615f745e327d7b327d5c44656c746120705f74@@，该项刻画由 Brownian 运动导致的质量扩散。直观地说，Laplacian 是梯度的散度 @@MI5c44656c746120705f743d5c6e61626c615c63646f745c6e61626c6120705f74@@，它度量概率密度最速上升的方向 @@MI5c6e61626c6120705f74@@ 是在发散（正散度）还是在汇聚（负散度），因此正的扩散系数会增大概率密度的展宽。

借助这一直觉，我们可以很容易地把 Fokker–Planck 方程推广到受控过程：把缩放后的控制 @@MI5c7369676d615f74207528782c7429@@ 引入漂移贡献，就得到支配受控边缘密度演化的受控 Fokker–Planck 方程。

**推论 2.14**（受控 Fokker–Planck 方程）设 @@MI28585e755f74295f7b745c696e5b302c545d7d@@ 是由如下 SDE 支配的随机过程：

<div class="math-block">
$$
dX^u_t=\big(f(X^u_t,t)+\sigma_t u(X^u_t,t)\big)\,dt+\sigma_t dB_t\tag{2.27}
$$
</div>

其中 @@MI7528782c7429@@ 是控制漂移，@@MI6628782c7429@@ 是参考漂移，@@MI5c7369676d615f745c696e5c6d61746862622052@@ 是标量扩散系数。令 @@MI705f745c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 表示 @@MI585e755f74@@ 的边缘密度或概率律，即 @@MI585e755f745c73696d20705f74@@ 且 @@MI5c6d617468726d7b4c61777d28585e755f74293d705f74@@。则 @@MI705f74@@ 按如下受控 Fokker–Planck 方程演化：

<div class="math-block">
$$
\partial_t p_t(x)=-\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x)\big)+\frac{\sigma_t^2}{2}\Delta p_t(x)\tag{Controlled Fokker-Planck Equation}
$$
</div>

等价地，展开散度项得到：

<div class="math-block">
$$
\partial_t p_t(x)=-\nabla\cdot\big(f(x,t)p_t(x)\big)-\nabla\cdot\big(\sigma_t u(x,t)p_t(x)\big)+\frac{\sigma_t^2}{2}\Delta p_t(x)\tag{2.28}
$$
</div>

我们已经说明，无控制与受控 Itô 过程不仅可以写成支配单条轨迹 @@MI585f74@@ 前向时间演化的随机微分方程（SDE），还可以通过 Fokker–Planck 方程得到等价的确定性表示——Fokker–Planck 方程是一个确定性偏微分方程（PDE），支配边缘密度 @@MI705f74@@ 的前向时间演化，而 @@MI705f74@@ 刻画 SDE 轨迹的概率律。

然而，Schrödinger 桥问题本质上是一个双边问题：它同时受到初始边缘分布与终端边缘分布的约束。因此，我们需要考虑定义在终端分布 @@MI705f54@@ 上的约束或函数，如何沿着随机过程反向演化，以确定终端约束下中间状态的概率。这一演化由 Feynman–Kac 方程刻画，我们下面就来分析它。

**定理 2.15**（Feynman–Kac 方程）考虑标量函数 @@MI7228782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@，它求解带有终端约束 @@MI7228782c54293d5c506869287829@@ 与运行代价（running cost）@@MI6328782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@<sup>a</sup> 的线性 PDE：

<div class="math-block">
$$
\partial_t r(x,t)+\langle f(x,t),\nabla r(x,t)\rangle+\frac{\sigma_t^2}{2}\Delta r(x,t)-c(x,t)r(x,t)=0,\qquad r(x,T)=\Phi(x)\tag{Feynman-Kac PDE}
$$
</div>

其中 @@MI6628782c7429@@ 是参考漂移，@@MI5c7369676d615f74@@ 是某个 SDE 的扩散系数，该 SDE 生成由下式定义的随机过程 @@MI28585f5c746175295f7b5c7461755c696e5b742c545d7d@@：

<div class="math-block">
$$
dX_\tau=f(X_\tau,\tau)d\tau+\sigma_\tau dB_\tau,\qquad X_t=x\tag{2.29}
$$
</div>

则求解式 (Feynman-Kac PDE) 的解 @@MI72@@ 可以写成如下随机路径上的期望：

<div class="math-block">
$$
r(x,t)=\mathbb E\left[\exp\left(-\int_t^T c(X_s,s)ds\right)\Phi(X_T)\ \Big|\ X_t=x\right]\tag{Feynman-Kac Formula}
$$
</div>

该式称为 Feynman–Kac 公式。

> 原注 a：注意，从今以后 @@MI6328782c7429@@ 用来表示运行代价，它不同于第 1 节中表示从 @@MI78@@ 到 @@MI79@@ 的运输代价的 @@MI6328782c7929@@。

**推导。** 直观地说，@@MI7228782c7429@@ 是在时刻 @@MI74@@ 给定当前状态 @@MI585f743d78@@ 时，对运行代价 @@MI6328585f732c7329@@ 打折扣之后的终端约束 @@MI5c50686928585f5429@@ 的期望未来值。带着这一直觉，我们分步推导 Feynman–Kac 公式。

**第 1 步：定义随机过程。** 我们可以考虑如下随机过程，它描述累积的运行代价在 @@MI5b5c7461752c745d@@ 上的演化：

<div class="math-block">
$$
M_\tau:=\underbrace{\exp\left(-\int_t^\tau c(X_s,s)ds\right)}_{=:Z_\tau}r(X_\tau,\tau),\qquad \tau\in[t,T]\tag{2.30}
$$
</div>

由于指数项本身也是随 @@MI5c746175@@ 变化的随机过程，我们可以定义 @@MI5a5f5c7461753a3d5c6578705c626967282d5c696e745f745e5c746175206328585f732c732964735c62696729@@ 与 @@MI4d5f5c7461753a3d5a5f5c746175207228585f5c7461752c5c74617529@@。现在，我们的目标是证明 @@MI4d5f5c746175@@ 是一个期望不随时间变化的鞅（定义 2.10）。换句话说，我们要证明期望的未来回报 @@MI5c6d617468626220455b4d5f545d@@ 等于当前值 @@MI4d5f74@@，即 @@MI5c6d617468626220455b4d5f545d3d4d5f74@@。

**第 2 步：应用 Itô 公式。** 对 @@MI4d5f73@@ 与 @@MI7228585f732c7329@@ 应用 Itô 乘积法则，我们得到 @@MI644d5f73@@ 的如下表达式：

<div class="math-block">
$$
dM_\tau=Z_\tau dr(X_\tau,\tau)+r(X_\tau,\tau)dZ_s+\underbrace{dZ_s dr(X_\tau,\tau)}_{=\mathcal O(d\tau^2)=0}=Z_\tau\underbrace{dr(X_\tau,\tau)}_{(\star)}+r(X_\tau,\tau)\underbrace{dZ_\tau}_{(\diamond)}\tag{2.31}
$$
</div>

为展开 @@MI285c7374617229@@，我们可以应用式 (Itô's Formula) 得到：

<div class="math-block">
$$
dr(X_\tau,\tau)=\Big[\partial_\tau r(X_\tau,\tau)+\underbrace{\langle f(X_\tau,\tau),\nabla r(X_\tau,\tau)\rangle+\frac{\sigma_t^2}{2}\Delta r(X_\tau,\tau)}_{\text{作用于 }r\text{ 的无控制生成元}}\Big]d\tau+\nabla r(X_\tau,\tau)^\top\sigma_t dB_\tau
$$
</div>

<div class="math-block">
$$
=(\partial_\tau r(X_\tau,\tau)+\mathcal A_t r(X_\tau,\tau))d\tau+\nabla r(X_\tau,\tau)^\top\sigma_t dB_\tau\tag{@@MI5c73746172@@}
$$
</div>

其中我们认出了式 (Uncontrolled Generator) 中的无控制生成元 @@MI5c6d61746863616c20415f74@@。为展开 @@MI285c6469616d6f6e6429@@，我们记 @@MI415f5c7461753a3d2d5c696e745f745e5c746175206328585f732c73296473@@ 并应用链式法则：

<div class="math-block">
$$
dZ_\tau=d(e^{A_\tau})=\underbrace{e^{A_\tau}}_{=Z_\tau}dA_\tau=Z_\tau\frac{dA_\tau}{d\tau}d\tau=Z_\tau(-c(X_\tau,\tau)d\tau)=-c(X_\tau,\tau)Z_\tau d\tau\tag{@@MI5c6469616d6f6e64@@}
$$
</div>

其中 @@MI5c667261637b64415f5c7461757d7b645c7461757d3d2d6328585f5c7461752c5c74617529@@ 来自变上限积分的基本定理。把 @@MI285c7374617229@@ 与 @@MI285c6469616d6f6e6429@@ 代回式 (2.31)，我们得到：

<div class="math-block">
$$
dM_\tau=Z_\tau\underbrace{\big[(\partial_\tau r+\mathcal A r)d\tau+\nabla r^\top\sigma_t dB_\tau\big]}_{(\star)}+\underbrace{r(-cZ_\tau d\tau)}_{(\diamond)}=\underbrace{Z_\tau(\partial_\tau r+\mathcal A r-cr)}_{=0}d\tau+Z_\tau\nabla r^\top\sigma_t dB_\tau\tag{2.32}
$$
</div>

其中我们观察到，漂移项恰好等于式 (Feynman-Kac PDE)，而在解 @@MI7228782c7429@@ 之下它等于零。因此漂移项消失，@@MI644d5f5c7461753d5a5f5c7461755c6e61626c6120725e5c746f705c7369676d615f742064425f5c746175@@ 只含扩散项，@@MI4d@@ 是以零期望为常数的鞅。于是我们有：

<div class="math-block">
$$
\begin{aligned}M_T&=M_t+\int_t^T dM_\tau=M_t+\int_t^T Z_\tau\nabla r^\top\sigma_t dB_\tau\\\Longrightarrow\ \mathbb E[M_T]&=\mathbb E[M_t]+\underbrace{\mathbb E\left[\int_t^T Z_\tau\nabla r^\top\sigma_t dB_\tau\right]}_{\text{Itô 积分}=0}\\\Longrightarrow\ \mathbb E[M_T]&=\mathbb E[M_t]=M_t\end{aligned}\tag{2.33}
$$
</div>

其中最后一个等式来自这样的事实：@@MI4d5f74@@ 是起始时刻，且在 @@MI5b742c745d@@ 上的累积代价为 @@MI30@@。

**第 3 步：代入终端约束。** 按我们在式 (2.30) 中的定义，有：

<div class="math-block">
$$
M_T=\exp\left(-\int_t^T c(X_s,s)ds\right)\underbrace{r(X_T,T)}_{=\Phi(X_T)}=\exp\left(-\int_t^T c(X_s,s)ds\right)\Phi(X_T)\tag{2.34}
$$
</div>

鉴于 @@MI4d5f743d7228782c7429@@ 且 @@MI4d5f743d5c6d617468626220455b4d5f545d@@，我们已经证明解 @@MI7228782c7429@@ 具有如下形式：

<div class="math-block">
$$
r(x,t)=\mathbb E\left[\exp\left(-\int_t^T c(X_s,s)ds\right)\Phi(X_T)\ \Big|\ X_t=x\right]\tag{Feynman-Kac Formula}
$$
</div>

这正是式 (Feynman-Kac Formula)。□

当没有运行代价（@@MI635c657175697630@@）时，Feynman–Kac 公式的一个特例是 Kolmogorov 后向方程：它把期望未来回报描述为只依赖于终端状态上的期望值。

**推论 2.16**（Kolmogorov 后向方程）设 @@MI5c5068693a5c6d617468626220525e645c746f5c6d61746862622052@@ 是一个终端约束函数，并定义 @@MI7228782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 为从中间状态 @@MI585f743d78@@ 出发的期望未来回报：

<div class="math-block">
$$
r(x,t):=\mathbb E_{X_{t:T}\sim Q}\big[\Phi(X_T)\mid X_t=x\big]\tag{Feynman-Kac Representation}
$$
</div>

其中 @@MI51@@ 是由 SDE @@MI64585f743d6628585f742c742964732b5c7369676d615f742064425f74@@ 定义的参考路径测度。则 @@MI7228782c7429@@ 满足如下定义的 Kolmogorov 后向方程：

<div class="math-block">
$$
\partial_t r(x,t)+\langle f(x,t),\nabla r(x,t)\rangle+\frac{\sigma_t^2}{2}\Delta r(x,t)=0,\qquad r(x,T)=\Phi(x)\tag{Kolmogorov Backward Equation}
$$
</div>

式 (Fokker-Planck Equation) 与式 (Feynman-Kac Formula) 一起，描述了随机微分方程随时间演化的两种互补方式。Fokker–Planck 方程刻画概率密度 @@MI705f74@@ 的前向演化，描述由 SDE 输运的粒子分布在状态空间中如何扩散与流动。

与之相反，Feynman–Kac 公式给出了函数沿随机轨迹的反向演化，把某些偏微分方程的解表示为对随机过程未来路径的期望。在这个意义上，Fokker–Planck 方程把概率质量向前传播，而 Feynman–Kac 方程则把值函数或势函数沿随机动力学向后传播。这种前向–反向结构将在 Schrödinger 桥理论中起核心作用：在那里，最优动力学由前向演化的密度与反向演化的势函数之间的相互作用所刻画，二者共同确定了连接指定端点分布的受控随机过程。

## 2.5 Girsanov 定理

在建立了路径测度，并说明它们如何在单个轨迹层面通过随机微分方程演化、在密度层面通过 Fokker–Planck 偏微分方程演化之后，我们把注意力转向描述路径测度之间的关系。这正是 Schrödinger 桥问题的核心目标：在边缘约束下定义一个与参考路径测度偏离最小的新路径测度。

我们从 Girsanov 定理开始讨论：它刻画单个随机过程在不同路径测度下的概率密度比。在本节中，我们推导 Girsanov 定理的一个特例——参考路径测度是扩散矩阵为单位阵的标准 Brownian 运动。关键点是理解漂移的改变如何改变底层的路径测度。为了理解其直觉，我们借助 Brownian 运动的离散时间结构从头建立这一结果<sup>10</sup>。为记号简洁起见，我们考虑时间上常数的扩散系数 @@MI5c7369676d61@@，并省略时间下标。

回忆定义 2.4：Brownian 运动可以写成一列独立的 Gaussian 增量，在步长为 @@MI5c44656c746120743a3d745f7b6b2b317d2d745f6b@@ 的离散时间下可写为：

<div class="math-block">
$$
\sigma B:\quad B_{t_{k+1}}=B_{t_k}+\sigma\sqrt{\Delta t}\,z=:B_{t_k}+\sigma\Delta B_{t_k},\qquad z\sim\mathcal N(0,I_d)\tag{2.35}
$$
</div>

其中 @@MI5c7369676d61@@ 是扩散系数，@@MI5c7369676d612042@@ 表示扩散系数为 @@MI5c7369676d61@@ 的纯 Brownian 运动过程。于是，Brownian 增量 @@MI5c44656c746120425f7b745f6b7d@@ 可看作从协方差为 @@MI5c44656c7461207420495f64@@ 的 @@MI64@@ 维 Gaussian 中采样，记为 @@MI5c44656c746120425f7b745f6b7d5c73696d5c6d61746863616c204e28302c5c44656c7461207420495f6429@@。@@MI5c7369676d612042@@ 下的转移概率是 Markov 转移密度 @@MI7028425f7b742b5c44656c746120747d5c6d696420425f7b303a747d293d7028425f7b742b5c44656c746120747d5c6d696420425f7429@@，它是一个以 @@MI425f7b745f6b7d@@ 为中心、协方差为 @@MI5c7369676d615e325c44656c7461207420495f64@@ 的 @@MI64@@ 维 Gaussian，由下式给出：

<div class="math-block">
$$
\sigma B(B_{t_{k+1}}\mid B_{t_k})=\mathcal N(B_{t_{k+1}}\mid B_{t_k})=\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|B_{t_{k+1}}-B_{t_k}\|^2}{2\sigma^2\Delta t}\right)\tag{2.36}
$$
</div>

于是，对满足 @@MI745f7b6b2b317d3d745f6b2b5c44656c74612074@@ 的离散时间 Brownian 过程 @@MI28425f7b745f6b7d295f7b6b5c696e5c7b312c5c646f74732c4b5c7d7d3d425f7b745f317d2c5c646f74732c425f7b745f6e7d@@，我们可以把其联合概率写成：

<div class="math-block">
$$
\begin{aligned}\sigma B(B_{t_1},\dots,B_{t_K})&=\prod_{k=1}^K\sigma B(B_{t_{k+1}}\mid B_{t_k})=\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|B_{t_{k+1}}-B_{t_k}\|^2}{2\sigma^2\Delta t}\right)\right]\\&=\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\sigma^2\|\Delta B_{t_k}\|^2}{2\sigma^2\Delta t}\right)\right]\\&=\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|\Delta B_{t_k}\|^2}{2\Delta t}\right)\right]\end{aligned}\tag{2.37}
$$
</div>

现在，我们考虑带控制漂移 @@MI7528585f742c7429@@ 的 Itô 过程，它按式 (2.7) 给出的 SDE 演化，其离散增量定义为：

<div class="math-block">
$$
P:\quad X_{t_{k+1}}=X_{t_k}+\sigma u(X_{t_k},t_k)\Delta t+\sigma\Delta B_{t_k}\tag{2.38}
$$
</div>

它就是在式 (2.35) 的离散 Brownian 过程上额外加了一个漂移项，从而生成路径测度 @@MI50@@。由于漂移只依赖当前状态 @@MI585f74@@，转移概率仍是 Markov 转移密度 @@MI5028585f7b745f7b6b2b317d7d5c6d696428585f7b745f5c656c6c7d295f7b5c656c6c5c696e5c7b312c5c646f74732c6b5c7d7d293d5028585f7b745f7b6b2b317d7d5c6d696420585f7b745f6b7d29@@，可以写成以 @@MI585f7b745f6b7d2b5c7369676d61207528585f7b745f6b7d2c745f6b295c44656c74612074@@ 为中心、协方差为 @@MI5c7369676d615e325c44656c7461207420495f64@@ 的 Gaussian：

<div class="math-block">
$$
\begin{aligned}P(X_{t_{k+1}}\mid X_{t_k})&=\mathcal N\big(X_{t_{k+1}}\mid X_{t_k}+\sigma u(X_{t_k},t_k)\Delta t\big)\\&=\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|X_{t_{k+1}}-(X_{t_k}+\sigma u(X_{t_k},t_k)\Delta t)\|^2}{2\sigma^2\Delta t}\right)\end{aligned}\tag{2.39}
$$
</div>

而整个离散过程 @@MI28585f7b745f6b7d295f7b6b5c696e5c7b312c5c646f74732c4b5c7d7d3d585f7b745f317d2c5c646f74732c585f7b745f4b7d@@ 的联合概率密度由下式给出：

<div class="math-block">
$$
\begin{aligned}P(X_{t_1},\dots,X_{t_K})&=\prod_{k=1}^KP(X_{t_{k+1}}\mid X_{t_k})\\&=\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|X_{t_{k+1}}-(X_{t_k}+\sigma u(X_{t_k},t_k)\Delta t)\|^2}{2\sigma^2\Delta t}\right)\right]\\&=\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|X_{t_{k+1}}-X_{t_k}-\sigma u(X_{t_k},t_k)\Delta t\|^2}{2\sigma^2\Delta t}\right)\right]\end{aligned}\tag{2.40}
$$
</div>

现在，假设我们有一条在 Brownian 过程 @@MI5c7369676d612042@@ 下生成的路径 @@MI28585f7b745f6b7d295f7b6b5c696e5c7b312c5c646f74732c4b5c7d7d@@，满足 @@MI585f7b745f7b6b2b317d7d3d585f7b745f6b7d2b5c7369676d615c44656c746120425f7b745f6b7d@@。那么，我们可以定义该路径在 @@MI50@@ 下的概率与在 @@MI5c7369676d612042@@ 下的概率之比：

<div class="math-block">
$$
\begin{aligned}\frac{dP}{d\sigma B}\big((X_{t_k})_{k\in\{1,\dots,K\}}\big)&=\frac{P(X_{t_1},\dots,X_{t_K})}{\sigma B(X_{t_1},\dots,X_{t_K})}\\&=\frac{\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|X_{t_{k+1}}-X_{t_k}-\sigma u(X_{t_k},t_k)\Delta t\|^2}{2\sigma^2\Delta t}\right)\right]}{\prod_{k=1}^K\left[\frac{1}{(2\pi\sigma^2\Delta t)^{d/2}}\exp\left(-\frac{\|\Delta B_{t_k}\|^2}{2\Delta t}\right)\right]}\\&=\prod_{k=1}^K\exp\left(-\frac{\|\sigma\Delta B_{t_k}-\sigma u(X_{t_k},t_k)\Delta t\|^2}{2\sigma^2\Delta t}+\frac{\|\Delta B_{t_k}\|^2}{2\Delta t}\right)\\&=\prod_{k=1}^K\exp\left(-\frac{\|\Delta B_{t_k}-u(X_{t_k},t_k)\Delta t\|^2}{2\Delta t}+\frac{\|\Delta B_{t_k}\|^2}{2\Delta t}\right)\end{aligned}\tag{2.41}
$$
</div>

> 原注 10：本推导紧贴 Särkkä et al. (2019) 中给出的推导。

其中倒数第二个等式来自这样的事实：增量 @@MI585f7b745f6b7d5c6d617073746f20585f7b745f7b6b2b317d7d@@ 是在参考过程下生成的，满足 @@MI585f7b745f7b6b2b317d7d3d585f7b745f6b7d2b5c7369676d615c44656c746120425f7b745f6b7d@@，这使我们能够提出 @@MI5c7369676d615e32@@ 并与分母约去。展开 @@MI5c7c5c44656c746120425f7b745f6b7d2d7528585f7b745f6b7d2c745f6b295c44656c746120745c7c5e323d5c7c5c44656c746120425f7b745f6b7d5c7c5e322d327528585f7b745f6b7d2c745f6b295e5c746f705c44656c746120425f7b745f6b7d5c44656c746120742b5c7c7528585f7b745f6b7d2c745f6b295c7c5e325c44656c746120745e32@@，得到：

<div class="math-block">
$$
\begin{aligned}\frac{dP}{d\sigma B}\big((X_{t_k})_{k\in\{1,\dots,K\}}\big)&=\prod_{k=1}^K\exp\left(\frac{-\|\Delta B_{t_k}\|^2+2u(X_{t_k},t_k)^\top\Delta B_{t_k}\Delta t-\|u(X_{t_k},t_k)\|^2\Delta t^2+\|\Delta B_{t_k}\|^2}{2\Delta t}\right)\\&=\exp\left(\sum_{k=1}^K\frac{2u(X_{t_k},t_k)^\top\Delta B_{t_k}\Delta t-\|u(X_{t_k},t_k)\|^2\Delta t^2}{2\Delta t}\right)\\&=\exp\left(\sum_{k=1}^K u(X_{t_k},t_k)\Delta B_{t_k}-\frac12\sum_{k=1}^K\|u(X_{t_k},t_k)\|^2\Delta t\right)\end{aligned}\tag{2.42}
$$
</div>

它只依赖 Brownian 增量 @@MI5c44656c746120425f7b745f6b7d@@ 与漂移 @@MI7528585f7b745f6b7d2c745f6b29@@。取 @@MI5c44656c746120745c746f30@@ 的连续时间极限，我们有 @@MI5c73756d5f6b20755f7b745f6b7d5c44656c746120425f7b745f6b7d5c746f5c696e745f305e5420755f742064425f74@@ 以及 @@MI5c73756d5f6b5c7c755f7b745f6b7d5c7c5e325c44656c746120745c746f5c696e745f305e545c7c755f745c7c5e326474@@，从而得到如下形式的路径测度之比：

<div class="math-block">
$$
\frac{dP}{d\sigma B}(X_{0:T})=\exp\left(-\frac12\int_0^T\|u(X_t,t)\|^2dt+\int_0^T u(X_t,t)dB_t\right)\tag{2.43}
$$
</div>

这个比值 @@MI5c667261637b64507d7b645c7369676d6120427d28585f7b303a547d29@@ 也是 @@MI50@@ 与 @@MI5c7369676d612042@@ 之间的 Radon–Nikodym 导数（RND），它可以用来把一条路径在 @@MI5c7369676d612042@@ 下的似然变换为其在 @@MI50@@ 下的似然。由这一直觉出发，我们可以陈述 Girsanov 定理的形式化版本（Girsanov, 1960; Karatzas et al., 2014; Øksendal, 2003）。

**定理 2.17**（Girsanov 定理）考虑适应于滤子 @@MI285c6d61746863616c20465f74295f7b745c696e5b302c545d7d@@ 的 @@MI64@@ 维 Brownian 运动 @@MI28425f74295f7b745c696e5b302c545d7d@@。给定两个路径测度 @@MI502c50275c696e5c6d61746863616c2050285c6d617468626220525e6429@@，其中 @@MI50275c6c6c2050@@，定义比值的密度过程 @@MI285a5f74295f7b745c696e5b302c545d7d@@：

<div class="math-block">
$$
Z_t:=\mathbb E_P\left[\frac{dP'}{dP}\ \Big|\ \mathcal F_t\right]\tag{2.44}
$$
</div>

它是在截至时刻 @@MI74@@ 的信息下的似然比。那么存在一个可料过程（predictable process）@@MI285c74686574615f73295f7b735c696e5b302c545d7d@@，使得：

<div class="math-block">
$$
Z_t=\exp\left(-\frac12\int_0^t\|\theta_s\|^2ds+\int_0^t\theta_s^\top dB_s\right),\qquad t\in[0,T]\tag{2.45}
$$
</div>

此外，由下式定义的随机过程 @@MI2842275f74295f7b745c696e5b302c545d7d@@：

<div class="math-block">
$$
B'_t:=B_t-\int_0^t\theta_s ds\tag{Girsanov's Theorem}
$$
</div>

在 @@MI5027@@ 下是标准 Brownian 运动，即对任意离散时间点 @@MI303d745f305c6c655c63646f74735c6c6520745f6b5c6c655c63646f74735c6c6520745f4b5c6c652054@@，增量 @@MI5c44656c74612042275f7b745f6b7d3a3d42275f7b745f7b6b2b317d7d2d42275f7b745f6b7d5c73696d5c6d61746863616c204e28302c28745f7b6b2b317d2d745f6b29495f6429@@ 且相互独立。

直观地说，Girsanov 定理提供了一种在保持底层轨迹不变的同时改变路径空间上概率测度的方法。通过选取 @@MI5c74686574615f74@@ 使原路径概率的漂移在变换后抵消，Girsanov 定理说明：@@MI5c74686574615f74@@-tilted 过程在变换后的概率测度下成为标准 Brownian 运动。

为了确保用 Girsanov 定理重新加权得到的路径测度是合法的，我们建立 Novikov 条件：它给出一个可积性条件，保证指数密度过程是满足式 (Martingale Property) 的真正鞅、具有常数期望，从而定义了一次合法的测度变换。

**引理 2.18**（Novikov 条件）设 @@MI28425f74295f7b745c696e5b302c545d7d@@ 是适应于滤子 @@MI285c6d61746863616c20465f74295f7b745c696e5b302c545d7d@@ 的 @@MI64@@ 维 Brownian 运动，@@MI28205c74686574615f74295f7b745c696e5b302c545d7d@@ 是 @@MI5c6d61746863616c20465f74@@-适应过程，它在每个有限时间区间上平方可积，即几乎必然有 @@MI5c696e745f305e545c7c5c74686574615f745c7c5e3264743c5c696e667479@@。那么，如果由下式给出的指数过程

<div class="math-block">
$$
Z_t=\exp\left(-\frac12\int_0^t\|\theta_s\|^2ds+\int_0^t\theta_s^\top dB_s\right)\tag{2.46}
$$
</div>

满足 Novikov 条件：

<div class="math-block">
$$
\mathbb E\left[\exp\left(\frac12\int_0^t\|\theta_s\|^2ds\right)\right]<\infty\tag{Novikov's condition}
$$
</div>

则 @@MI285a5f74295f7b745c696e5b302c545d7d@@ 是满足式 (Martingale Property) 的真正鞅，且对 @@MI745c696e5b302c545d@@ 有常数期望 @@MI5c6d617468626220455b5a5f745d3d31@@。

Novikov 条件的作用是确保 @@MI5a5f74@@ 不损失质量、且被正确地归一化。换言之，它保证 Girsanov 定理中使用的指数 tilt 可以充当路径测度之间合法的似然比，并在路径空间上定义一次恰当的概率测度变换。借助 Girsanov 定理与 Novikov 条件，我们现在可以把路径空间中的测度变换与 KL 散度，表达为随机微分方程中局部的漂移变化。

## 2.6 路径测度的 Radon–Nikodym 导数与 KL 散度

要理解 SB 问题，关键在于理解用来量化两个路径测度 @@MI512c505c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@ 之间距离的度量，即 Kullback–Leibler（KL）散度（也称相对熵或 I-散度），记为 @@MI5c6d617468726d7b4b4c7d28505c7c5129@@（Csiszár, 1975）。

**定义 2.19**（路径测度之间的 KL 散度）给定路径空间上的两个概率测度 @@MI502c50275c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@，KL 散度由下式给出：

<div class="math-block">
$$
\mathrm{KL}(P'\|P)=\mathbb E_{P'}\left[\log\frac{dP'}{dP}\right]=\int_{C([0,T];\mathbb R^d)}\log\frac{dP'}{dP}(X_{0:T})\,dP'(X_{0:T})\tag{2.47}
$$
</div>

其中 @@MI585f7b303a547d@@ 是一个随机过程，@@MI5c667261637b6450277d7b64507d@@ 是 @@MI5027@@ 与 @@MI50@@ 之间的 Radon–Nikodym 导数。

由于我们在第 2.3 节已经把路径测度定义为 SDE 的解，现在可以介绍如何把 KL 散度写成积分形式。首先，我们针对两个 Itô 过程的漂移与扩散，推导 Radon–Nikodym（RN）导数。

**定理 2.20**（受控 Itô 路径测度的 Radon–Nikodym 导数（Särkkä et al., 2019））考虑两个受控 Itô 路径测度 @@MI505e75@@ 与 @@MI505e7b5c74696c646520757d@@，其控制漂移分别为 @@MI75@@ 与 @@MI5c74696c64652075@@，其中 @@MI505e7b5c74696c646520757d5c6c6c20505e75@@<sup>a</sup>。假设它们具有相同的参考漂移 @@MI6628782c7429@@ 与扩散系数 @@MI5c7369676d615f74@@，则由如下 SDE 定义：

<div class="math-block">
$$
P^u:\quad dX_t=(f(X_t,t)+\sigma_t u(X_t,t))dt+\sigma_t dB^u_t,\qquad X_0=x\tag{u-SDE}
$$
</div>

<div class="math-block">
$$
P^{\tilde u}:\quad d\tilde X_t=(f(X_t,t)+\sigma_t\tilde u(\tilde X_t,t))dt+\sigma_t dB^{\tilde u}_t,\qquad \tilde X_0=x\tag{@@MI5c74696c64652075@@-SDE}
$$
</div>

相应路径测度 @@MI505e75@@ 与 @@MI505e7b5c74696c646520757d@@ 的 Radon–Nikodym 导数由下式给出：

<div class="math-block">
$$
\frac{dP^{\tilde u}}{dP^u}(X^u_{0:T})=\exp\left(-\frac12\int_0^T\|(\tilde u-u)(X^u_t,t)\|^2dt+\int_0^T(\tilde u-u)(X^u_t,t)^\top dB^u_t\right)\tag{Path RND}
$$
</div>

其中 @@MI585e755f7b303a547d@@ 表示在 @@MI505e75@@ 下生成的随机过程，@@MI425e755f74@@ 表示 @@MI505e75@@ 下的 Brownian 运动。

> 原注 a：@@MI505e7b5c74696c646520757d5c6c6c20505e75@@ 是指 @@MI505e7b5c74696c646520757d@@ 相对于 @@MI505e75@@ 绝对连续，即在 @@MI505e75@@ 下概率为零的事件在 @@MI505e7b5c74696c646520757d@@ 下概率也为零。

**证明。** Radon–Nikodym 导数的关键思想是：定义一个在 @@MI505e75@@ 下为标准 Brownian 运动的随机过程 @@MI585e755f7b303a547d3a3d28585e755f74295f7b745c696e5b302c545d7d@@，在路径测度 @@MI505e7b5c74696c646520757d@@ 下有多大的可能性。由于 @@MI505e75@@ 与 @@MI505e7b5c74696c646520757d@@ 下的 Brownian 运动只在控制漂移上不同，我们定义漂移的差为：

<div class="math-block">
$$
\theta_t:=(\tilde u-u)(X^u_t,t)\in\mathbb R^d\tag{2.48}
$$
</div>

依照式 (Girsanov's Theorem)，我们可以定义密度过程 @@MI5a5f74@@ 为：

<div class="math-block">
$$
Z_t:=\exp\left(-\frac12\int_0^t\|\theta_s\|^2ds+\int_0^t\theta_s^\top dB_s\right)\qquad\text{s.t.}\quad\mathbb E_{P^u}[Z_T]=1\tag{2.49}
$$
</div>

其中条件 @@MI5c6d617468626220455f7b505e757d5b5a5f545d3d31@@ 来自这样的假设：@@MI5a5f74@@ 满足式 (Novikov's condition) 并且是真正的鞅。由式 (Girsanov's Theorem)，我们知道 @@MI5a5f54@@ 定义了相对于 @@MI505e75@@ 的一个新测度 @@MI5027@@ 的密度比：

<div class="math-block">
$$
Z_t:=\mathbb E_{P^u}\left[\frac{dP'}{dP^u}\ \Big|\ \mathcal F_t\right]\tag{2.50}
$$
</div>

于是，根据式 (Girsanov's Theorem)，新测度 @@MI5027@@ 下的 Brownian 运动 @@MI4227@@ 是标准 Brownian 运动，定义为：

<div class="math-block">
$$
B'_t=B^u_t-\int_0^t\theta_s ds\ \Longrightarrow\ dB^u_t=dB'_t+\theta_t dt\tag{2.51}
$$
</div>

现在，我们可以把式 (u-SDE) 在 Brownian 运动 @@MI4227@@ 下改写为：

<div class="math-block">
$$
\begin{aligned}dX^u_t&=(f(X^u_t,t)+\sigma_t u(X^u_t,t))dt+\sigma_t dB^u_t\\&=(f(X^u_t,t)+\sigma_t u(X^u_t,t))dt+\sigma_t(dB'_t+\theta_t dt)\\&=(f(X^u_t,t)+\sigma_t(u(X^u_t,t)+\theta_t))dt+\sigma_t dB'_t\end{aligned}\tag{2.52}
$$
</div>

代入定义 @@MI5c74686574615f743a3d285c74696c646520752d752928585e755f742c7429@@，我们有：

<div class="math-block">
$$
\begin{aligned}dX^u_t&=(f(X^u_t,t)+\Sigma_t(u(X^u_t,t)+\tilde u(X^u_t,t)-u(X^u_t,t)))dt+\Sigma_t dB^{\tilde u}_t\\&=(f(X^u_t,t)+\Sigma_t\tilde u(X^u_t,t))dt+\Sigma_t dB^{\tilde u}_t\end{aligned}\tag{2.53}
$$
</div>

它与式 (@@MI5c74696c64652075@@-SDE) 完全一致，因此我们断定 @@MI50273d505e7b5c74696c646520757d@@ 且 @@MI42273d425e7b5c74696c646520757d@@。于是，@@MI5c667261637b64505e7b5c74696c646520757d7d7b64505e757d@@ 等于由下式给出的 @@MI5a5f54@@：

<div class="math-block">
$$
\frac{dP^{\tilde u}}{dP^u}(X^u_{0:T})=Z_T=\exp\left(-\frac12\int_0^t\|\theta_s\|^2ds+\int_0^t\theta_s^\top dB^u_s\right)=\exp\left(-\frac12\int_0^t\|(\tilde u-u)(X^u_t,t)\|^2ds+\int_0^t(\tilde u-u)(X^u_t,t)^\top dB^u_s\right)\tag{2.54}
$$
</div>

它正是把式 (u-SDE) 生成的 @@MI505e75@@ 下的随机过程按其以式 (@@MI5c74696c64652075@@-SDE) 定义的 @@MI505e7b5c74696c646520757d@@ 下的概率重新加权的 Radon–Nikodym 导数。□

<figure class="fig-block">
<img src="/images/sb-bridges/fig_5.webp" alt="图 5" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 5</span>用 Radon–Nikodym 导数做测度变换。图中在两种概率测度下展示扩散过程的样本轨迹。左上：参考测度 @@MI51@@ 下的轨迹，由无控制的参考漂移 @@MI6628585f742c7429@@ 支配。左下：受控测度 @@MI505e75@@ 下的轨迹，其动力学包含额外的控制漂移 @@MI7528585f742c7429@@。右：同一批参考轨迹按 Radon–Nikodym 导数 @@MI5c667261637b64505e757d7b64517d@@ 重新加权，与控制对齐的路径获得更高的似然，与控制的相反方向的路径获得更低的似然。颜色深浅表示对数似然比 @@MI5c6c6f675c667261637b64505e757d7b64517d@@，说明受控动力学可以解释为同一底层路径空间上的测度变换。</figcaption>
</figure>

由定义 2.19，我们把路径测度之间的 KL 散度定义为两个 Itô 过程之间 Radon–Nikodym 导数的对数的期望。利用定理 2.20，我们可以给出 KL 散度相应的积分形式。

**推论 2.21**（Itô 路径测度的 KL 散度）考虑两个受控路径测度 @@MI505e7b5c74696c646520757d@@ 与 @@MI505e75@@，其中 @@MI505e7b5c74696c646520757d5c6c6c20505e75@@，它们的控制漂移分别为 @@MI75@@ 与 @@MI5c74696c64652075@@，SDE 为式 (u-SDE) 与式 (@@MI5c74696c64652075@@-SDE)。@@MI505e7b5c74696c646520757d@@ 相对于 @@MI505e75@@ 的 KL 散度由下式给出：

<div class="math-block">
$$
\mathrm{KL}(P^{\tilde u}\|P^u)=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\log\frac{dP^{\tilde u}}{dP^u}(X^{\tilde u}_{0:T})\right]=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\frac12\int_0^t\|\tilde u(X^{\tilde u}_t,t)-u(X^{\tilde u}_t,t)\|^2ds\right]\tag{Path KL Divergence}
$$
</div>

其中 @@MI585e7b5c74696c646520757d5f7b303a547d@@ 表示在 @@MI505e7b5c74696c646520757d@@ 的律下采样的随机轨迹。当 @@MI505e753a3d51@@ 是控制为零 @@MI755c657175697630@@ 的参考路径测度、其 SDE 为 @@MI64585f743d6628585f742c742964742b5c7369676d615f742064425f74@@ 时，KL 散度退化为：

<div class="math-block">
$$
\mathrm{KL}(P^{\tilde u}\|Q)=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\log\frac{dP^{\tilde u}}{dQ}(X^{\tilde u}_{0:T})\right]=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\frac12\int_0^t\|\tilde u(X^{\tilde u}_t,t)\|^2ds\right]\tag{2.55}
$$
</div>

**证明。** 从我们对式 (Path RND) 的定义出发，可以把定义 2.19 中路径测度 KL 散度的表达式展开为：

<div class="math-block">
$$
\mathrm{KL}(P^{\tilde u}\|P^u)=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\log\frac{dP^{\tilde u}}{dP^u}(X^{\tilde u}_{0:T})\right]=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[-\frac12\int_0^t\|(\tilde u-u)(X^{\tilde u}_t,t)\|^2ds+\int_0^t(\tilde u-u)(X^{\tilde u}_t,t)^\top dB^u_s\right]\tag{2.56}
$$
</div>

其中 @@MI585e7b5c74696c646520757d5f7b303a547d@@ 上的上标用来显式指明它们是在 @@MI505e7b5c74696c646520757d@@ 下生成的随机过程。回忆标准 Brownian 运动的 Itô 积分在其相伴的路径测度下取期望时为零。然而，式 (2.56) 中的期望是在 @@MI505e7b5c74696c646520757d@@ 下取的，而 Brownian 运动是在 @@MI505e75@@ 下的，因此要使该 Itô 积分消失，我们需要把 @@MI64425e755f73@@ 用 @@MI64425e7b5c74696c646520757d5f73@@ 表示。

为此，我们应用式 (Girsanov's Theorem)：测度 @@MI505e7b5c74696c646520757d@@ 下的 Brownian 运动 @@MI425e7b5c74696c646520757d@@ 是标准 Brownian 运动，由下式定义：

<div class="math-block">
$$
B^{\tilde u}_t=B^u_t-\int_0^t\theta_s ds\ \Longrightarrow\ dB^u_t=dB^{\tilde u}_t+\theta_t dt\tag{2.57}
$$
</div>

其中我们把 @@MI285c74686574615f74295f7b745c696e5b302c545d7d@@ 按定理 2.20 定义为控制漂移之差 @@MI5c74686574615f743a3d285c74696c646520752d752928585e7b5c74696c646520757d5f742c7429@@，沿 @@MI505e7b5c74696c646520757d@@ 下生成的受控轨迹取值。因此，我们可以把式 (2.56) 改写为：

<div class="math-block">
$$
\begin{aligned}\mathrm{KL}(P^{\tilde u}\|P^u)&=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[-\frac12\int_0^t\|(\tilde u-u)(X^{\tilde u}_t,t)\|^2ds+\int_0^t(\tilde u-u)(X^{\tilde u}_t,t)^\top\big(dB^{\tilde u}_s+(\tilde u-u)(X^{\tilde u}_s,s)ds\big)\right]\\&=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[-\frac12\int_0^t\|(\tilde u-u)(X^{\tilde u}_t,t)\|^2ds+\underbrace{\int_0^t(\tilde u-u)(X^{\tilde u}_t,t)^\top dB^{\tilde u}_s}_{\text{在期望下消失}}+\int_0^t\|(\tilde u-u)(X^{\tilde u}_t,t)\|^2ds\right]\\&=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\frac12\int_0^t\|(\tilde u-u)(X^{\tilde u}_t,t)\|^2ds\right]\end{aligned}\tag{2.58}
$$
</div>

这就是路径测度 KL 散度的积分形式。只需代入 @@MI755c657175697630@@，就得到 @@MI505e753d51@@ 为无控制漂移的参考路径测度时的 KL 散度：

<div class="math-block">
$$
\mathrm{KL}(P^{\tilde u}\|Q)=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\log\frac{dP^{\tilde u}}{dQ}(X^{\tilde u}_{0:T})\right]=\mathbb E_{X^{\tilde u}_{0:T}\sim P^{\tilde u}}\left[\frac12\int_0^t\|\tilde u(X^{\tilde u}_t,t)\|^2ds\right]\tag{2.59}
$$
</div>

这正是我们将用来定义动态 SB 目标的 KL 散度形式。□

受控扩散路径测度之间的 Radon–Nikodym 导数，为"漂移的改变如何修改轨迹的概率"提供了显式的表示（图 5）。利用式 (Girsanov's Theorem)，这一测度变换产生一个二次控制代价，其期望化归为两个测度之间的路径空间 KL 散度。最后的积分表明：最小化受控路径测度之间的 KL 散度，等价于最小化采样随机路径上漂移之差的平方的期望。

## 2.7 任意参考动力学下的 Schrödinger 桥

回忆第 2.3 节中的受控路径测度族 @@MI505e755c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@，它刻画由如下受控 SDE 生成的随机过程 @@MI585f7b303a547d5c696e2043285b302c545d3b5c6d617468626220525e6429@@ 的概率律：

<div class="math-block">
$$
dX_t=(f(X_t,t)+\sigma_t u(X_t,t))dt+\sigma_t dB_t\tag{Controlled SDE}
$$
</div>

其中 @@MI6628782c7429@@ 是参考漂移，@@MI7528782c7429@@ 是控制漂移，@@MI5c7369676d615f74@@ 是标量扩散系数。我们还把参考路径测度定义为 @@MI755c657175697630@@、漂移只由 @@MI6628782c7429@@ 构成的那个特例。

在受控路径测度族之内，动态 Schrödinger 桥（SB）问题寻求控制漂移 @@MI755e5c73746172@@：它对参考路径测度的扰动最小，同时把过程引导到指定的边缘分布之间。

更确切地说，最小化相对参考路径测度的扰动被定义为最小化 KL 散度；由推论 2.21，这等价于最小化"用控制漂移扰动参考动力学所产生的动能"。因此，动态 SB 可以解释为：在满足边缘分布约束 @@MI585f305c73696d5c70695f30@@ 与 @@MI585f545c73696d5c70695f54@@ 的前提下，选取对参考动力学扰动最小的控制漂移。

**定义 2.22**（任意参考动力学下的动态 Schrödinger 桥）设 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 表示指定的初始与终端分布。参考动力学由漂移 @@MI66@@ 定义的动态 Schrödinger 桥问题，旨在确定最优控制漂移 @@MI755e5c73746172@@，使诱导路径测度的 KL 散度在边缘约束下最小：

<div class="math-block">
$$
\inf_{P^u\in\mathcal P(C([0,T];\mathbb R^d))}\mathrm{KL}(P^u\|Q)=\inf_{u\in\mathcal U}\ \mathbb E_{X^u_{0:T}\sim P^u}\left[\int_0^T\frac12\|u(X^u_t,t)\|^2dt\right]\tag{Dynamic SB}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}dX^u_t=(f(x,t)+\sigma_t u(x,t))dt+\sigma_t dB_t\\ X^u_0\sim\pi_0,\quad X^u_T\sim\pi_T\end{cases}
$$
</div>

其中 KL 散度由推论 2.21 给出，并定义：

(i) @@MI5c6d61746863616c20553d5c7b755c696e20435e31285c6d617468626220525e645c74696d65735b302c545d3b5c6d617468626220525e64295c6d69645c65786973747320433e302c5c205c666f72616c6c28782c74295c696e5c6d617468626220525e645c74696d65735b302c545d2c5c207528782c74295c6c65204328312b5c7c785c7c295c7d@@ 为所有可行控制漂移的集合，它包含所有增长不快于线性的光滑控制场，从而保证受控随机动力学保持良好性态（Nüske et al., 2021）<sup>a</sup>。

(ii) @@MI505e755c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@ 为由受控 SDE 诱导的路径测度，@@MI585e755f7b303a547d@@ 为在受控 SDE 下生成、概率律为 @@MI505e75@@ 的随机过程。

求解式 (Dynamic SB) 所得的最优对 @@MI28755e5c737461722c505e5c7374617229@@ 定义了 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间相对于 @@MI66@@ 的 Schrödinger 桥。

> 原注 a：在本指南的其余部分，我们假设优化是在可行控制集合上进行，并不再把它作为约束显式写出。

除了写成 @@MI505e75@@ 下随机过程的期望，我们也可以把问题写成时间依赖的边缘密度 @@MI705f745c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 的形式，这里的密度定义在状态 @@MI5c6d617468626220525e64@@ 上的概率分布空间之中：

<div class="math-block">
$$
\inf_{(u,p_t)}\int_0^T\int_{\mathbb R^d}\left[\frac12\|u(x,t)\|^2\right]p_t(x)dxdt\tag{Density Dynamic SB Problem}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}\partial_t p_t(x)=-\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)+\dfrac{\sigma_t^2}{2}\Delta p_t(x)\\ p_0=\pi_0,\quad p_T=\pi_T\end{cases}
$$
</div>

其中边缘分布满足 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@，@@MI705f74@@ 的演化满足第 2.4 节导出的式 (Controlled Fokker-Planck Equation)。

由于式 (Density Dynamic SB Problem) 中的约束优化问题需要同时对 @@MI7528782c7429@@ 与 @@MI705f74287829@@ 最小化，而二者通过 Fokker–Planck PDE 约束耦合在一起，我们无法直接最小化该目标——因为 @@MI7528782c7429@@ 的任何变化都会隐含地改变 @@MI705f74287829@@。因此，我们引入 Lagrange 乘子 @@MI5c7073695f74@@，把式 (Density Dynamic SB Problem) 变成一个无约束优化问题，其 Lagrangian 为：

<div class="math-block">
$$
\mathcal L(p,u,\psi_t):=\int_0^T\int_{\mathbb R^d}\Big\{\frac12\|u(x,t)\|^2p_t(x)+\psi_t(x)\Big(\partial_t p_t(x)+\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)-\sigma_t^2\Delta p_t(x)\Big)\Big\}dxdt\tag{2.60}
$$
</div>

这一优化问题给出满足如下最优性条件的密度与控制漂移对 @@MI28755e5c737461722c705e5c737461725f7429@@（Caluya et al., 2021）。

**命题 2.23**（动态 Schrödinger 桥的最优性条件（Caluya et al., 2021））使式 (2.60) 最小的最优状态 PDF 与最优控制对 @@MI28755e5c737461722c705e5c737461725f7429@@，是如下一对 PDE 的解：

<div class="math-block">
$$
\begin{cases}\partial_t\psi_t+\dfrac{\sigma_t^2}{2}\|\nabla\psi_t\|^2+\langle\nabla\psi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\psi_t\\[4pt]\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla\psi_t)\big)=\dfrac{\sigma_t^2}{2}\Delta p^\star_t\end{cases}\qquad\text{s.t.}\quad\begin{cases}p^\star_0=\pi_0\\ p^\star_T=\pi_T\end{cases}\tag{HJB-FP System}
$$
</div>

其中 @@MI5c7073695f74287829@@ 是 Lagrange 乘子。最优控制 @@MI755e5c73746172@@ 也可以用 @@MI5c7073695f74@@ 写成：

<div class="math-block">
$$
u^\star(x,t)=\sigma_t\nabla\psi_t(x),\qquad\forall(x,t)\in\mathbb R^d\times[0,T]\tag{2.61}
$$
</div>

**证明。** 现在我们来拆解这一结论的证明，它沿用了（Caluya et al., 2021）中命题 1 的证明。展开式 (2.60) 中的 Lagrangian，我们有：

<div class="math-block">
$$
\begin{aligned}\mathcal L(p,u,\psi):=&\int_0^T\int_{\mathbb R^d}\frac12\|u(x,t)\|^2p_t(x)dxdt+\underbrace{\int_0^T\int_{\mathbb R^d}\psi_t(x)\partial_t p_t(x)dxdt}_{(\star)}\\&+\underbrace{\int_0^T\int_{\mathbb R^d}\psi_t(x)\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)dxdt}_{(\diamond)}\\&-\underbrace{\int_0^T\int_{\mathbb R^d}\psi_t(x)\frac{\sigma_t^2}{2}\Delta p_t(x)dxdt}_{(\blacktriangle)}\end{aligned}\tag{2.62}
$$
</div>

由于我们希望避免对 @@MI705e5c73746172@@ 求导，就用分部积分把导数移到 Lagrange 乘子 @@MI5c7073695f74287829@@ 上。对于项 @@MI285c7374617229@@，我们有：

<div class="math-block">
$$
\int_{\mathbb R^d}\int_0^T\underbrace{\psi_t(x)}_{u}\underbrace{\partial_t p_t(x)}_{dv}dtdx=\int_{\mathbb R^d}\Big(\underbrace{[\psi_t(x)p_t(x)]_{t=0}^T}_{\text{常数}}-\int_0^T p_t(x)\partial_t\psi_t(x)dt\Big)dx=-\int_{\mathbb R^d}\int_0^T p_t(x)\partial_t\psi_t(x)dtdx\tag{2.63}
$$
</div>

其中边界项化为常数 @@MI5c696e745c7073695f302878295c70695f3028782964746478@@ 与 @@MI5c696e745c7073695f542878295c70695f5428782964746478@@，它们不依赖优化变量 @@MI705f74@@，可以从 Lagrangian 中丢掉。对于项 @@MI285c6469616d6f6e6429@@，由于边界条件在无穷远处消失<sup>11</sup>，我们可以用散度恒等式 @@MI5c696e745c7073695f745c6e61626c615c63646f7420763d2d5c696e7420765c63646f745c6e61626c615c7073695f74@@ 作分部积分：

<div class="math-block">
$$
\int_0^T\int_{\mathbb R^d}\psi_t(x)\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)dxdt=-\int_0^T\int_{\mathbb R^d}p_t(x)\nabla\psi_t(x)\cdot(f(x,t)+\sigma_t u(x,t))dxdt\tag{2.64}
$$
</div>

> 原注 11：边缘密度 @@MI705f74@@ 的积分必须为 1，而 @@MI5c6d617468626220525e64@@ 是无界的，因此它在 @@MI5c7c785c7c5c746f5c696e667479@@ 时必须趋于零。

最后，我们做两次分部积分来化简项 @@MI285c626c61636b747269616e676c6529@@：

<div class="math-block">
$$
\begin{aligned}-\int_0^T\int_{\mathbb R^d}\psi_t(x)\frac{\sigma_t^2}{2}\Delta p_t(x)dxdt&=-\int_0^T\int_{\mathbb R^d}\psi_t(x)\frac{\sigma_t^2}{2}\sum_{i,j=1}^d\frac{\partial^2}{\partial x_i\partial x_j}p_t(x)dxdt\\&=-\sum_{i,j=1}^d\int_0^T\frac{\sigma_t^2}{2}\int_{\mathbb R^d}\underbrace{\psi_t(x)}_{u}\underbrace{\frac{\partial}{\partial x_i}\Big(\frac{\partial}{\partial x_j}p_t(x)\Big)}_{dv}dxdt\\&=\sum_{i,j=1}^d\int_0^T\frac{\sigma_t^2}{2}\int_{\mathbb R^d}\underbrace{\frac{\partial}{\partial x_i}\psi_t(x)}_{u}\underbrace{\frac{\partial}{\partial x_j}p_t(x)}_{dv}dxdt\\&=-\sum_{i,j=1}^d\int_0^T\frac{\sigma_t^2}{2}\int_{\mathbb R^d}p_t(x)\frac{\partial^2}{\partial x_i\partial x_j}\psi_t(x)dxdt\qquad\underbrace{\text{（对 }i=j\text{ 求和给出 }\psi_t\text{ 的 Laplacian）}}\\&=-\int_0^T\int_{\mathbb R^d}\frac{\sigma_t^2}{2}p_t(x)\Delta\psi_t(x)dxdt\end{aligned}\tag{2.65}
$$
</div>

现在，把所有项代回式 (2.62)，我们得到：

<div class="math-block">
$$
\begin{aligned}\mathcal L(p_t,u,\psi)=&\int_0^T\int_{\mathbb R^d}\frac12\|u(x,t)\|^2p_t(x)dxdt-\int_{\mathbb R^d}\int_0^T p_t(x)\partial_t\psi_t(x)dtdx\\&-\int_0^T\int_{\mathbb R^d}p_t(x)\nabla\psi_t(x)\cdot(f(x,t)+\sigma_t u(x,t))dxdt-\int_0^T\int_{\mathbb R^d}\frac{\sigma_t^2}{2}p_t(x)\Delta\psi_t(x)dxdt\\=&\int_0^T\int_{\mathbb R^d}\Big[\frac12\|u(x,t)\|^2-\partial_t\psi_t(x)-\nabla\psi_t(x)\cdot(f(x,t)+\sigma_t u(x,t))-\frac{\sigma_t^2}{2}\Delta\psi_t(x)\Big]p_t(x)dxdt\end{aligned}\tag{2.66}
$$
</div>

把依赖 @@MI7528782c7429@@ 的项分离出来，我们得到如下最小化问题：

<div class="math-block">
$$
\inf_u\Big\{\frac12\|u(x,t)\|^2-\underbrace{\nabla\psi_t(x)\cdot\sigma_t u(x,t)}_{(\sigma_t u(x,t))^\top(\nabla\psi_t(x))}=\frac12\|u(x,t)\|^2-\sigma_t u(x,t)^\top\nabla\psi_t(x)\Big\}\tag{2.67}
$$
</div>

通过配方，我们得到：

<div class="math-block">
$$
\inf_u\Big\{\frac12\|u(x,t)\|^2-\sigma_t u(x,t)^\top\nabla\psi_t(x)+\underbrace{\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2}_{\text{平方项}}-\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2\Big\}=\inf_u\Big\{\underbrace{\frac12\|u(x,t)-\sigma_t\nabla\psi_t(x)\|^2}_{\text{最小化此项给出 }u^\star}-\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2\Big\}\tag{2.68}
$$
</div>

由于第二项不依赖 @@MI7528782c7429@@，最小化第一项就给出最优 @@MI755e5c7374617228782c7429@@ 的表达式 (2.61)：

<div class="math-block">
$$
u^\star(x,t)=\sigma_t\nabla\psi_t(x)\tag{2.69}
$$
</div>

把这一表达式代入式 (2.62) 中的 Lagrangian，我们得到：

<div class="math-block">
$$
\begin{aligned}\mathcal L(p,u^\star,\psi)&=\int_0^T\int_{\mathbb R^d}\Big\{\frac12\|\underbrace{\sigma_t\nabla\psi_t(x)}_{u^\star(x,t)}\|^2-\partial_t\psi_t(x)-\nabla\psi_t(x)\cdot(f(x,t)+\underbrace{\sigma_t\sigma_t\nabla\psi_t(x)}_{u^\star(x,t)})-\frac{\sigma_t^2}{2}\Delta\psi_t(x)\Big\}p_t(x)dxdt\\&=\int_0^T\int_{\mathbb R^d}\Big\{\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2-\partial_t\psi_t(x)-\langle\nabla\psi_t(x),f(x,t)\rangle-\sigma_t^2\|\nabla\psi_t(x)\|^2-\frac{\sigma_t^2}{2}\Delta\psi_t(x)\Big\}p_t(x)dxdt\\&=\int_0^T\int_{\mathbb R^d}\Big\{-\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2-\partial_t\psi_t(x)-\langle\nabla\psi_t(x),f(x,t)\rangle-\frac{\sigma_t^2}{2}\Delta\psi_t(x)\Big\}p_t(x)dxdt\end{aligned}\tag{2.70}
$$
</div>

由于 @@MI755e5c73746172@@ 通过 Fokker–Planck 约束决定了最优的 @@MI705e5c737461725f74@@，Lagrangian 不能对 @@MI705e5c737461725f74@@ 变分，因此要使最优性对任意的 @@MI705f74@@ 成立，花括号内的表达式必须为零：

<div class="math-block">
$$
-\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2-\partial_t\psi_t(x)-\langle\nabla\psi_t(x),f(x,t)\rangle-\frac{\sigma_t^2}{2}\Delta\psi_t(x)=0\tag{2.71}
$$
</div>

或者等价地：

<div class="math-block">
$$
\partial_t\psi_t(x)+\frac{\sigma_t^2}{2}\|\nabla\psi_t(x)\|^2+\langle\nabla\psi_t(x),f(x,t)\rangle=\frac{\sigma_t^2}{2}\Delta\psi_t(x)\tag{2.72}
$$
</div>

它正是式 (HJB-FP System) 中的 Hamilton–Jacobi–Bellman（HJB）方程。把 @@MI755e5c7374617228782c7429@@ 的最优表达式代入式 (HJB-FP System) 中的 FP 方程，我们得到最优密度函数 @@MI705e5c737461725f74@@ 的 FP 方程：

<div class="math-block">
$$
\partial_t p^\star_t(x)=-\nabla\cdot\Big(p^\star_t(x)\big(f(x,t)+\underbrace{\sigma_t\sigma_t\nabla\psi_t(x)}_{u^\star(x,t)}\big)\Big)+\frac{\sigma_t^2}{2}\Delta p^\star_t(x)\tag{2.73}
$$
</div>

它给出式 (HJB-FP System) 中的 Fokker–Planck（FP）方程。最后，边界条件 @@MI705e5c737461725f303d5c70695f30@@ 与 @@MI705e5c737461725f543d5c70695f54@@ 直接来自式 (Density Dynamic SB Problem)，于是得到非线性 PDE 方程组：

<div class="math-block">
$$
\begin{cases}\partial_t\psi_t+\dfrac{\sigma_t^2}{2}\|\nabla\psi_t\|^2+\langle\nabla\psi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\psi_t\\[4pt]\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla\psi_t)\big)=\dfrac{\sigma_t^2}{2}\Delta p^\star_t\end{cases}\qquad\text{s.t.}\quad\begin{cases}p^\star_0=\pi_0\\ p^\star_T=\pi_T\end{cases}\tag{HJB-FP System}
$$
</div>

它定义了求解动态 SB 问题的最优对 @@MI285c7073695f742c705e5c737461725f7429@@，等价地也定义了 @@MI28755e5c737461722c705e5c737461725f7429@@。□

尽管式 (HJB-FP System) 中的耦合非线性 PDE 系统完全刻画了最优的控制–密度对 @@MI28755e5c737461722c705e5c737461725f7429@@，但在一般情况下求解该系统仍然很困难，尤其是在非线性先验动力学与任意边缘约束之下。走向可解性的关键一步是 Hopf–Cole 变换，它把式 (HJB-FP System) 中的非线性系统转变成一对等价的线性 PDE。

在继续推导这些线性 PDE 最优性条件之前，我们先简要回顾几种常见的参考过程 @@MI51@@，它们出现在各种 SB 表述与现代生成建模框架之中。

**Schrödinger 桥的参考过程**

除了纯 Brownian 运动 @@MI5c7369676d612042@@ 之外，我们现在再定义几种常见的参考过程 @@MI51@@，以揭示各种生成建模范式与动态 Schrödinger 桥问题之间的联系。

**Ornstein–Uhlenbeck（OU）过程。** Ornstein–Uhlenbeck（OU）过程是 SB 文献中一类常见的参考过程（De Bortoli et al., 2021; Shi et al., 2023; Vargas et al., 2021），形式为：

<div class="math-block">
$$
dX_t=-\beta X_t dt+\sigma_t dB_t\tag{Ornstein–Uhlenbeck SDE}
$$
</div>

与纯 Brownian 运动不同，OU 过程引入了一个把系统拉向原点的确定性漂移 @@MI2d5c6265746120585f74@@，从而产生均值回复的随机过程。Brownian 运动的方差会发散，而 OU 过程则趋于一个平稳的 Gaussian 分布。

**Variance Exploding SDEs**。 经典的基于分数的生成建模框架（Huang et al., 2021; Song et al., 2019; 2020b）采用 variance exploding SDE（VESDE）这一族作为参考过程，其形式为：

<div class="math-block">
$$
dX_t=\sqrt{d\sigma_t^2/dt}\,dB_t,\qquad X_0\sim\pi_0\tag{Variance Exploding SDE}
$$
</div>

其中 @@MI5c7369676d615f745e32@@ 是随时间增长的方差。把该 SDE 在时间 @@MI5b302c745d@@ 上积分，方差定义为 @@MI5c626574615f743a3d5c696e745f305e745c7369676d615f735e326473@@，它随时间增长。因此，边缘密度由 @@MI5c6d61746863616c204e28302c5c626574615f7420495f6429@@ 给出。

**Variance Preserving SDEs**。 另一类参考过程是 variance-preserving SDE（VPSDE），它是被广泛采用的去噪扩散概率模型（DDPM）框架的基础（Ho et al., 2020; Sohl-Dickstein et al., 2015; Song et al., 2020b），形式为：

<div class="math-block">
$$
dX_t=-\frac12\beta_t X_t dt+\sqrt{\beta_t}\,dB_t,\qquad X_0\sim\pi_0\tag{Variance Preserving SDE}
$$
</div>

与 VESDE 不同，VPSDE 中的漂移项与扩散项经过精心平衡，使过程的总方差大致保持常数，其边缘分布服从常方差的 Gaussian @@MI5c6d61746863616c204e28302c495f6429@@。

人们也探索过其它参考过程，包括 VESDE 中系数 @@MI5c7369676d615f74@@ 的其它定义（Karras et al., 2022; Song et al., 2023）、sub-VPSDE（Song et al., 2020b）以及分数阶 Brownian 运动（Nobis et al., 2025），我们将在第 5.6 节深入探讨它们。

至此，我们已经定义了给定任意参考过程 @@MI51@@ 的动态 SB 问题、定义最优控制–密度对 @@MI28755e5c737461722c705e5c737461725f7429@@ 的非线性 PDE 系统，以及文献中常见的若干参考过程 @@MI51@@ 的例子；接下来我们转向 Hopf–Cole 变换的推导。这一变换把非线性 PDE 条件转变成一个线性 PDE 条件系统，其解是一对随时间演化的 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@，它们定义了 SB 的边缘密度，并类似于第 1.4 节中定义最优静态 SB 问题 @@MI5c70695e5c737461725f7b302c547d@@ 的静态 Schrödinger 势 @@MI285c7661727068692c5c6861745c76617270686929@@。

## 2.8 Hopf–Cole 变换

Hopf–Cole 变换使我们能够把整条轨迹上耦合的非线性 PDE 转变成一个**只在边界约束处耦合**的线性 PDE 系统。这是通过从最优控制–密度对 @@MI28755e5c737461722c705e5c737461725f7429@@ 到一对势函数 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 的变量替换实现的，后者定义一个耦合的线性 PDE 系统。为推导它，我们先回顾式 (HJB-FP System)：

<div class="math-block">
$$
\partial_t\psi_t+\frac{\sigma_t^2}{2}\|\nabla\psi_t\|^2+\langle\nabla\psi_t,f\rangle=-\frac{\sigma_t^2}{2}\Delta\psi_t\tag{HJB Equation}
$$
</div>

<div class="math-block">
$$
\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla\psi_t)\big)=\frac{\sigma_t^2}{2}\Delta p^\star_t\tag{FP Equation}
$$
</div>

为了理解 Hopf–Cole 变换背后的直觉，我们可以做一个简单的观察：二次项 @@MI5c667261637b5c7369676d615f745e327d7b327d5c7c5c6e61626c615c7073695c7c5e32@@ 是 HJB-FP 系统中唯一的非线性项。因此，这一变换的目标就是回答：如何定义一个变量替换，使这一项变成线性的？

这正是 Hopf–Cole 变换的目标：它为非线性的 HJB-FP 系统定义一个变量替换，使其能够通过一个线性 PDE 系统来求解，而该线性系统的解恰好与非线性系统的解一致。

**定理 2.24**（Hopf–Cole 变换）给定由确定性漂移 @@MI6628782c7429@@、扩散系数 @@MI5c7369676d615f74@@ 与边界边缘分布 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 定义的参考过程，我们可以应用如下变量替换 @@MI285c7073692c705e5c737461725f74295c6d617073746f285c7661727068695f742c5c6861745c7661727068695f7429@@：

<div class="math-block">
$$
\psi_t(x)=\log\varphi_t(x),\qquad p^\star_t(x)=\varphi(x)\hat\varphi(x)\tag{Hopf-Cole Transform}
$$
</div>

它把式 (HJB Equation) 与式 (FP Equation) 转变成关于 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 的线性 PDE 系统：

<div class="math-block">
$$
\begin{cases}\partial_t\varphi_t+\langle\nabla\varphi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\varphi_t\\[4pt]\partial_t\hat\varphi_t+\nabla\cdot(\hat\varphi_t f)=\dfrac{\sigma_t^2}{2}\Delta\hat\varphi_t\end{cases}\qquad\text{s.t.}\quad\begin{cases}p^\star_0=\varphi_0\hat\varphi_0\\ p^\star_T=\varphi_T\hat\varphi_T\end{cases}\tag{Hopf-Cole PDEs}
$$
</div>

它定义了 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 的动力学与终端条件。此外，最优控制可以写成：

<div class="math-block">
$$
u^\star(x,t)=\sigma_t\nabla\log\varphi_t(x)\tag{Optimal Control with SB Potential}
$$
</div>

**推导。** 为了从第一性原理推导它，我们可以从一个关于 Laplacian 的众所周知的性质出发：对数的 Laplacian 会产生平方梯度。我们可以利用这一性质，把 Laplacian @@MI5c44656c74615c7073695f74@@ 写成平方梯度的形式，从而抵消二次项。具体地，我们先为变量替换 @@MI5c7073695c6d617073746f5c766172706869@@ 设定一个 ansatz：

<div class="math-block">
$$
\psi_t(x)=C\log\varphi_t(x)\iff\varphi_t(x)=\exp\left(\frac{\psi_t(x)}{C}\right)\tag{2.74}
$$
</div>

其中 @@MI43@@ 是某个未知的标量常数。现在我们把每一处含 @@MI5c7073695f74@@ 的项都用 @@MI5c766172706869@@ 表示。

(i) 二次项变为：

<div class="math-block">
$$
\frac{\sigma_t^2}{2}\|\nabla\psi_t\|^2=\frac{\sigma_t^2}{2}\|\nabla(C\log\varphi_t)\|^2=\frac{\sigma_t^2C^2}{2}\left\|\frac{\nabla\varphi_t}{\varphi_t}\right\|^2=\frac{\sigma_t^2C^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}\tag{2.75}
$$
</div>

(ii) Laplacian 项变为：

<div class="math-block">
$$
-\frac{\sigma_t^2}{2}\Delta\psi_t=-\frac{\sigma_t^2}{2}\big(\nabla\cdot\nabla(C\log\varphi_t)\big)=-\frac{\sigma_t^2}{2}C\nabla\cdot\left(\frac{\nabla\varphi_t}{\varphi_t}\right)=-\frac{\sigma_t^2}{2}C\nabla\cdot\big(\varphi_t^{-1}\nabla\varphi_t\big)\tag{2.76}
$$
</div>

应用散度的乘积法则 @@MI5c6e61626c615c63646f74287576293d285c6e61626c612075295c63646f7420762b75285c6e61626c615c63646f74207629@@，我们得到：

<div class="math-block">
$$
-\frac{\sigma_t^2}{2}\Delta\psi=-\frac{\sigma_t^2}{2}C\big(\nabla\cdot(\varphi^{-1}\nabla\varphi)\big)=-\frac{\sigma_t^2}{2}C\big(\nabla(\varphi^{-1})\cdot\nabla\varphi+\varphi^{-1}(\nabla\cdot\nabla\varphi)\big)\tag{2.77}
$$
</div>

<div class="math-block">
$$
=-\frac{\sigma_t^2}{2}C\left(\frac{\Delta\varphi}{\varphi}-\frac{\|\nabla\varphi\|^2}{\varphi^2}\right)=\frac{\sigma_t^2}{2}C\left(\frac{\|\nabla\varphi\|^2}{\varphi^2}-\frac{\Delta\varphi}{\varphi}\right)\tag{2.78}
$$
</div>

为确定能使二次项抵消的 @@MI43@@ 的值，我们令二者相等：

<div class="math-block">
$$
\frac{\sigma_t^2C^2}{2}\frac{\|\nabla\varphi\|^2}{\varphi^2}=\frac{\sigma_t^2}{2}C\frac{\|\nabla\varphi\|^2}{\varphi^2}\ \Longrightarrow\ C=1\tag{2.79}
$$
</div>

现在，我们已经把映射 @@MI5c7073695f745c6d617073746f5c7661727068695f74@@ 定义为 @@MI5c7073695f742878293d5c6c6f675c7661727068695f74287829@@，它使 HJB 偏微分方程变为线性。把 @@MI5c7073695f742878293d5c6c6f675c7661727068695f74287829@@ 代入式 (FP Equation)，我们得到：

<div class="math-block">
$$
\begin{aligned}&\partial_t\log\varphi_t+\langle\nabla\log\varphi_t,f\rangle+\frac{\sigma_t^2}{2}\|\nabla\log\varphi_t\|^2=-\frac{\sigma_t^2}{2}\Delta\log\varphi_t\\&\frac{1}{\varphi_t}\partial_t\varphi_t+\frac{1}{\varphi_t}\langle\nabla\varphi_t,f\rangle+\frac{\sigma_t^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}=-\frac{\sigma_t^2}{2}\left(\frac{\Delta\varphi_t}{\varphi_t}-\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}\right)\\&\frac{1}{\varphi_t}\partial_t\varphi_t+\frac{1}{\varphi_t}\langle\nabla\varphi_t,f\rangle+\frac{\sigma_t^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}=-\frac{\sigma_t^2}{2}\frac{\Delta\varphi_t}{\varphi_t}+\frac{\sigma_t^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}\end{aligned}\tag{2.80}
$$
</div>

从两边减去 @@MI5c667261637b5c7369676d615f745e327d7b327d5c667261637b5c7c5c6e61626c615c7661727068695c7c5e327d7b5c7661727068695e327d@@ 并乘以 @@MI5c7661727068695f74@@，我们得到：

<div class="math-block">
$$
\partial_t\varphi_t+\langle\nabla\varphi_t,f\rangle=-\frac{\sigma_t^2}{2}\Delta\varphi_t\tag{2.81}
$$
</div>

它正是式 (Hopf-Cole PDEs) 中的第一个方程。

现在，我们需要为 @@MI705f74@@ 定义一个变量替换，以在式 (FP Equation) 中解耦 @@MI705e5c737461725f74@@ 与 @@MI5c6e61626c615c7073695f74@@。把我们第一个映射 @@MI5c7073695f742878293d5c6c6f675c7661727068695f74287829@@ 代入 Fokker–Planck 方程，我们得到：

<div class="math-block">
$$
\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla\psi_t)\big)=\frac{\sigma_t^2}{2}\Delta p^\star_t
$$
</div>

<div class="math-block">
$$
\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla_x\log\varphi_t)\big)=\frac{\sigma_t^2}{2}\Delta p^\star_t\tag{2.82}
$$
</div>

观察这一方程可以看到，@@MI5c6e61626c615c6c6f675c7661727068695f74@@ 这一项以附加漂移的形式出现，它按势 @@MI5c7661727068695f74@@ 重新加权轨迹，同时也把密度 @@MI705e5c737461725f74@@ 与势 @@MI5c7661727068695f74@@ 耦合在一起。为解耦这一相互作用，我们可以把密度除以 @@MI5c7661727068695f74@@，得到变量替换 @@MI5c6861745c7661727068695f742878293d5c667261637b705e5c737461725f742878297d7b5c7661727068695f742878297d@@，使最优密度分解为：

<div class="math-block">
$$
\hat\varphi_t(x)=\frac{p^\star_t(x)}{\varphi_t(x)}\ \Longrightarrow\ p^\star_t(x)=\hat\varphi_t(x)\varphi_t(x)=\hat\varphi_t(x)e^{\psi_t(x)}\tag{2.83}
$$
</div>

这把动力学分离为前向与反向两部分。把 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@ 代入式 (FP Equation) 的每一项，我们得到：

(i) 时间导数变为：

<div class="math-block">
$$
\partial_t(\varphi_t\hat\varphi_t)=(\partial_t\varphi_t)\hat\varphi_t+\varphi_t(\partial_t\hat\varphi_t)\tag{2.84}
$$
</div>

再代入第一个 PDE 给出的表达式 @@MI5c667261637b5c7061727469616c5c7661727068697d7b5c7061727469616c20747d3d2d5c6c616e676c655c6e61626c615c7661727068695f742c665c72616e676c652d5c667261637b5c7369676d615f745e327d7b327d5c44656c74615c7661727068695f74@@，我们得到：

<div class="math-block">
$$
\partial_t p^\star_t=\Big(-\langle\nabla\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\Delta\varphi_t\Big)\hat\varphi_t+\varphi_t(\partial_t\hat\varphi_t)=-\hat\varphi_t\langle\nabla\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\hat\varphi_t\Delta\varphi_t+\varphi_t(\partial_t\hat\varphi_t)\tag{2.85}
$$
</div>

(ii) 漂移项变为：

<div class="math-block">
$$
\begin{aligned}\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla_x\log\varphi_t)\big)&=\nabla\cdot\big(\varphi_t\hat\varphi_t(f+\sigma_t^2\nabla_x\log\varphi_t)\big)=\nabla\cdot\Big(\varphi_t\hat\varphi_t\Big(f+\sigma_t^2\frac{\nabla_x\varphi_t}{\varphi_t}\Big)\Big)\\&=\nabla\cdot(\varphi_t\hat\varphi_t f)+\nabla\cdot\Big(\sigma_t^2(\varphi_t\hat\varphi_t)\frac{\nabla_x\varphi_t}{\varphi_t}\Big)\\&=\nabla\cdot(\varphi_t\hat\varphi_t f)+\sigma_t^2\nabla\cdot(\hat\varphi_t\nabla_x\varphi_t)\\&=\langle\nabla(\varphi_t\hat\varphi_t),f\rangle+(\varphi_t\hat\varphi_t)\nabla\cdot f+\sigma_t^2(\nabla\hat\varphi_t\cdot\nabla\varphi_t+\hat\varphi_t\Delta\varphi_t)\\&=\hat\varphi_t\langle\nabla\varphi_t,f\rangle+\varphi_t\langle\nabla\hat\varphi_t,f\rangle+(\varphi_t\hat\varphi_t)\nabla\cdot f+\sigma_t^2\nabla\hat\varphi_t\cdot\nabla\varphi_t+\sigma_t^2\hat\varphi_t\Delta\varphi_t\end{aligned}\tag{2.86}
$$
</div>

(iii) Laplacian 项变为：

<div class="math-block">
$$
\begin{aligned}\frac{\sigma_t^2}{2}\Delta p^\star_t&=\frac{\sigma_t^2}{2}\Delta(\varphi_t\hat\varphi_t)=\frac{\sigma_t^2}{2}\nabla\cdot(\hat\varphi_t\nabla\varphi_t+\varphi_t\nabla\hat\varphi_t)\\&=\frac{\sigma_t^2}{2}\big(\nabla\cdot(\hat\varphi_t\nabla\varphi_t)+\nabla\cdot(\varphi_t\nabla\hat\varphi_t)\big)=\frac{\sigma_t^2}{2}(\nabla\hat\varphi_t\cdot\nabla\varphi_t+\hat\varphi\Delta\varphi+\nabla\varphi_t\cdot\nabla\hat\varphi+\varphi_t\Delta\hat\varphi_t)\\&=\frac{\sigma_t^2}{2}(\hat\varphi_t\Delta\varphi_t+2\nabla\hat\varphi_t\cdot\nabla\varphi_t+\varphi_t\Delta\hat\varphi_t)=\frac{\sigma_t^2}{2}\hat\varphi_t\Delta\varphi_t+\sigma_t^2\nabla\hat\varphi_t\cdot\nabla\varphi_t+\frac{\sigma_t^2}{2}\varphi_t\Delta\hat\varphi_t\end{aligned}\tag{2.87}
$$
</div>

把各项合并并消去相同项，我们得到：

<div class="math-block">
$$
\begin{aligned}\partial_t p^\star_t+\nabla\cdot(p^\star_t\nabla\log\varphi_t)=&\ \frac{\sigma_t^2}{2}\Delta p^\star_t\\&\ \underbrace{-\hat\varphi_t\langle\nabla\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\hat\varphi_t\Delta\varphi_t+\varphi_t(\partial_t\hat\varphi_t)}_{(2.85)}\\&\ +\underbrace{\hat\varphi_t\langle\nabla\varphi_t,f\rangle+\varphi_t\langle\nabla\hat\varphi_t,f\rangle+(\varphi_t\hat\varphi_t)\nabla\cdot f+\sigma_t^2\nabla\hat\varphi_t\cdot\nabla\varphi_t+\sigma_t^2\hat\varphi_t\Delta\varphi_t}_{(2.86)}\\=&\ \underbrace{\frac{\sigma_t^2}{2}\hat\varphi_t\Delta\varphi_t+\sigma_t^2\nabla\hat\varphi_t\cdot\nabla\varphi_t+\frac{\sigma_t^2}{2}\varphi_t\Delta\hat\varphi_t}_{(2.87)}\end{aligned}
$$
</div>

<div class="math-block">
$$
\varphi_t(\partial_t\hat\varphi_t)+\varphi_t\langle\nabla\hat\varphi,f\rangle+(\varphi_t\hat\varphi_t)\nabla\cdot f=\frac{\sigma_t^2}{2}\varphi_t\Delta\hat\varphi_t
$$
</div>

<div class="math-block">
$$
\partial_t\hat\varphi_t+\langle\nabla\hat\varphi,f\rangle+\underbrace{\hat\varphi_t\nabla\cdot f}_{=\nabla\cdot(f\hat\varphi_t)}=\frac{\sigma_t^2}{2}\Delta\hat\varphi_t
$$
</div>

<div class="math-block">
$$
\partial_t\hat\varphi_t+\nabla\cdot(\hat\varphi_t f)=\frac{\sigma_t^2}{2}\Delta\hat\varphi_t\tag{2.88}
$$
</div>

它重新得到式 (Hopf-Cole PDEs) 中的第二个方程。现在，我们已经推导出 Hopf–Cole 变换 @@MI285c7073692c705e5c737461725f74295c6d617073746f285c7661727068695f742c5c6861745c7661727068695f7429@@，它们求解如下线性 PDE 方程组：

<div class="math-block">
$$
\begin{cases}\partial_t\varphi_t+\langle\nabla\varphi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\varphi_t\\[4pt]\partial_t\hat\varphi_t+\nabla\cdot(\hat\varphi_t f)=\dfrac{\sigma_t^2}{2}\Delta\hat\varphi_t\end{cases}\tag{Hopf-Cole PDEs}
$$
</div>

这组线性 PDE 唯一地定义了 Schrödinger 桥的最优控制–密度对 @@MI28755e5c737461722c705e5c737461725f7429@@：

<div class="math-block">
$$
u^\star(x,t)=\sigma_t\nabla\log\varphi_t(x),\qquad p^\star_t(x)=\varphi_t(x)\hat\varphi_t(x)\tag{Optimal Control-Density Pair}
$$
</div>

并给出边界约束 @@MI705e5c737461725f302878293d5c70695f302878293d5c7661727068695f302878295c6861745c7661727068695f30287829@@ 与 @@MI705e5c737461725f542878293d5c70695f542878293d5c7661727068695f542878295c6861745c7661727068695f54287829@@。□

给定这些最优性约束，我们可以导出显式定义前向与反向势函数的一组方程。

**推论 2.25**（前向–反向 Schrödinger 势）设 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 表示通过 Hopf–Cole 变换得到的 Schrödinger 势，它们定义式 (Dynamic OT Problem) 的解为：

<div class="math-block">
$$
p^\star_t(x)=\varphi_t(x)\hat\varphi_t(x),\qquad u^\star(x,t)=\sigma_t\nabla\log\varphi_t(x)\tag{2.89}
$$
</div>

则 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 可以表示为如下方程组的解，其中用到参考路径测度 @@MI51@@ 下的转移密度：

<div class="math-block">
$$
\begin{cases}\varphi_t(x)=\displaystyle\int_{\mathbb R^d}Q_{T|t}(y|x)\varphi_T(y)dy\\[8pt]\hat\varphi_t(x)=\displaystyle\int_{\mathbb R^d}Q_{t|0}(x|y)\hat\varphi_0(y)dy\end{cases}\qquad\text{s.t.}\quad\begin{cases}\pi_0(x)=\varphi_0(x)\hat\varphi_0(x)\\ \pi_T(x)=\varphi_T(x)\hat\varphi_T(x)\end{cases}\tag{Schrödinger Potentials}
$$
</div>

并受边界分解约束。

**证明。** 注意到定理 2.24 中导出的线性 PDE 系统，与推论 2.16 中定义的式 (Kolmogorov Backward Equation) 的形式一致。回顾该方程对某个函数 @@MI7228782c7429@@ 定义为：

<div class="math-block">
$$
\partial_t r(x,t)+\langle f(x,t),\nabla r(x,t)\rangle+\frac{\sigma_t^2}{2}\Delta r(x,t)=0,\qquad r(x,T)=\Phi(x)\tag{Kolmogorov Backward Equation}
$$
</div>

它接受式 (Feynman-Kac Representation)：

<div class="math-block">
$$
r(x,t):=\mathbb E_{X_{t:T}\sim Q}\big[\Phi(X_T)\mid X_t=x\big]\tag{Feynman-Kac Representation}
$$
</div>

前向势 @@MI5c7661727068695f74@@ 满足式 (Hopf-Cole PDEs) 中的第一个线性 PDE，该方程等价于与参考过程 @@MI51@@ 相伴的后向 Kolmogorov 方程，其中取 @@MI7228782c74293a3d5c7661727068695f74287829@@、@@MI5c5068692878293d5c7661727068695f54287829@@。因此，@@MI5c7661727068695f74@@ 可以写成 Feynman–Kac 表示：

<div class="math-block">
$$
\varphi_t(x)=\mathbb E_{X_{t:T}\sim Q}\big[\varphi_T(X_T)\mid X_t=x\big]\tag{2.90}
$$
</div>

等价地，由于给定 @@MI585f743d78@@ 时 @@MI585f54@@ 的条件密度由参考过程下的转移密度 @@MI515f7b547c747d285c63646f747c78293d5128585f543d5c63646f745c6d696420585f743d7829@@ 给出，我们可以把 Feynman–Kac 表示写成一个线性积分算子：

<div class="math-block">
$$
\varphi_t(x)=\int_{\mathbb R^d}Q_{T|t}(x_T|x)\varphi_T(x_T)dx_T\tag{Forward Potential}
$$
</div>

类似地，反向势 @@MI5c6861745c7661727068695f74@@ 满足式 (Hopf-Cole PDEs) 中的第二个线性 PDE，该方程等价于 @@MI7228782c74293a3d5c6861745c7661727068695f74287829@@、终端约束 @@MI5c5068692878293d5c6861745c7661727068695f30287829@@ 的后向 Kolmogorov 方程。因此，@@MI5c6861745c7661727068695f74@@ 可以写成 Feynman–Kac 表示：

<div class="math-block">
$$
\hat\varphi_t(x)=\mathbb E_{X_{0:t}\sim Q}\big[\hat\varphi_0(X_0)\mid X_t=x\big]=\int_{\mathbb R^d}Q_{t|0}(x|x_0)\hat\varphi_0(x_0)dx_0\tag{Backward Potential}
$$
</div>

它们正是式 (Schrödinger Potentials) 中定义的方程。□

这一结果表明：前向势 @@MI5c7661727068695f74@@ 从终端约束 @@MI5c70695f543d5c7661727068695f545c6861745c7661727068695f54@@ 出发反向传播，借助一个对 @@MI5c7661727068695f5428585f5429@@ 的期望分布取积分的线性积分算子；而反向势则从反转后的终端约束 @@MI5c70695f303d5c7661727068695f305c6861745c7661727068695f30@@ 出发，借助一个在反向时间上对 @@MI5c6861745c7661727068695f3028585f3029@@ 的期望分布取积分的线性积分算子向前传播。

回忆第 1.4 节关于静态 Schrödinger 桥问题的讨论，在那里我们把一对 SB 势 @@MI285c7661727068692c5c6861745c76617270686929@@ 定义为式 (Schrödinger System) 的解。关键在于，我们可以把通过 Hopf–Cole 变换得到的 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 解释为 Schrödinger 势的动态的、或连续时间的类比。在静态表述中，边缘分布 @@MI285c70695f302c5c70695f5429@@ 在参考核 @@MI4b28782c79293d655e7b2d6328782c79297d@@ 之下的最优耦合具有分解形式：

<div class="math-block">
$$
\pi^\star_{0,T}(x,y)=e^{\varphi(x)+\hat\varphi(y)-c(x,y)}=e^{\varphi(x)}K(x,y)e^{\hat\varphi(y)}\tag{Solution to Static SB}
$$
</div>

式 (Dynamic SB) 把这一结构从端点的耦合推广到随机过程的路径测度。在此设定下，时间依赖的势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 按上面导出的前向–反向线性 PDE 系统传播，而它们的乘积在每个时刻恢复最优边缘密度 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@。

如定理 1.10 所示，静态 Schrödinger 系统在相差一个加性常数的意义下存在唯一解。由于 KL 散度的严格凸性也保证动态 SB 问题的解 @@MI705e5c737461725f74@@ 唯一，乘积 @@MI5c7661727068695f745c6861745c7661727068695f74@@ 是唯一的，而单个势 @@MI5c7661727068695f74@@ 与 @@MI5c6861745c7661727068695f74@@ 则在相差一个乘性常数的意义下唯一，因为该常数不改变它们的乘积。

## 2.9 Schrödinger 桥作为熵正则化的动态最优传输

关于 Schrödinger 桥问题，最重要的视角之一是它与最优传输的紧密联系。在第 1 节中，我们通过对参考耦合做简单的重参数化，直接从熵正则化 OT 问题导出了静态 SB 问题。

在本节中，我们对第 2.1 节所定义的 OT 问题的 Benamou–Brenier（动态）表述建立类似的联系。我们将说明：通过重参数化受控 Fokker–Planck 方程中的控制漂移，随机动力学可以表达为一个确定性的连续性方程，即由速度场输运概率质量。在这一变换下，动态 SB 目标分解为一项与动态 OT 目标相符的动能输运能量，再加上由扩散诱导的熵正则化项。

**命题 2.26**（Schrödinger 桥的动态最优传输形式）考虑以式 (Controlled Fokker-Planck Equation) 中的边缘密度形式写出的动态 Schrödinger 桥问题：

<div class="math-block">
$$
\inf_{(u,p_t)}\left[\int_0^T\int_{\mathbb R^d}\frac12\|u(x,t)\|^2p_t(x)dxdt\right]\tag{Density Dynamic SB Objective}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}\partial_t p_t(x)=-\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)+\dfrac{\sigma_t^2}{2}\Delta p_t(x)\\ p_0=\pi_0,\quad p_T=\pi_T\end{cases}
$$
</div>

它强制边缘约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@ 以及 Fokker–Planck 方程约束。那么，通过重参数化 @@MI7628782c74293a3d7528782c74292b5c667261637b5c7369676d615f747d7b327d5c6e61626c615c6c6f6720705f74287829@@，动态 SB 问题取如下等价的动态最优传输问题形式：

<div class="math-block">
$$
\inf_v\ \mathbb E_{p_t}\int_0^T\left[\frac12\|v(x,t)\|^2+\frac{\sigma_t^2}{8}\|\nabla\log p_t(x)\|^2-\frac12\langle\nabla\log p_t(x),f(x,t)\rangle\right]dt\tag{Entropy-Regularized Dynamic OT}
$$
</div>

<div class="math-block">
$$
\begin{cases}\partial_t p_t(x)=-\nabla\cdot(p_t(f(x,t)+\sigma_t v(x,t)))\\ p_0=\pi_0,\quad p_T=\pi_T\end{cases}
$$
</div>

其中 @@MI5c7061727469616c5f7420705f743d2d5c6e61626c615c63646f7428705f7428665f742b5c7369676d615f7420762929@@ 是连续性方程约束。

**证明。** 在这个证明中，我们的目标是把 Fokker–Planck 约束中的随机项吸收进目标泛函，使带约束的目标呈式 (Continuity Equation) 的形式——它可以被解释为 Fokker–Planck 方程的一个特例（注记 2.13）。

**第 1 步：把 Fokker–Planck 方程改写为连续性方程。** 我们先重写 Fokker–Planck 方程，把 Laplacian 扩散项吸收进散度项，从而得到带新定义漂移场 @@MI7628782c7429@@ 的连续性方程：

<div class="math-block">
$$
\begin{aligned}\partial_t p_t(x)&=-\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)+\frac{\sigma_t^2}{2}\Delta p_t(x)\\&=-\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t u(x,t))\big)+\frac{\sigma_t^2}{2}\nabla\cdot(\nabla p_t(x))\\&=-\nabla\cdot\left(p_t(x)(f(x,t)+\sigma_t u(x,t))-\frac{\sigma_t^2}{2}\nabla p_t(x)\right)\\&=-\nabla\cdot\left(p_t(x)\left(f(x,t)+\sigma_t u(x,t)-\frac{\sigma_t^2}{2}\nabla\log p_t(x)\right)\right)\\&=-\nabla\cdot\Big(p_t(x)\Big(f(x,t)+\sigma_t\underbrace{\Big(u(x,t)-\frac{\sigma_t}{2}\nabla\log p_t(x)\Big)}_{=:v(x,t)}\Big)\Big)\\&=-\nabla\cdot\big(p_t(x)(f(x,t)+\sigma_t v(x,t))\big)\end{aligned}\tag{Continuity Equation}
$$
</div>

其中我们定义了一个满足连续性方程的新速度 @@MI7628782c74293a3d7528782c74292d5c667261637b5c7369676d615f747d7b327d5c6e61626c615c6c6f6720705f74287829@@。把它重新整理，可以用新速度 @@MI7628782c7429@@ 写出 @@MI7528782c7429@@：

<div class="math-block">
$$
v(x,t)=u(x,t)-\frac{\sigma_t}{2}\nabla\log p_t(x)\ \Longrightarrow\ u(x,t)=v(x,t)+\frac{\sigma_t}{2}\nabla\log p_t(x)\tag{2.91}
$$
</div>

把这一 @@MI7528782c7429@@ 的表达式 (2.91) 代入式 (Density Dynamic SB Objective) 的目标泛函，我们得到：

<div class="math-block">
$$
\begin{aligned}\int_0^T\int_{\mathbb R^d}\Big[\frac12\|u(x,t)\|^2\Big]p_t(x)dxdt&=\int_0^T\int_{\mathbb R^d}\Big[\frac12\Big\|v(x,t)+\frac{\sigma_t}{2}\nabla\log p_t(x)\Big\|^2\Big]p_t(x)dxdt\\&=\int_0^T\int_{\mathbb R^d}\left[\frac12\left(\|v(x,t)\|^2+2\Big\langle v(x,t),\frac{\sigma_t}{2}\nabla\log p_t(x)\Big\rangle+\frac{\sigma_t^2}{4}\|\nabla\log p_t(x)\|^2\right)\right]p_t(x)dxdt\\&=\int_0^T\int_{\mathbb R^d}\Big[\underbrace{\frac12\|v(x,t)\|^2}_{\text{动能}}+\underbrace{\frac{\sigma_t}{2}\langle v(x,t),\nabla\log p_t(x)\rangle}_{\text{交叉项}}+\underbrace{\frac{\sigma_t^2}{8}\|\nabla\log p_t(x)\|^2}_{\text{Fisher 信息}}\Big]p_t(x)dxdt\end{aligned}\tag{2.92}
$$
</div>

它是对应于式 (Continuity Equation) 的目标。由于动能 @@MI5c6672616331325c7c7628782c74295c7c5e32@@ 关于 @@MI76@@ 是凸的，我们希望把目标写成这样一种形式：被优化的漂移（即 @@MI76@@）只出现在动能项中。为此，我们将在下一步中重写依赖 @@MI76@@ 的交叉项。

**第 2 步：展开交叉项。** 观察式 (2.92)，交叉项同时依赖正在优化的两个变量 @@MI76@@ 与 @@MI705f74@@，这在实际中会带来困难。把交叉项单独拿出来，我们的目标是展开它，以消除这种交叉依赖：

<div class="math-block">
$$
\int_0^T\int_{\mathbb R^d}\frac{\sigma_t}{2}\langle v(x,t),\nabla\log p_t(x)\rangle p_t(x)dxdt\tag{Cross Term}
$$
</div>

直观上，我们可以把 @@MI5c6c616e676c6520762c5c6e61626c615c6c6f6720705f745c72616e676c6520705f743d765c63646f745c6e61626c6120705f74@@ 理解为度量速度场 @@MI76@@ 与密度梯度之间的对齐程度。换句话说，它回答的是：速度场是在把概率质量推向高密度区域，还是推离它们？这与熵有着直接联系，而熵度量的是概率密度的集中程度。令 @@MI4828705f74293d5c696e7420705f745c6c6f6720705f745c2c6478@@ 表示熵。由于目标是在时间 @@MI745c696e5b302c545d@@ 上对交叉项积分，我们考虑终端边缘分布之间的熵变：

<div class="math-block">
$$
\begin{aligned}H(p_T)-H(p_0)&=\int_0^T\partial_t H(p_t)dt\\&=\int_0^T\left(\partial_t\int_{\mathbb R^d}p_t\log p_t\,dx\right)dt\\&=\int_0^T\int_{\mathbb R^d}\big(\log p_t\,\partial_t p_t+p_t\,\partial_t\log p_t\big)dxdt\\&=\int_0^T\int_{\mathbb R^d}(1+\log p_t)\partial_t p_t\,dxdt\end{aligned}\tag{2.93}
$$
</div>

代入连续性方程约束 @@MI5c7061727469616c5f7420705f743d2d5c6e61626c615c63646f7428705f7428662b5c7369676d615f7420762929@@，我们有：

<div class="math-block">
$$
H(p_T)-H(p_0)=\int_0^T\int_{\mathbb R^d}(1+\log p_t)\big(-\nabla\cdot(p_t(f+\sigma_t v))\big)dxdt\tag{2.94}
$$
</div>

接着，应用散度的分部积分恒等式<sup>12</sup>，我们可以把式 (2.94) 改写为：

<div class="math-block">
$$
\begin{aligned}H(p_T)-H(p_0)&=\int_0^T\int_{\mathbb R^d}\big\langle\nabla\log p_t,\ p_t(f+\sigma_t v)\big\rangle dxdt\\&=\int_0^T\int_{\mathbb R^d}\big\langle\nabla\log p_t,\ (f+\sigma_t v)\big\rangle p_t\,dxdt\\&=\int_0^T\int_{\mathbb R^d}\langle\nabla\log p_t,f\rangle p_t\,dxdt+\int_0^T\int_{\mathbb R^d}\sigma_t\langle\nabla\log p_t,v\rangle p_t\,dxdt\\\Longrightarrow\quad&\int_0^T\int_{\mathbb R^d}\frac{\sigma_t}{2}\langle\nabla\log p_t,v\rangle p_t\,dxdt=\underbrace{\frac12\big(H(p_T)-H(p_0)\big)}_{\text{常数}}-\int_0^T\int_{\mathbb R^d}\frac12\langle\nabla\log p_t,f\rangle p_t\,dxdt\end{aligned}\tag{2.95}
$$
</div>

> 原注 12：它是指：对标量函数 @@MI5c706869@@ 与向量 @@MI5c7869@@，下式成立：@@MI5c696e745c706869282d5c6e61626c615c63646f745c78692964783d5c696e745c6c616e676c655c6e61626c615c7068692c5c78695c72616e676c65206478@@。

在式 (Density Dynamic SB Objective) 中，边缘分布 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@ 是固定的，因此熵差项 @@MI4828705f54292d4828705f3029@@ 是一个常数，可以在目标中丢弃。于是，把式 (2.94) 代入目标泛函，我们有：

<div class="math-block">
$$
\inf_{(p_t,v,g)}\int_0^T\int_{\mathbb R^d}\left[\frac12\|v(x,t)\|^2+\frac{\sigma_t^2}{8}\|\nabla\log p_t(x)\|^2-\frac12\langle\nabla\log p_t(x),f(x,t)\rangle\right]p_t(x)dxdt\tag{2.96}
$$
</div>

等价地，我们可以把式 (2.96) 写成与速度场 @@MI765f74@@ 对应的边缘密度 @@MI705f74@@ 上的期望，即：

<div class="math-block">
$$
\inf_v\ \mathbb E_{p_t}\int_0^T\left[\frac12\|v(x,t)\|^2+\frac{\sigma_t^2}{8}\|\nabla\log p_t(x)\|^2-\frac12\langle\nabla\log p_t(x),f(x,t)\rangle\right]dt\tag{2.97}
$$
</div>

<div class="math-block">
$$
\begin{cases}\partial_t p_t(x)=-\nabla\cdot(p_t(f(x,t)+\sigma_t v(x,t)))\\ p_0=\pi_0,\quad p_T=\pi_T\end{cases}\tag{2.98}
$$
</div>

这就完成了我们对动态 SB 问题的动态 OT 形式的推导。□

这一推导给出了含三个不同项的目标，它们同时捕捉了原 Fokker–Planck 约束中的输运项与扩散项。直观上，每一项可以这样解释：

(i) 动能项 @@MI5c6672616331325c7c7628782c74295c7c5e32@@ 度量沿速度场 @@MI7628782c7429@@ 输运概率质量的确定性代价。这一项正是式 (Dynamic OT Problem) 中出现的动能：在那里，最优速度最小化在边缘分布之间的确定性流上搬运质量所需的动能。

(ii) Fisher 信息项 @@MI5c667261637b5c7369676d615f745e327d7b347d5c7c5c6e61626c615c6c6f6720705f742878295c7c5e32@@ 度量边缘分布的锐度。平滑的分布对应较低的 Fisher 信息，而尖锐、集中的分布对应较高的 Fisher 信息。这一项来自 Fokker–Planck 方程中的扩散项，因为 SDE 中的扩散起平滑分布的作用。

(iii) 交叉项或漂移相互作用 @@MI5c6672616331325c6c616e676c655c6e61626c615c6c6f6720705f742878292c6628782c74295c72616e676c65@@ 度量参考漂移 @@MI6628782c7429@@ 与密度演化 @@MI5c6e61626c615c6c6f6720705f74@@ 之间的相互作用。这一项反映先验动力学如何通过顺应或逆反概率质量自然增加的方向来影响分布的演化。

这一结果表明，式 (Dynamic SB Problem) 问题可以显式地重写为式 (Dynamic OT Problem) 的熵正则化版本：对随机路径测度 @@MI505e75@@ 的优化，化归为对确定性密度流 @@MI705f74@@ 与速度场 @@MI7628782c7429@@ 的优化。在扩散趋于零的极限（@@MI5c7369676d615f745c746f30@@）下，来自 Fisher 信息与交叉项的熵正则化消失，该表述回到经典的式 (Dynamic OT Problem)。

## 2.10 第 2 节结语

在本章中，我们迈出了关键的一步：把 Schrödinger 桥（SB）问题的静态表述提升到连续时间路径测度的空间。从动态最优传输（OT）问题出发，我们说明：带二次代价函数的静态 OT 问题可以写成一个等价的动态形式——它旨在寻找最优的概率流，在连续时间区间上通过速度场把质量在指定边缘分布之间光滑地搬运，从而得到分布之间的直线概率流。鉴于大多数现实系统在分布之间并不沿直线演化，我们把熵正则化 OT 问题推广到了随机过程的空间：在那里，路径测度由确定性漂移与以 Brownian 运动形式出现的随机涨落共同决定，而熵正则化则以一个参考随机过程为基准进行。

为了理解动态 SB 问题，我们先介绍了路径测度与 Itô 过程的统领性理论：从 Itô 公式（描述随机过程上取值的函数的演化），到 Fokker–Planck 方程与 Feynman–Kac 方程（通过偏微分方程（PDE）刻画概率密度与函数如何在随机过程上演化）。和静态情形一样，我们在路径测度空间中引入了相对熵的概念，并借助 Girsanov 定理把它显式地表达为两个随机微分方程漂移之差。

在这一框架之上，我们分析了动态 SB 问题：把路径测度上的 KL 最小化，表述为控制漂移的动能最小化——它对应于把参考 SDE 引导到使其边缘分布匹配指定约束所需的最小扰动。我们利用 Lagrange 乘子推导动态 SB 问题的最优性条件，得到一对非线性 PDE，它们描述最优解 @@MI285c7073695f742c705e5c737461725f7429@@ 的前向与反向动力学。最后，我们引入 Hopf–Cole 变换作为用简单变量替换来线性化这些非线性 PDE 的方法，揭示了最优 SB 动力学可以分解为一对前向与反向势的乘积 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@，而这两个势求解一对线性 PDE。

虽然我们从最小化随机路径测度之间 KL 散度的视角分析了动态 SB 问题，它还可以有另一种解释，即一个最优控制问题：其目标是确定控制漂移，使把随机系统导向期望终端分布的期望未来代价最小。这正是随机最优控制（SOC）的思想——它运用 Bellman 最优性原理，把最优控制定义为从中间状态到 SDE 之下的所有可能终端状态的期望剩余代价（expected cost-to-go）的最小化者。在下一节中，我们将详细探讨这一视角：先介绍 SOC 理论及其性质，再把动态 SB 问题显式地重新表述为 SOC 问题。
