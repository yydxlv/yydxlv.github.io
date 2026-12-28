---
title: "薛定谔桥基础 第 5 章：Schrödinger 桥问题的变体"
date: 2026-12-29 10:05:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 5 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch4-building-schrodinger-bridges/)　·　[下一章](/2026/12/29/sb-ch6-generative-modeling/)

在之前的各节中，我们已经建立了经典静态与动态 Schrödinger 桥问题的基础理论和直觉，并展示了如何用各种技术从第一性原理出发推导随机桥。现在，我们可以来描述与新型生成式建模技术一同出现的各种 SB 问题变体——它们各自针对不同的设定与任务。

具体地，我们依次分析高斯 SB 问题（第 5.1 节）、广义 SB 问题（第 5.2 节）、多边缘 SB 问题（第 5.3 节）、非平衡 SB 问题（第 5.4 节）、分支 SB 问题（第 5.5 节），以及最后的分数 SB 问题（第 5.6 节）。对每一种问题变体，我们都会给出问题的直觉与形式化定义、必要的理论背景，以及有助于理解该问题及其最优解的相关证明与推导。

## 5.1 高斯 Schrödinger 桥问题

第 2 节定义的（动态 SB 问题）在一般情况下没有闭式解；但在边缘分布 @@MI5c70695f302c5c70695f54@@ 为高斯分布的特殊情形，即 @@MI5c70695f305c73696d5c6d61746863616c204e285c6d755f302c5c5369676d615f3029@@、@@MI5c70695f545c73696d5c6d61746863616c204e285c6d755f542c5c5369676d615f5429@@ 时，SB 的解可以闭式求出（Bunne et al., 2023）。动态 SB 问题的这一特殊情形称为高斯 Schrödinger 桥（SB）问题（Bunne et al., 2023; Mallasto et al., 2022）。在定义高斯 SB 问题之前，我们先定义熵正则 OT 问题的高斯形式（Bojilov et al., 2016; Janati et al., 2020; Mallasto et al., 2022），它对于我们随后推导高斯 SB 设定下的闭式解至关重要。

**引理 5.1**（静态熵正则高斯最优传输）设 @@MI5c70695f303d5c6d61746863616c204e285c6d755f302c5c5369676d615f3029@@ 与 @@MI5c70695f543d5c6d61746863616c204e285c6d755f542c5c5369676d615f5429@@ 是 @@MI5c6d617468626220525e64@@ 上的高斯概率测度，其中 @@MI5c6d755f302c5c6d755f545c696e5c6d617468626220525e64@@ 为均值向量，@@MI5c5369676d615f302c5c5369676d615f545c696e5c6d617468626220525e7b645c74696d657320647d@@ 为协方差矩阵。考虑熵正则最优传输问题

<div class="math-block">
$$
\min_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)}\int\|x_T-x_0\|^2\,d\pi(x_0,x_T)+2\sigma^2\,\mathrm{KL}\left(\pi_{0,T}\|\pi_0\otimes\pi_T\right)
\tag{5.1}
$$
</div>

其中 @@MI5c7369676d615c676530@@，@@MI5c5069285c70695f302c5c70695f5429@@ 表示边缘分布为 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 的耦合的集合。那么，唯一的最优耦合 @@MI5c70695e5c737461725f7b302c547d@@ 是高斯分布，并满足

<div class="math-block">
$$
\pi^\star_{0,T}\sim\mathcal N\left(\begin{bmatrix}\mu_0\\ \mu_T\end{bmatrix},\begin{bmatrix}\Sigma_0 & C_\sigma\\ C_\sigma^\top & \Sigma_T\end{bmatrix}\right)
\tag{5.2}
$$
</div>

其中

<div class="math-block">
$$
C_\sigma:=\frac12\left(\Sigma_0^{1/2}D_\sigma\Sigma_0^{-1/2}-\sigma^2 I_d\right),\qquad D_\sigma:=\left(4\Sigma_0^{1/2}\Sigma_T\Sigma_0^{1/2}+\sigma^4 I_d\right)^{1/2}
\tag{5.3}
$$
</div>

特别地，当 @@MI5c7369676d613d30@@ 时，该解退化为带二次传输代价的经典高斯最优传输耦合。

**直觉。** 我们省略完整证明@@MI5e7b31387d@@，只指出：在熵正则下于两个高斯分布之间做传输时，最优耦合仍然是高斯分布，并且完全由两个变量的相关方式刻画。由于边缘被固定为 @@MI5c70695f30@@ 与 @@MI5c70695f54@@，唯一的自由度就是交叉协方差 @@MI435f5c7369676d61@@，它决定了样本之间如何配对。目标函数平衡两种相互竞争的效应：二次代价 @@MI5c7c785f542d785f305c7c5e32@@ 鼓励配对 @@MI28785f302c785f5429@@ 尽量接近，而熵正则项 @@MI5c6d617468726d7b4b4c7d285c70695f7b302c547d5c7c5c70695f305c6f74696d65735c70695f5429@@ 惩罚偏离独立性的程度，把耦合推向 @@MI785f30@@ 与 @@MI785f54@@ 不相关的乘积测度。因此，最优交叉协方差 @@MI435f5c7369676d61@@ 可以解释为这两个目标之间的最优权衡。

@@MI5e7b31387d@@ 证明见 Janati et al. (2020)。

有了这一结果，我们就可以定义高斯 Schrödinger 桥（SB）问题并推导它的闭式解。

**定义 5.2**（高斯 Schrödinger 桥问题）设 @@MI5c70695f303d5c6d61746863616c204e285c6d752c5c5369676d6129@@ 与 @@MI5c70695f543d5c6d61746863616c204e285c6d75272c5c5369676d612729@@ 是 @@MI5c6d617468626220525e64@@ 上的高斯概率测度，其中 @@MI5c6d752c5c6d75275c696e5c6d617468626220525e64@@ 为均值向量，@@MI5c5369676d612c5c5369676d61275c696e5c6d617468626220525e7b645c74696d657320647d@@ 为协方差矩阵，并设 @@MI51@@ 为参考路径测度。高斯 Schrödinger 桥寻求与高斯边缘相匹配、同时最小化关于 @@MI51@@ 的相对熵的路径测度：

<div class="math-block">
$$
P^\star=\arg\min_{P\in\mathcal P(C([0,T];\mathbb R^d))}\left\{\mathrm{KL}(P\|Q):\ \pi_0=\mathcal N(\mu,\Sigma),\ \pi_T=\mathcal N(\mu',\Sigma')\right\}
\tag{Gaussian SB Problem}
$$
</div>

它也可以写成（熵正则动态 OT）@@MI5e7b617d@@ 的形式：

<div class="math-block">
$$
\inf_{(p_t,v)}\int_0^T\mathbb E_{p_t}\left[\frac12\|v(x,t)\|^2+\frac{\sigma_t^4}{8}\|\nabla\log p_t(x)\|^2\right]dt\quad\text{s.t.}\quad\begin{cases}\partial_t p_t=-\nabla\cdot(p_tv)\\ p_0=\mathcal N(\mu,\Sigma),\\ p_T=\mathcal N(\mu',\Sigma')\end{cases}
\tag{5.4}
$$
</div>

其中我们取 @@MI665c65717569762030@@。

@@MI5e7b617d@@ 为了与 (Bunne et al., 2023) 的记号对齐，我们记的是不做 @@MI5c7369676d615f74@@ 缩放的完整漂移 @@MI665f4e28782c7429@@，因此 Fisher 信息项中多出一个 @@MI5c7369676d615f745e322f34@@ 的因子。

为了得到这个问题的一个可处理的刻画，我们利用高斯测度的特殊结构——高斯测度由均值和协方差唯一确定。当插值过程中间态始终保持高斯时，过程的演化完全由均值 @@MI5c6d755f745c696e5c6d617468626220525e64@@ 和协方差 @@MI5c5369676d615f745c696e5c6d617468626220525e7b645c74696d657320647d@@ 的轨迹刻画。在这一设定下，高斯 Schrödinger 桥可以解释为：当协方差矩阵沿着对称正定矩阵流形 @@MI5c5369676d615c696e5c6d617468626220535e645f7b2b2b7d@@ 运动时，最小化其变化所需的能量。该流形的切空间是对称矩阵构成的空间：

<div class="math-block">
$$
T_\Sigma\mathbb S^d_{++}:=\{U\in\mathbb R^{d\times d}:U^\top=U\}
\tag{5.5}
$$
</div>

支配高斯协方差之间最优传输的自然几何称为 Bures–Wasserstein 流形（Bhatia et al., 2019; Takatsu, 2010）。这一黎曼流形定义了协方差矩阵空间中由高斯分布之间的 Wasserstein 距离所诱导的度量结构，它刻画了协方差之间传输的最优性。该流形的几何可以用 Lyapunov 算子来描述，我们在下面给出它的定义。

**定义 5.3**（Lyapunov 算子与 Bures–Wasserstein 流形）给定协方差矩阵 @@MI5c5369676d615c696e5c6d617468626220535e645f7b2b2b7d@@ 与切矩阵 @@MI555c696e20545f5c5369676d615c6d617468626220535e645f7b2b2b7d@@，Lyapunov 算子 @@MI5c6d61746863616c204c5f5c5369676d615b555d3a545f5c5369676d615c6d617468626220535e645f7b2b2b7d5c746f5c6d617468626220535e645f7b2b2b7d@@ 是返回满足下式的唯一对称矩阵 @@MI41@@ 的算子：

<div class="math-block">
$$
\Sigma A+A\Sigma=U
\tag{5.6}
$$
</div>

由此得到 Bures–Wasserstein 流形的黎曼度量：

<div class="math-block">
$$
\langle U,V\rangle_\Sigma:=\frac12\operatorname{Tr}\left(\mathcal L_\Sigma[U]\,V\right),\qquad U,V\in T_\Sigma\mathbb S^d_{++}
\tag{5.7}
$$
</div>

其中 @@MI552c565c696e20545f5c5369676d615c6d617468626220535e645f7b2b2b7d@@ 是协方差矩阵切空间中的两个切向量。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_9.webp" alt="图 9" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 9</span>高斯 Schrödinger 桥问题。初始高斯分布 @@MI5c70695f303d5c6d61746863616c204e285c6d752c5c5369676d6129@@ 与终端高斯分布 @@MI5c70695f543d5c6d61746863616c204e285c6d75272c5c5369676d612729@@ 之间的高斯 SB 归结为协方差矩阵的 Bures–Wasserstein 流形上的一个作用量最小化问题：协方差轨迹 @@MI285c5369676d615f74295f7b745c696e5b302c545d7d@@ 在描述协方差变化速率的动能项与由参考过程扩散所诱导的势能项之间取得平衡。</figcaption>
</figure>

利用 Lyapunov 算子，（高斯 SB 问题）可以被重新表述为协方差矩阵的 Bures–Wasserstein 流形上的作用量最小化问题。这一几何表述揭示出：最优协方差轨迹沿着一条使「动能泛函加上一个扩散修正项」最小的曲线演化。

**命题 5.4**（高斯 Schrödinger 桥问题作为作用量最小化（(Bunne et al., 2023) 的定理 2））当 @@MI51@@ 取为纯 Brownian 运动 @@MI513a64585f743d5c7369676d615f742064425f74@@ 时，（高斯 SB 问题）的解等价于 Bures–Wasserstein 流形上作用量最小化问题的解，后者定义为：

<div class="math-block">
$$
\inf_{(\Sigma_t)_{t\in[0,T]}}\int_0^T\left[\frac12\|\dot\Sigma_t\|^2_{\Sigma_t}+U_\sigma(\Sigma_t)\right]dt\quad\text{s.t.}\quad\begin{cases}\Sigma_0=\Sigma\\ \Sigma_T=\Sigma'\end{cases}
\tag{5.8}
$$
</div>

其中 @@MI555f5c7369676d61285c5369676d615f74293a3d5c64667261637b5c7369676d615f745e347d7b387d5c6f70657261746f726e616d657b54727d5c6c656674285c5369676d615f745e7b2d317d5c726967687429@@ 是刻画扩散项熵贡献的势能，而 @@MI5c7c5c646f745c5369676d615f745c7c5e325f7b5c5369676d615f747d3d5c6c616e676c655c646f745c5369676d615f742c5c646f745c5369676d615f745c72616e676c655f5c5369676d61@@ 是 (5.7) 中定义的黎曼度量。此外，该解满足 Bures–Wasserstein 几何下的 Euler–Lagrange 方程：

<div class="math-block">
$$
\begin{cases}
\nabla_{\dot\Sigma_t}\dot\Sigma_t=-\operatorname{grad}\left(-\dfrac{\sigma_t^4}{8}\operatorname{Tr}\Sigma_t^{-1}\right)\\
\Sigma_0=\Sigma,\quad\Sigma_T=\Sigma'
\end{cases}
\tag{Euler-Lagrange Equation}
$$
</div>

其中 @@MI5c6e61626c615f7b5c646f745c5369676d615f747d5c646f745c5369676d615f74@@ 是由 Bures–Wasserstein 几何中的黎曼梯度所定义的加速度。
**证明梗概。** 我们并不严谨地证明所有需要的引理，而是分三步拆解这个证明的关键组成部分@@MI5e7b31397d@@。

**第 1 步：定义 Lyapunov 算子。** 该证明的一个关键部分是：沿曲线 @@MI5c5369676d615f74@@ 的协方差矩阵速度所对应的 Lyapunov 算子 @@MI5c6d61746863616c204c5f7b5c5369676d615f747d5b5c646f745c5369676d615f745d@@ 具有如下形式：

<div class="math-block">
$$
\mathcal L_{\Sigma_t}[\dot\Sigma_t]=\tilde S_t^\top\Sigma_t^{-1}
\tag{5.9}
$$
</div>

其中 @@MI5c74696c646520535f745c696e5c6d617468626220525e7b645c74696d657320647d@@ 可以解释为传输高斯分布的线性速度场，定义为：

<div class="math-block">
$$
\tilde S_t:=t\Sigma'+(T-t)C_\sigma-(T-t)\Sigma-tC_\sigma^\top+\sigma_t^2(T-2t)I_d
\tag{5.10}
$$
</div>

回顾定义 5.3：Lyapunov 算子 @@MI5c6d61746863616c204c5f7b5c5369676d615f747d5b5c646f745c5369676d615f745d@@ 是满足 @@MI5c5369676d615f74412b415c5369676d615f743d5c646f745c5369676d615f74@@ 的对称矩阵 @@MI41@@，它定义了黎曼度量 @@MI5c7c5c646f745c5369676d615f745c7c5e325f7b5c5369676d615f747d3d5c6f70657261746f726e616d657b54727d28415c5369676d615f744129@@。因此，作用量泛函中的动能项可以写为：

<div class="math-block">
$$
\frac12\|\dot\Sigma_t\|^2_{\Sigma_t}=\frac12\operatorname{Tr}\left(\mathcal L_{\Sigma_t}[\dot\Sigma_t]\,\Sigma_t\,\mathcal L_{\Sigma_t}[\dot\Sigma_t]\right)=\frac12\operatorname{Tr}\left(\tilde S_t^\top\underbrace{\Sigma_t^{-1}\Sigma_t}_{I}\Sigma_t^{-1}\tilde S_t\right)=\frac12\operatorname{Tr}\left(\tilde S_t^\top\Sigma_t^{-1}\tilde S_t\right)
\tag{5.11}
$$
</div>

把动能的这个表达式代入 (5.8) 中作用量泛函的被积函数，得到：

<div class="math-block">
$$
\frac12\|\dot\Sigma_t\|^2_{\Sigma_t}+U_\sigma(\Sigma_t)=\frac12\operatorname{Tr}\left(\tilde S_t^\top\Sigma_t^{-1}\tilde S_t\right)+\frac{\sigma_t^4}{8}\operatorname{Tr}\left(\Sigma_t^{-1}\right)=\operatorname{Tr}\left(\frac12\tilde S_t^\top\Sigma_t^{-1}\tilde S_t+\frac{\sigma_t^4}{8}\Sigma_t^{-1}\right)
\tag{5.12}
$$
</div>

由此得到了一个完全用矩阵 @@MI5c74696c646520535f74@@ 与逆协方差 @@MI5c5369676d615f745e7b2d317d@@ 表示的作用量泛函表达式。

**第 2 步：利用连续性方程推导最优速度。** 为完成证明，我们希望说明 (5.8) 中的作用量最小化问题与取 @@MI513a3d5c7369676d615f7442@@ 的（高斯 SB 问题）等价。为此，我们考虑（高斯 SB 问题）的零均值边缘这一特殊形式@@MI5e7b32307d@@：

<div class="math-block">
$$
\inf_{(p_t,v)}\int_0^T\mathbb E_{p_t}\left[\frac12\|v(x,t)\|^2+\frac{\sigma^4}{8}\|\nabla\log p_t(x)\|^2\right]dt\quad\text{s.t.}\quad\begin{cases}\partial_t p_t=-\nabla\cdot(p_tv)\\ p_0=\mathcal N(0,\Sigma),\\ p_T=\mathcal N(0,\Sigma')\end{cases}
\tag{5.13}
$$
</div>

于是，其解给出一个高斯密度 @@MI705f742878293d5c6d61746863616c204e28302c5c5369676d615f7429@@，它零均值、协方差 @@MI5c5369676d615f74@@ 定义为：

<div class="math-block">
$$
p_t(x)=(2\pi)^{-d/2}(\det\Sigma_t)^{-1/2}\exp\left(-\frac12x^\top\Sigma_t^{-1}x\right)
\tag{5.14}
$$
</div>

为推导最优速度 @@MI76@@ 的形式，我们可以把连续性约束的两边分别展开：

<div class="math-block">
$$
\underbrace{\partial_t p_t}_{(\star)}=-\underbrace{\nabla\cdot(p_tv)}_{(\diamond)}
\tag{5.15}
$$
</div>

对 @@MI285c7374617229@@，我们利用 Jacobi 公式@@MI5e7b32317d@@ 对 @@MI705f74287829@@ 的高斯形式做时间求导，得到：

<div class="math-block">
$$
\partial_t p_t(x)=p_t(x)\left(\frac12x^\top\Sigma_t^{-1}\dot\Sigma_t\Sigma_t^{-1}x-\frac12\operatorname{Tr}(\Sigma_t^{-1}\dot\Sigma_t)\right)\qquad(\star)
$$
</div>

@@MI5e7b31397d@@ 严格证明见 (Bunne et al., 2023) 附录 B.2。

@@MI5e7b32307d@@ 由于均值沿两个终端边缘之间的直线插值演化，我们把注意力集中在协方差动力学上。

@@MI5e7b32317d@@ 它表明对任意矩阵值函数 @@MI415f743a5c6d617468626220525f7b5c6765307d5c746f5c6d617468626220525e7b645c74696d657320647d@@，其行列式的时间导数等于 @@MI5c64667261637b647d7b64747d5c64657428415f74293d5c64657428415f74295c63646f745c6f70657261746f726e616d657b54727d28415f745e7b2d317d295c63646f745c64667261637b647d7b64747d415f74@@。

对 @@MI285c6469616d6f6e6429@@，我们利用散度的链式法则以及对数密度的梯度 @@MI5c6e61626c615c6c6f6720705f742878293d2d5c5369676d615f745e7b2d317d78@@，得到：

<div class="math-block">
$$
\nabla\cdot(p_tv)=\langle\nabla p_t,v\rangle+p_t(\nabla\cdot v)=\langle p_t\nabla\log p_t,v\rangle+p_t(\nabla\cdot v)=\langle p_t(-\Sigma_t^{-1}x),v\rangle+p_t(\nabla\cdot v)=p_t\left(\langle-\Sigma_t^{-1}x,v\rangle+\nabla\cdot v\right)\qquad(\diamond)
$$
</div>

把 @@MI285c7374617229@@ 与 @@MI285c6469616d6f6e6429@@ 代回 (5.15)，得到：

<div class="math-block">
$$
p_t(x)\left(\frac12x^\top\Sigma_t^{-1}\dot\Sigma_t\Sigma_t^{-1}x-\frac12\operatorname{Tr}(\Sigma_t^{-1}\dot\Sigma_t)\right)=p_t(x)\left(\langle\Sigma_t^{-1}x,v(x,t)\rangle-\nabla\cdot v(x,t)\right)
$$
</div>

<div class="math-block">
$$
\Longrightarrow\quad\begin{cases}\nabla\cdot v(x,t)=\dfrac12\operatorname{Tr}(\Sigma_t^{-1}\dot\Sigma_t)\\[4pt] \langle\Sigma_t^{-1}x,v(x,t)\rangle=\dfrac12\langle\Sigma_t^{-1}x,\dot\Sigma_t\Sigma_t^{-1}x\rangle\end{cases}
\tag{5.16}
$$
</div>

这意味着最优速度场关于 @@MI78@@ 必须是线性的，具有如下形式：

<div class="math-block">
$$
v(x,t)=\tilde S_t\Sigma_t^{-1}x
\tag{5.17}
$$
</div>

**第 3 步：证明作用量最小化与高斯 SB 问题的等价性。** 利用 (5.17) 中速度场的线性形式，目标 (5.13) 中出现的期望现在可以显式计算：

<div class="math-block">
$$
\underbrace{\frac12\mathbb E\left[\|v(x,t)\|^2\right]}_{(\star)}+\underbrace{\frac{\sigma^4}{8}\mathbb E\left[\|\nabla\log p_t(x)\|^2\right]}_{(\diamond)}
\tag{5.18}
$$
</div>

由于 @@MI785c73696d5c6d61746863616c204e28302c5c5369676d615f7429@@，有 @@MI5c6d617468626220455b78785e5c746f705d3d5c5369676d615f74@@。利用这一点以及 (5.17) 中的速度场，动能项可以写为：

<div class="math-block">
$$
\mathbb E\left[\|v(x,t)\|^2\right]=\mathbb E\left[\operatorname{Tr}\left(\tilde S_t^\top\Sigma_t^{-1}xx^\top\Sigma_t^{-1}\tilde S_t\right)\right]=\operatorname{Tr}\left(\tilde S_t^\top\Sigma_t^{-1}\underbrace{\mathbb E[xx^\top]}_{\Sigma_t}\Sigma_t^{-1}\tilde S_t\right)=\operatorname{Tr}\left(\tilde S_t^\top\underbrace{\Sigma_t^{-1}\Sigma_t}_{=I}\Sigma_t^{-1}\tilde S_t\right)=\operatorname{Tr}\left(\tilde S_t^\top\Sigma_t^{-1}\tilde S_t\right)
\tag{5.19}
$$
</div>

同样地，利用 @@MI5c6e61626c615c6c6f6720705f742878293d2d5c5369676d615f745e7b2d317d78@@ 以及 @@MI5c6d617468626220455b78785e5c746f705d3d5c5369676d615f745c52696768746172726f775c6d617468626220455b785e5c746f702041785d3d5c6f70657261746f726e616d657b54727d28415c5369676d615f7429@@，score 项化为：

<div class="math-block">
$$
\mathbb E\left[\|\nabla\log p_t(x)\|^2\right]=\mathbb E\left[\|x^\top\Sigma_t^{-2}x\|^2\right]=\operatorname{Tr}(\Sigma_t^{-2}\Sigma_t)=\operatorname{Tr}(\Sigma_t^{-1})
\tag{5.20}
$$
</div>

把 @@MI285c7374617229@@ 与 @@MI285c6469616d6f6e6429@@ 代回 (5.18)，得到：

<div class="math-block">
$$
\underbrace{\frac12\operatorname{Tr}\left(\tilde S_t^\top\Sigma_t^{-1}\tilde S_t\right)}_{(\star)}+\underbrace{\frac{\sigma^4}{8}\operatorname{Tr}(\Sigma_t^{-1})}_{(\diamond)}=\operatorname{Tr}\left(\frac12\tilde S_t^\top\Sigma_t^{-1}\tilde S_t+\frac{\sigma_t^4}{8}\Sigma_t^{-1}\right)
\tag{5.21}
$$
</div>

它与 (5.12) 中导出的作用量函数形式完全一致，于是我们已经证明：求解该作用量最小化问题与求解（高斯 SB 问题）是等价的。@@MI5c737175617265@@

这一结果表明：无限维的高斯 SB 问题降维成了完全定义在协方差矩阵轨迹上的有限维作用量泛函。直观地说，我们已经证明协方差的最优演化是流形 @@MI5c6d617468626220535e645f7b2b2b7d@@ 上的一条曲线，其中第一项度量协方差传输在 Bures–Wasserstein 几何下的动能，第二项则是由扩散项诱导的势能。因此，Schrödinger 桥对应于「在匹配端点协方差 @@MI5c5369676d615f303d5c5369676d61@@、@@MI5c5369676d615f543d5c5369676d6127@@ 的同时使该作用量最小」的那条曲线。接下来，我们说明这两个问题的解都给出一个闭式解，并且它可以被显式地写成 SDE。
**定理 5.5**（高斯 SB 问题的闭式解（Bunne et al. (2023) 的定理 3））设线性参考测度 @@MI51@@ 由 SDE @@MI64585f745e513d28635f74585f742b5c616c7068615f742964742b5c7369676d615f742064425f74@@ 定义，则高斯 SB 问题 @@MI505e5c73746172@@ 的解本身是一个高斯 Markov 随机过程 @@MI585f7b303a547d@@，其中间边缘为高斯分布 @@MI705f743d5c6d61746863616c204e285c6d755f742c5c5369676d615f7429@@，其均值和协方差由下式定义：

<div class="math-block">
$$
\begin{cases}
\mu^\star_t=\bar r_t\mu_0+r_t\mu_T+\zeta(t)-r_t\zeta(T)\\[2pt]
\Sigma^\star_t=\bar r_t^2\Sigma_0+r_t^2\Sigma_T+r_t\bar r_t(C_{\sigma^\star}+C_{\sigma^\star}^\top)+\kappa(t,t)(1-\rho_t)I
\end{cases}
\tag{5.22}
$$
</div>

其中

<div class="math-block">
$$
\begin{aligned}
r_t&:=\frac{\kappa(t,T)}{\kappa(T,T)},& \bar r_t&:=\tau_t-r_t\tau_T,& \sigma^\star&:=\sqrt{\tau_T^{-1}\kappa(T,T)},\\
\zeta(t)&:=\tau_t\int_0^t\tau_s^{-1}\alpha_s\,ds,& \rho_t&:=\frac{\int_0^t\tau_s^{-2}\sigma_s^2\,ds}{\int_0^T\tau_s^{-2}\sigma_s^2\,ds}&&
\end{aligned}
$$
</div>

@@MI585f74@@ 的时间演化服从如下闭式 SDE：

<div class="math-block">
$$
dX_t=f_N(X_t,t)dt+\sigma_t dB_t,
$$
</div>

其中

<div class="math-block">
$$
\begin{cases}
f_N(x,t):=S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\\
P_t:=\dot r_t(r_t\Sigma_T+\bar r_t C_{\sigma^\star})\\
Q_t:=-\dot{\bar r}_t(\bar r_t\Sigma_0+r_tC_{\sigma^\star})\\
S_t:=P_t-Q_t^\top+\left(c_t\kappa(t,t)(1-\rho_t)-\sigma_t^2\rho_t\right)I
\end{cases}
\tag{5.23}
$$
</div>

且矩阵 @@MI535f745e5c746f705c5369676d615f745e7b2d317d@@ 是对称的。

**证明。** 沿用 Bunne et al. (2023) 的做法，我们把证明拆成若干步。

**第 1 步：求解静态高斯 SB 问题。** 首先，我们求解静态高斯 SB，它定义为如下最小化问题：

<div class="math-block">
$$
\min_{P_{0,T}}\left\{\mathrm{KL}(P_{0,T}\|Q_{0,T}):\ p_0=\mathcal N(\mu_0,\Sigma_0),\ p_T=\mathcal N(\mu_T,\Sigma_T)\right\}
\tag{5.24}
$$
</div>

其中 @@MI515f7b302c547d@@ 是参考高斯过程的端点律。根据形如 @@MI64585f743d28635f74585f742b5c616c7068615f742964742b5c7369676d615f742064425f74@@ 的线性 SDE 的定义，中间状态 @@MI585f74@@ 可以写为（Platen et al., 2010）：

<div class="math-block">
$$
X_t=\tau_t\left(X_0+\int_0^t\tau_s^{-1}\alpha_s\,ds+\int_0^t\tau_s^{-1}\sigma_s\,dB_s\right),\qquad\tau_t:=\exp\left(\int_0^tc_s\,ds\right)
\tag{5.25}
$$
</div>

以初始状态 @@MI585f305c73696d5c6d61746863616c204e285c6d755f302c5c5369676d615f3029@@ 为条件，@@MI585f74@@ 的均值和协方差具有如下形式：

<div class="math-block">
$$
\eta(t):=\mathbb E[X_t|X_0]=\tau_t\left(X_0+\int_0^t\tau_s^{-1}\alpha_s\,ds\right)
\tag{5.26}
$$
</div>

<div class="math-block">
$$
\kappa(t,t'):=\mathbb E\left[(X_t-\eta(t))(X_t-\eta(t'))^\top\,\middle|\,X_0\right]=\left(\tau_t\tau_{t'}\int_0^t\tau_s^{-2}\sigma_s^2\,ds\right)I
\tag{5.27}
$$
</div>

因此，在线性高斯测度 @@MI51@@ 下，对 @@MI28585f302c585f5429@@ 的概率是一个高斯分布，定义为：

<div class="math-block">
$$
\begin{aligned}
Q(X_T=x_T|X_0=x_0)&=\mathcal N(\eta(T),\kappa(T,T)I)\\
&=(2\pi)^{-d/2}\det(\kappa(T,T)I)^{-1/2}\exp\left(-\frac12(x_T-\eta(T))(\kappa(T,T)I)^{-1}(x_T-\eta(T))\right)\\
&=(2\pi)^{-d/2}\det(\kappa(T,T)I)^{-1/2}\exp\left(-\frac{1}{2\kappa(T,T)}\|x_T-\tau_Tx_0-\zeta(T)\|^2\right)
\end{aligned}
\tag{5.28}
$$
</div>

其中第三个等号来自取 @@MI5c6574612854293a3d5c7461755f54785f302b5c7461755f545c696e745f305e545c7461755f735e7b2d317d5c616c7068615f735c2c64733d5c7461755f54785f302b5c7a657461285429@@，以及协方差 @@MI5c6b6170706128542c542949@@ 是各向同性这一事实。现在，我们可以展开 KL 散度，并把 (5.28) 代入 @@MI515f7b302c547d@@ 得到：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(P_{0,T}\|Q_{0,T})&=\int_{\mathbb R^d\times\mathbb R^d}\log\frac{dP_{0,T}}{dQ_{0,T}}\,dP_{0,T}=\int_{\mathbb R^d\times\mathbb R^d}(\log dP_{0,T})\,dP_{0,T}-\int_{\mathbb R^d\times\mathbb R^d}(\log dQ_{0,T})\,dP_{0,T}\\
&=\int_{\mathbb R^d\times\mathbb R^d}(\log dP_{0,T})\,dP_{0,T}-\int_{\mathbb R^d\times\mathbb R^d}\log\left((2\pi)^{-d/2}\det(\kappa(T,T)I)^{-1/2}\exp\left(-\frac{1}{2\kappa(T,T)}\|x_T-\tau_Tx_0-\zeta(T)\|^2\right)\right)dP_{0,T}(x_0,x_T)\\
&=\int_{\mathbb R^d\times\mathbb R^d}(\log dP_{0,T})\,dP_{0,T}-\int_{\mathbb R^d\times\mathbb R^d}\left(-\frac d2\log(2\pi)-\frac12\det(\kappa(T,T)I)-\frac{1}{2\kappa(T,T)}\|x_T-\tau_Tx_0-\zeta(T)\|^2\right)dP_{0,T}(x_0,x_T)\\
&=\int_{\mathbb R^d\times\mathbb R^d}(\log dP_{0,T})\,dP_{0,T}+\underbrace{\frac d2\log(2\pi)+\frac12\det(\kappa(T,T)I)}_{\text{关于 }P_{0,T}\text{ 为常数}}+\frac{1}{2\kappa(T,T)}\int_{\mathbb R^d\times\mathbb R^d}\|x_T-\tau_Tx_0-\zeta(T)\|^2\,dP_{0,T}(x_0,x_T)\\
&=\int_{\mathbb R^d\times\mathbb R^d}(\log dP_{0,T})\,dP_{0,T}+\frac{1}{2\kappa(T,T)}\int_{\mathbb R^d\times\mathbb R^d}\|x_T-\tau_Tx_0-\zeta(T)\|^2\,dP_{0,T}(x_0,x_T)+\text{const.}
\end{aligned}
\tag{5.29}
$$
</div>

现在，我们希望化简这个目标：不再在 @@MI505f7b302c547d@@ 下把 @@MI585f54@@ 与 @@MI5c7461755f54585f302b5c7a657461285429@@ 匹配（此时 @@MI585f302c585f54@@ 分别采样自两个互不相交的边缘），而是把「变换到时刻 @@MI54@@ 的初始边缘」直接与「时刻 @@MI54@@ 的目标边缘」匹配。具体地，我们通过变量替换定义一个变换后的边缘 @@MI5c74696c646520505f30@@：

<div class="math-block">
$$
\tilde X_0=\tau_TX_0+\zeta(T)\sim\mathcal N(\tilde\mu_0,\tilde\Sigma_0)\quad\text{s.t.}\quad\begin{cases}\tilde\mu_0=\tau_T\mu_0+\zeta(T)\\ \tilde\Sigma_0=\tau_T^2\Sigma_0\end{cases}
\tag{5.30}
$$
</div>

它给出边缘为 @@MI5c74696c646520585f305c73696d5c6d61746863616c204e285c74696c64655c6d755f302c5c74696c64655c5369676d615f3029@@ 和 @@MI585f545c73696d5c6d61746863616c204e285c6d755f542c5c5369676d615f5429@@ 的联合分布 @@MI5c74696c646520505f7b302c547d@@。由于该变量替换是可逆的、映射 @@MI505f7b302c547d5c6d617073746f5c74696c646520505f7b302c547d@@ 是双射，在 @@MI505f7b302c547d@@ 上优化 (5.29) 等价于在 @@MI5c74696c646520505f7b302c547d@@ 上优化。
在 @@MI5c74696c646520505f7b302c547d@@ 下，二次代价变为 @@MI5c7c785f542d5c7461755f54785f302d5c7a6574612854295c7c5e323d5c7c785f542d5c74696c646520785f305c7c5e32@@，熵项 @@MI285c6c6f672064505f7b302c547d295c2c64505f7b302c547d@@ 则被平移了一个与 @@MI505f7b302c547d@@ 无关的常数，从而得到 KL 散度：

<div class="math-block">
$$
\mathrm{KL}(\tilde P_{0,T}\|Q_{0,T})=\int_{\mathbb R^d\times\mathbb R^d}(\log d\tilde P_{0,T})\,d\tilde P_{0,T}+\frac{1}{2\kappa(T,T)}\int_{\mathbb R^d\times\mathbb R^d}\|x_T-\tilde x_0\|^2\,d\tilde P_{0,T}(x_0,x_T)+C
\tag{5.31}
$$
</div>

其中 @@MI43@@ 是某个常数。由于把目标乘以常数 @@MI5c6b6170706128542c54293e30@@ 不改变极小元，该优化问题就归约为一个标准的熵正则 OT 问题，定义为：

<div class="math-block">
$$
\min_{P_{0,T}}\mathrm{KL}(P_{0,T}\|Q_{0,T})=\min_{\tilde P_{0,T}}\mathrm{KL}(\tilde P_{0,T}\|Q_{0,T})=\min_{\tilde P_{0,T}}\left\{\int_{\mathbb R^d\times\mathbb R^d}\frac12\|x_T-\tilde x_0\|^2\,d\tilde P_{0,T}+\kappa(T,T)\int_{\mathbb R^d\times\mathbb R^d}(\log d\tilde P_{0,T})\,d\tilde P_{0,T}\right\}
\tag{5.32}
$$
</div>

其中 @@MI5c6b6170706128542c5429@@ 现在是熵正则权重 @@MI5c74696c64655c7369676d615e323a3d5c6b6170706128542c5429@@。由引理 5.1，(5.32) 的解由如下联合高斯给出：

<div class="math-block">
$$
\tilde P^\star_{0,T}=\mathcal N\left(\begin{bmatrix}\mu_0\\ \mu_T\end{bmatrix},\begin{bmatrix}\tilde\Sigma_0 & \tilde C_{\tilde\sigma}\\ \tilde C_{\tilde\sigma}^\top & \tilde\Sigma_T\end{bmatrix}\right),\quad\text{s.t.}\quad\begin{cases}\tilde\sigma=\sqrt{\kappa(T,T)}\\[2pt] \tilde C_{\tilde\sigma}=\dfrac12\left(\tilde\Sigma_0^{1/2}\tilde D_{\tilde\sigma}\tilde\Sigma_0^{-1/2}-\tilde\sigma^2I\right)\\[4pt] \tilde D_{\tilde\sigma}=\left(4\tilde\Sigma_0^{1/2}\Sigma_T\tilde\Sigma_0^{1/2}-\tilde\sigma^4I\right)^{1/2}\end{cases}
\tag{5.33}
$$
</div>

应用逆变换 @@MI585f303d5c7461755f545e7b2d317d285c74696c646520585f302d5c7a65746128542929@@ 以及恒等式 @@MI5c6d617468726d7b436f767d28585f302c585f54293d5c6d617468726d7b436f767d285c7461755f545e7b2d317d5c74696c646520585f302c585f54293d5c7461755f545e7b2d317d5c6d617468726d7b436f767d285c74696c646520585f302c585f5429@@，我们恢复出求解静态高斯 SB 问题的最优联合高斯 @@MI505f7b302c547d@@：

<div class="math-block">
$$
\pi^\star_{0,T}=\mathcal N\left(\begin{bmatrix}\mu_0\\ \mu_T\end{bmatrix},\begin{bmatrix}\Sigma_0 & \tau_T^{-1}\tilde C_{\tilde\sigma}\\ \tau_T^{-1}\tilde C_{\tilde\sigma}^\top & \Sigma_T\end{bmatrix}\right)=\mathcal N\left(\begin{bmatrix}\mu_0\\ \mu_T\end{bmatrix},\begin{bmatrix}\Sigma_0 & C_{\sigma^\star}\\ C_{\sigma^\star}^\top & \Sigma_T\end{bmatrix}\right)
\tag{5.34}
$$
</div>

其中 @@MI435f7b5c7369676d615e5c737461727d3a3d5c7461755f545e7b2d317d5c74696c646520435f7b5c74696c64655c7369676d617d@@。由 (5.30) 中 @@MI5c74696c64655c5369676d615f303d5c7461755f545e325c5369676d615f30@@ 的定义以及 @@MI5c74696c64655c7369676d615e323a3d5c6b6170706128542c5429@@，我们将 @@MI5c74696c646520445f7b5c74696c64655c7369676d617d@@ 展开：

<div class="math-block">
$$
\begin{aligned}
\tilde D_{\tilde\sigma}&=\left(4(\tau_T^2\Sigma_0)^{1/2}\Sigma_T(\tau_T^2\Sigma_0)^{1/2}-\kappa(T,T)^2I\right)^{1/2}=\left(4\tau_T^2\Sigma_0^{1/2}\Sigma_T\Sigma_0^{1/2}-\kappa(T,T)^2I\right)^{1/2}\\
&=\tau_T\Big(\underbrace{4\Sigma_0^{1/2}\Sigma_T\Sigma_0^{1/2}-\frac{\kappa(T,T)^2}{\tau_T^2}I}_{D_{\sigma^\star}}\Big)^{1/2}
\end{aligned}
\tag{5.35}
$$
</div>

这意味着 @@MI5c7369676d615f5c737461725e343a3d5c64667261637b5c6b6170706128542c54295e327d7b5c7461755f545e327d@@ 且 @@MI5c7369676d615f5c737461725e323d5c64667261637b5c6b6170706128542c54297d7b5c7461755f547d@@，从而证明了定理 5.5 中 @@MI5c7369676d615e5c73746172@@ 的定义。

**第 2 步：推导端点条件高斯桥。** 在这一步中，我们希望推导出以端点对 @@MI28585f302c585f5429@@ 为条件的 @@MI585f74@@ 分布的闭式解，其中随机过程服从 (5.25) 定义的线性 SDE。以初始状态 @@MI585f30@@ 为条件，我们利用 (5.26) 定义的均值 @@MI5c657461287429@@ 与 (5.27) 定义的协方差 @@MI5c6b6170706128742c742729@@，把 @@MI585f742c585f547c585f30@@ 的联合高斯分布写为：

<div class="math-block">
$$
X_t,X_T|X_0\sim\mathcal N\left(\begin{bmatrix}\mu_0\\ \mu_T\end{bmatrix},\begin{bmatrix}\Sigma_{00} & \Sigma_{01}\\ \Sigma_{10} & \Sigma_{11}\end{bmatrix}\right)=\mathcal N\left(\begin{bmatrix}\eta(0)\\ \eta(T)\end{bmatrix},\begin{bmatrix}\kappa(t,t)I_d & \kappa(t,T)I_d\\ \kappa(t,T)I_d & \kappa(T,T)I_d\end{bmatrix}\right)
\tag{5.36}
$$
</div>

为从联合高斯 @@MI28585f742c585f5429@@ 计算条件分布 @@MI585f747c585f54@@，我们使用这样一个事实：联合高斯随机向量的任意条件分布仍是高斯分布，其均值和协方差为：

<div class="math-block">
$$
X_t|X_0,X_T\sim\mathcal N(\tilde\mu,\tilde\Sigma),\quad\text{s.t.}\quad\begin{cases}\tilde\mu=\mu_0+\Sigma_{01}\Sigma_{11}^{-1}(x-\mu_1)\\ \tilde\Sigma=\Sigma_{00}-\Sigma_{01}\Sigma_{11}^{-1}\Sigma_{10}\end{cases}
\tag{5.37}
$$
</div>

因此，由 (5.36) 可得：

<div class="math-block">
$$
\begin{aligned}
\mathbb E[X_t|X_0,X_T]&=\eta(t)+\frac{\kappa(t,T)}{\kappa(T,T)}(X_T-\eta(T))\\
&\overset{(5.26)}{=}\tau_tX_0+\zeta(t)+\frac{\kappa(t,T)}{\kappa(T,T)}(X_T-\tau_TX_0-\zeta(T))\\
&=\underbrace{\left(\tau_t-\frac{\kappa(t,T)}{\kappa(T,T)}\tau_T\right)}_{=:\bar r_t}X_0+\underbrace{\frac{\kappa(t,T)}{\kappa(T,T)}}_{=:r_t}X_T+\zeta(t)-\underbrace{\frac{\kappa(t,T)}{\kappa(T,T)}}_{=:r_t}\zeta(T)\\
&=\bar r_tX_0+r_tX_T+\zeta(t)-r_t\zeta(T)
\end{aligned}
\tag{5.38}
$$
</div>

这意味着 @@MI585f74@@ 处的期望桥是两个端点的加权插值：@@MI5c62617220725f74@@ 定义起点 @@MI585f30@@ 的权重，@@MI725f74@@ 定义终点 @@MI585f54@@ 的权重，此外还有一个确定性的修正项 @@MI5c7a6574612874292d725f745c7a657461285429@@。类似地，对任意 @@MI74275c67652074@@，我们可以推导交叉协方差：

<div class="math-block">
$$
\mathbb E\left[(X_t-\mathbb E[X_t|X_0,X_T])(X_{t'}-\mathbb E[X_{t'}|X_0,X_T])^\top\,\middle|\,X_0,X_T\right]=\left(\kappa(t,t')-\frac{\kappa(t,T)\kappa(t',T)}{\kappa(T,T)}\right)I_d
\tag{5.39}
$$
</div>

它来自协方差恒等式 @@MI5c6d617468726d7b436f767d28587c59293d5c6d617468726d7b436f767d2858292d5c6d617468726d7b436f767d28582c59295c6d617468726d7b436f767d2859295e7b2d317d5c6d617468726d7b436f767d28592c5829@@。由于均值和协方差唯一确定一个高斯过程，条件桥的分布等价于「桥的期望均值再加上由零均值高斯随机变量 @@MI5c78695f74@@ 与协方差过程 (5.39) 所定义的随机涨落」：

<div class="math-block">
$$
X_t|X_0,X_T\overset{\text{law}}{=}\underbrace{\mathbb E\left[X_t|X_0,X_T\right]}_{\text{给定 }X_0,X_T\text{ 时确定}}+\underbrace{\xi_t}_{\text{随机涨落}}=\bar r_tX_0+r_tX_T+\zeta(t)-r_t\zeta(T)+\xi_t
\tag{5.40}
$$
</div>

这就证明了：以端点为条件的高斯过程只是一个确定性插值加上独立的残差噪声 @@MI5c78695f74@@。
**第 3 步：由端点条件桥构造高斯 SB。** 现在，我们可以把高斯 SB 问题（5.2）的解推导为端点条件桥的混合——其中端点从最优联合分布 @@MI28585f302c585f54295c73696d20505e5c737461725f7b302c547d@@ 中采样，这里的 @@MI5c70695e5c737461725f7b302c547d@@ 是静态高斯 SB 的解，由 (5.34) 给出。首先，我们回顾（KL 散度的链式法则），它表明：

<div class="math-block">
$$
\mathrm{KL}(P\|Q)=\mathrm{KL}(P_{0,T}\|Q_{0,T})+\mathbb E_{P_{0,T}}\left[\mathrm{KL}\left(P_{\cdot|0,T}(\cdot|X_0,X_T)\middle\|Q_{\cdot|0,T}(\cdot|X_0,X_T)\right)\right]
\tag{5.41}
$$
</div>

因此，高斯 SB 可以按如下方式构造：先按 (5.34) 采样 @@MI28585f302c585f54295c73696d20505e5c737461725f7b302c547d@@，它给出分布

<div class="math-block">
$$
X_t\overset{\text{law}}{=}\bar r_tX_0+r_tX_T+\zeta(t)-r_t\zeta(T)+\xi_t
\tag{5.42}
$$
</div>

其中桥测度的协方差由取 @@MI74273d74@@ 的 (5.27) 给出：

<div class="math-block">
$$
\mathrm{Cov}(\xi_t)\overset{(5.39)}{=}\left(\kappa(t,t)-\underbrace{\frac{\kappa(t,T)^2}{\kappa(T,T)}}_{r_t\kappa(t,T)}\right)I_d=\kappa(t,t)\left(1-\underbrace{\frac{\kappa(t,T)^2}{\kappa(T,T)\kappa(t,t)}}_{=:\rho_t}\right)I=:\kappa(t,t)(1-\rho_t)I
\tag{5.43}
$$
</div>

利用期望的线性性，我们推导出高斯 SB 的均值 @@MI5c6d755e5c737461725f74@@：

<div class="math-block">
$$
\begin{aligned}
\mu^\star_t&=\mathbb E_{P^\star_{0,T}}[X_t]=\bar r_t\mathbb E_{P^\star_{0,T}}[X_0]+r_t\mathbb E_{P^\star_{0,T}}[X_T]+\zeta(t)-r_t\zeta(T)+\mathbb E_{P^\star_{0,T}}[\xi_t]\\
&=\bar r_t\mu_0+r_t\mu_T+\zeta(t)-r_t\zeta(T)
\end{aligned}
\tag{5.44}
$$
</div>

利用协方差恒等式@@MI5e7b32327d@@，我们推导出高斯 SB 的协方差 @@MI5c5369676d615e5c737461725f74@@：

<div class="math-block">
$$
\Sigma^\star_t=\mathrm{Cov}(X_t)=\mathrm{Cov}\left(\bar r_tX_0+r_tX_T+\zeta(t)-r_t\zeta(T)+\xi_t\right)=\mathrm{Cov}\left(\bar r_tX_0+r_tX_T\right)+\mathrm{Cov}(\xi_t)
\tag{5.45}
$$
</div>

<div class="math-block">
$$
\overset{(5.43)}{=}\bar r_t^2\Sigma_0+r_t^2\Sigma_T+r_t\bar r_tC_{\sigma^\star}+r_t\bar r_tC_{\sigma^\star}^\top+\kappa(t,t)(1-\rho_t)I=\bar r_t^2\Sigma_0+r_t^2\Sigma_T+r_t\bar r_t\left(C_{\sigma^\star}+C_{\sigma^\star}^\top\right)+\kappa(t,t)(1-\rho_t)I
\tag{5.46}
$$
</div>

至此，证明的第一部分完成：高斯 SB 最优边缘分布的均值与协方差为

<div class="math-block">
$$
\begin{cases}
\mu^\star_t=\bar r_t\mu_0+r_t\mu_T+\zeta(t)-r_t\zeta(T)\\
\Sigma^\star_t=\bar r_t^2\Sigma_0+r_t^2\Sigma_T+r_t\bar r_t(C_{\sigma^\star}+C_{\sigma^\star}^\top)+\kappa(t,t)(1-\rho_t)I_d
\end{cases}
\tag{5.47}
$$
</div>

由于端点由联合高斯 @@MI5c70695e5c737461725f7b302c547d@@ 定义，且桥是端点加上高斯噪声 @@MI5c78695f74@@ 的线性插值，我们得出结论：最优 SB 测度确实是高斯的。

@@MI5e7b32327d@@ @@MI5c6d617468726d7b436f767d2861412b6242293d615e325c6d617468726d7b436f767d2841292b625e325c6d617468726d7b436f767d2842292b61625c6d617468726d7b436f767d28412c42292b61625c6d617468726d7b436f767d28422c4129@@。

此外，应用第 4.5 节的思想可知：高斯 SB 问题的解是唯一既 Markov、又属于互反类 @@MI5c6d61746863616c2052285129@@ 的测度 @@MI505e5c73746172@@。

**第 4 步：推导高斯桥的 SDE。** 为了在实践中模拟高斯 SB 的解，推导出相应的 SDE 是有用的，它定义了给定一个中间状态时桥的前向传播。

设 @@MI5c7068693a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@ 是 SB 过程 @@MI585f7b303a547d@@ 上的一个光滑测试函数。那么，这一推导的核心是证明 @@MI5c70686928585f7429@@ 是一个满足 Itô 公式 (2.7) 的 Itô 过程，其生成元 @@MI5c6d61746863616c20415f74@@ 具有如下形式：

<div class="math-block">
$$
\mathcal A_t\phi(x,t):=\partial_t\phi(x,t)+f_N(x,t)^\top\nabla\phi(x,t)+\frac{\sigma_t^2}{2}\Delta\phi(x,t)
\tag{5.48}
$$
</div>

其中控制漂移 @@MI665f4e3a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 定义 @@MI585f74@@ 的 SDE，即 @@MI64585f743d665f4e28585f742c742964742b5c7369676d615f742064425f74@@。

为此，我们必须取连续时间极限，使 @@MI5c70686928585f742c7429@@ 的时间导数与 (5.48) 相符：

<div class="math-block">
$$
\lim_{\Delta t\to0}\left\{\frac{\mathbb E[\phi(X_{t+\Delta t},t+\Delta t)|X_t=x]-\phi(x,t)}{\Delta t}\right\}
\tag{5.49}
$$
</div>

第一步是推导 @@MI5c6d617468626220455b5c70686928585f7b742b5c44656c746120747d2c742b5c44656c74612074297c585f743d785d@@ 并取无穷小时间极限 @@MI5c44656c746120745c746f30@@。由于条件期望是高斯的，我们希望用一阶近似推导它的均值 @@MI5c74696c64655c6d755f7b742b5c44656c746120747d3a3d5c6d617468626220455b585f7b742b5c44656c746120747d7c585f743d785d3d5c6d755f742b5c5369676d615f7b742c742b5c44656c746120747d5c5369676d615f745e7b2d317d28782d5c6d755f7429@@（其中 @@MI5c5369676d615f7b742c742b5c44656c746120747d@@ 表示交叉协方差）和协方差 @@MI5c74696c64655c5369676d615f7b742b5c44656c746120747d3a3d5c6d617468726d7b436f767d28585f7b742b5c44656c746120747d7c585f743d7829@@。首先，我们计算时间导数 @@MI5c646f745c5369676d615e5c737461725f74@@：

<div class="math-block">
$$
\begin{aligned}
\dot\Sigma^\star_t&:=\partial_t\Sigma^\star_t=\partial_t\left(\bar r_t^2\Sigma_0+r_t^2\Sigma_T+r_t\bar r_t(C_{\sigma^\star}+C_{\sigma^\star}^\top)+\left(\kappa(t,t)-\frac{\kappa(t,T)^2}{\kappa(T,T)}\right)I\right)\\
&=2\bar r_t\dot{\bar r}_t\Sigma_0+2r_t\dot r_t\Sigma_T+(\dot r_t\bar r_t+r_t\dot{\bar r}_t)(C_{\sigma^\star}+C_{\sigma^\star}^\top)+\Big(\underbrace{\partial_t\kappa(t,t)-2\kappa(t,T)\frac{\partial_t\kappa(t,T)}{\kappa(T,T)}}_{=\dot r_t}\Big)I\\
&=\underbrace{\dot r_t(r_t\Sigma_T+\bar r_tC_{\sigma^\star})}_{P_t}+\underbrace{\dot r_t(r_t\Sigma_T+\bar r_tC_{\sigma^\star}^\top)}_{P_t^\top}+\underbrace{\dot{\bar r}_t(\bar r_t\Sigma_0+r_tC_{\sigma^\star})}_{-Q_t}+\underbrace{\dot{\bar r}_t(\bar r_t\Sigma_0+r_tC_{\sigma^\star}^\top)}_{-Q_t^\top}\\
&\qquad+\left(\partial_t\kappa(t,t)-2\dot r_t\kappa(t,T)\right)I\\
&=\left(P_t+P_t^\top\right)-\left(Q_t+Q_t^\top\right)+\left(\partial_t\kappa(t,t)-2\dot r_t\kappa(t,T)\right)I
\end{aligned}
\tag{5.50}
$$
</div>

接下来，我们利用 (5.39) 中的定义推导交叉协方差 @@MI5c5369676d615f7b742c742b5c44656c746120747d3a3d5c6d617468626220455c6c6566745b28585f742d5c6d755f742928585f7b742b5c44656c746120747d2d5c6d755f7b742b5c44656c746120747d295e5c746f705c72696768745d@@，为此做如下分解：

<div class="math-block">
$$
X_t-\mu_t\overset{(5.42)}{=}\bar r_t(X_0-\mu_0)+r_t(X_T-\mu_T)+\xi_t
\tag{5.51}
$$
</div>

<div class="math-block">
$$
X_{t+\Delta t}-\mu_{t+\Delta t}\overset{(5.42)}{=}\bar r_{t+\Delta t}(X_0-\mu_0)+r_{t+\Delta t}(X_T-\mu_T)+\xi_{t+\Delta t}
\tag{5.52}
$$
</div>
令 @@MI413a3d585f302d5c6d755f30@@、@@MI423a3d585f542d5c6d755f54@@，则交叉协方差可以写为：

<div class="math-block">
$$
\begin{aligned}
\Sigma_{t,t+\Delta t}&=\mathbb E\left[(\bar r_tA+r_tB+\xi_t)(\bar r_{t+\Delta t}A+r_{t+\Delta t}B+\xi_{t+\Delta t})^\top\right]\\
&=\underbrace{\bar r_t\bar r_{t+\Delta t}\mathbb E[AA^\top]}_{=:\Sigma_0}+\underbrace{\bar r_tr_{t+\Delta t}\mathbb E[AB^\top]}_{=:C_{\sigma^\star}}+\underbrace{\bar r_t\mathbb E[A\xi_{t+\Delta t}^\top]}_{=0}+\underbrace{r_t\bar r_{t+\Delta t}\mathbb E[BA^\top]}_{=:C_{\sigma^\star}^\top}+\underbrace{r_tr_{t+\Delta t}\mathbb E[BB^\top]}_{\Sigma_T}\\
&\qquad+\underbrace{r_t\mathbb E[B\xi_t^\top]}_{=0}+\underbrace{\bar r_{t+\Delta t}\mathbb E[\xi_tA^\top]}_{=0}+\underbrace{r_{t+\Delta t}\mathbb E[\xi_tB^\top]}_{=0}+\mathbb E[\xi_t\xi_{t+\Delta t}^\top]\\
&\overset{(5.39)}{=}\bar r_t\bar r_{t+\Delta t}\Sigma_0+\bar r_tr_{t+\Delta t}C_{\sigma^\star}+r_t\bar r_{t+\Delta t}C_{\sigma^\star}^\top+r_tr_{t+\Delta t}\Sigma_T+\left(\kappa(t,t+\Delta t)-\frac{\kappa(t,T)\kappa(t+\Delta t,T)}{\kappa(T,T)}\right)I\\
&=\bar r_t\bar r_{t+\Delta t}\Sigma_0+\bar r_tr_{t+\Delta t}C_{\sigma^\star}+r_t\bar r_{t+\Delta t}C_{\sigma^\star}^\top+r_tr_{t+\Delta t}\Sigma_T+\left(\kappa(t,t+\Delta t)-r_{t+\Delta t}\kappa(t,T)\right)I
\end{aligned}
\tag{5.53}
$$
</div>

其中所有只含单个噪声项 @@MI5c78695f74@@ 的协方差都为零，因为噪声与 @@MI585f302c585f54@@ 独立。由于 @@MI5c5369676d615f74@@ 与 @@MI5c5369676d615f7b742b5c44656c746120747d@@ 结构相同，我们可以把交叉协方差写成 @@MI5c5369676d615f7b742c742b5c44656c746120747d3d5c5369676d615f742b5c44656c74615c5369676d61@@，其中 @@MI5c44656c74615c5369676d61@@ 是协方差从 @@MI745c746f20742b5c44656c74612074@@ 的变化量，于是得到如下表达式：

<div class="math-block">
$$
\begin{aligned}
\Sigma_{t,t+\Delta t}&=\Sigma_t+\bar r_t(\bar r_{t+\Delta t}-\bar r_t)\Sigma_0+\bar r_t(r_{t+\Delta t}-r_t)C_{\sigma^\star}+r_t(\bar r_{t+\Delta t}-\bar r_t)C_{\sigma^\star}^\top+r_t(r_{t+\Delta t}-r_t)\Sigma_T\\
&\qquad+\left(\kappa(t,t+\Delta t)-\kappa(t,t)-r_{t+\Delta t}\kappa(t,T)+r_t\kappa(t,T)\right)I\\
&=\Sigma_t+(\bar r_{t+\Delta t}-\bar r_t)\left(\bar r_t\Sigma_0+r_tC_{\sigma^\star}^\top\right)+(r_{t+\Delta t}-r_t)\left(\bar r_tC_{\sigma^\star}+r_t\Sigma_T\right)\\
&\qquad+\left(\kappa(t,t+\Delta t)-\kappa(t,t)-r_{t+\Delta t}\kappa(t,T)+r_t\kappa(t,T)\right)I\\
&=\Sigma_t+\frac{\bar r_{t+\Delta t}-\bar r_t}{\dot r_t}P_t-\frac{r_{t+\Delta t}-r_t}{\dot{\bar r}_t}Q_t^\top+\left(\kappa(t,t+\Delta t)-\kappa(t,t)-r_{t+\Delta t}\kappa(t,T)+r_t\kappa(t,T)\right)I
\end{aligned}
\tag{5.54}
$$
</div>

应用保留所有 @@MI68@@ 阶项的一阶近似，并用 @@MI6f285c44656c7461207429@@ 表示高阶项，我们有：

<div class="math-block">
$$
\Sigma_{t,t+\Delta t}=\Sigma_t+\Delta t\underbrace{\left\{P_t-Q_t^\top+\left[\frac{\partial\kappa}{dt'}(t,t)-\dot r_t\kappa(t,T)\right]I\right\}}_{=:S_t}+o(\Delta t)
\tag{5.55}
$$
</div>

<div class="math-block">
$$
\begin{aligned}
=\Sigma_t+\Delta t\Bigg\{P_t-Q_t^\top&+\Bigg[\left.\partial_t\left(\tau_t\tau_{t'}\int_0^t\tau_s^{-2}\sigma_s^2\,ds\right)\right|_{t'=t}\\
&-\frac{1}{\kappa(T,T)}\partial_t\left(\tau_t\tau_T\int_0^t\tau_s^{-2}\sigma_s^2\,ds\right)\kappa(t,T)\Bigg]I\Bigg\}+o(\Delta t)\\
=\Sigma_t+\Delta t\Bigg\{P_t-Q_t^\top&+\Bigg[\underbrace{\tau_t\dot\tau_t\int_0^t\tau_s^{-2}\sigma_s^2\,ds}_{c_t\kappa(t,t)}-\frac{1}{\kappa(T,T)}\Bigg(\underbrace{\dot\tau_t\tau_T\int_0^t\tau_s^{-2}\sigma_s^2\,ds}_{c_t\kappa(t,T)}\\
&\qquad\qquad\qquad\qquad+\underbrace{\tau_t\tau_T\partial_t\int_0^t\tau_s^{-2}\sigma_s^2\,ds}_{=\tau_t^{-2}\sigma_t^2\text{（Leibniz 法则）}}\Bigg)\kappa(t,T)\Bigg]I\Bigg\}+o(\Delta t)\\
=\Sigma_t+\Delta t\Bigg\{P_t-Q_t^\top&+\Bigg[c_t\kappa(t,t)-\left(\frac{c_t\kappa(t,T)}{\kappa(T,T)}+\frac{\tau_T\sigma_t^2}{\tau_t\kappa(T,T)}\right)\kappa(t,T)\Bigg]I\Bigg\}+o(\Delta t)\\
=\Sigma_t+\Delta t\Bigg\{P_t-Q_t^\top&+\Bigg[\underbrace{c_t\kappa(t,t)-\frac{c_t\kappa(t,T)^2}{\kappa(T,T)}}_{c_t\rho_t\kappa(t,t)}+\underbrace{\sigma_t^2\frac{\tau_T\kappa(t,T)}{\tau_t\kappa(T,T)}}_{=:\rho_t}\Bigg]I\Bigg\}+o(\Delta t)\\
=\Sigma_t+\Delta t\underbrace{\left\{P_t-Q_t^\top+\left[c_t\kappa(t,t)(1-\rho_t)+\sigma_t^2\rho_t\right]I\right\}}_{=:S_t}+o(\Delta t)\\
=\Sigma_t+\Delta tS_t+o(\Delta t)
\end{aligned}
\tag{5.56}
$$
</div>

这就给出了交叉协方差表达式 @@MI5c5369676d615f7b742c742b5c44656c746120747d3d5c5369676d615f742b5c44656c74612074535f742b6f285c44656c7461207429@@。现在，我们按照与 (5.37) 相同的逻辑，展开条件过程 @@MI585f7b742b5c44656c746120747d7c585f74@@ 的均值 @@MI5c74696c64655c6d755f7b742b5c44656c746120747d@@ 与协方差 @@MI5c74696c64655c5369676d615f7b742b5c44656c746120747d@@，得到：

<div class="math-block">
$$
\tilde\mu_{t+\Delta t}=\mu_{t+\Delta t}+\Sigma_{t,t+\Delta t}^\top\Sigma_t^{-1}(x-\mu_t)
\tag{5.57}
$$
</div>

<div class="math-block">
$$
\tilde\Sigma_{t+\Delta t}=\Sigma_{t+\Delta t}+\Sigma_{t,t+\Delta t}^\top\Sigma_t^{-1}\Sigma_{t,t+\Delta t}
\tag{5.58}
$$
</div>
从均值 @@MI5c74696c64655c6d755f7b742b5c44656c746120747d@@ 开始，我们代入 (5.56) 得到：

<div class="math-block">
$$
\begin{aligned}
\tilde\mu_{t+\Delta t}&=\mu_{t+\Delta t}+(\Sigma_t+\Delta tS_t)^\top\Sigma_t^{-1}(x-\mu_t)+o(\Delta t)\\
&=\mu_t+\Delta t\dot\mu_t+(\underbrace{\Sigma_t^\top\Sigma_t^{-1}}_{=I}+hS_t^\top\Sigma_t^{-1})(x-\mu_t)+o(\Delta t)\\
&=\mu_t+\Delta t\dot\mu_t+x-\mu_t+(hS_t^\top\Sigma_t^{-1})(x-\mu_t)+o(\Delta t)\\
&=x+h\left(S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right)+o(\Delta t)
\end{aligned}
\tag{5.59}
$$
</div>

然后，把 (5.56) 代入协方差，得到：

<div class="math-block">
$$
\begin{aligned}
\tilde\Sigma_{t+\Delta t}&=\Sigma_{t+\Delta t}-(\Sigma_t+\Delta tS_t)^\top\Sigma_t^{-1}(\Sigma_t+\Delta tS_t)+o(\Delta t)\\
&=\Sigma_t+\Delta t\dot\Sigma_t-(\Sigma_t+\Delta tS_t)^\top\Sigma_t^{-1}(\Sigma_t+\Delta tS_t)+o(\Delta t)\\
&=\Sigma_t+\Delta t\dot\Sigma_t-(I+hS_t^\top\Sigma_t^{-1})(\Sigma_t+\Delta tS_t)+o(\Delta t)\\
&=\Sigma_t+\Delta t\dot\Sigma_t-\Big(\Sigma_t+\Delta tS_t+\Delta tS_t^\top+\underbrace{h^2S_t^\top\Sigma_t^{-1}S_t}_{o(\Delta t)}\Big)+o(\Delta t)\\
&=h(\dot\Sigma_t-S_t-S_t^\top)+o(\Delta t)
\end{aligned}
\tag{5.60}
$$
</div>

再把 (5.55) 中 @@MI535f74@@ 的定义与 (5.50) 中的 @@MI5c646f745c5369676d615f74@@ 代入，得到：

<div class="math-block">
$$
\begin{aligned}
\tilde\Sigma_{t+\Delta t}&\overset{(5.55,5.50)}{=}h\Big[\left(P_t+P_t^\top\right)-\left(Q_t+Q_t^\top\right)+\left(\partial_t\kappa(t,t)-2\dot r_t\kappa(t,T)\right)I-P_t-Q_t^\top+\left[\frac{\partial\kappa}{dt'}(t,t)-\dot r_t\kappa(t,T)\right]I\\
&\qquad-\left(P_t-Q_t^\top+\left[\frac{\partial\kappa}{dt'}(t,t)-\dot r_t\kappa(t,T)\right]I\right)^\top\Big]+o(\Delta t)\\
&=h\left(\partial_t\kappa(t,t)-2\frac{\partial\kappa}{dt'}(t,t)\right)I+o(\Delta t)
\end{aligned}
\tag{5.61}
$$
</div>

现在，代入 (5.27)，并用与 (5.55–5.56) 相同的过程分解 @@MI5c64667261637b5c7061727469616c5c6b617070617d7b6474277d28742c74292d5c646f7420725f745c6b6170706128742c5429@@，我们有：

<div class="math-block">
$$
\begin{aligned}
\tilde\Sigma_{t+\Delta t}&=h\left(\partial_t\left(\tau_t^2\int_0^t\tau_s^{-2}\sigma_s^2\,ds\right)-2\tau_t\dot\tau\int_0^t\tau_s^{-2}\sigma_s^2\,ds\right)I+o(\Delta t)\\
&=h\left(2\dot\tau_t\tau_t\int_0^t\tau_s^{-2}\sigma_t^2\,ds+\sigma_t^2-2\tau_t\dot\tau\int_0^t\tau_s^{-2}\sigma_s^2\,ds\right)I+o(\Delta t)\\
&=h\sigma_t^2I+o(\Delta t)
\end{aligned}
\tag{5.62}
$$
</div>
最后，我们可以把 @@MI5c6d617468626220455b5c70686928585f7b742b5c44656c746120747d2c742b5c44656c74612074297c585f743d785d@@ 推导为在 @@MI585f7b742b5c44656c746120747d@@ 处的期望值。由于 @@MI585f7b742b5c44656c746120747d7c585f743d78@@ 是均值为 @@MI5c74696c64655c6d755f7b742b5c44656c746120747d@@、协方差为 @@MI5c74696c64655c5369676d615f7b742b5c44656c746120747d@@ 的高斯分布，我们可以写：

<div class="math-block">
$$
X_{t+\Delta t}=\tilde\mu_{t+\Delta t}+\tilde\Sigma_{t+\Delta t}^{1/2}z,\qquad z\sim\mathcal N(0,I_d)
\tag{5.63}
$$
</div>

把 @@MI5c706869285c74696c646520782b5c74696c64655c6d755f7b742b5c44656c746120747d2c742b5c44656c7461207429@@ 在 @@MI5c74696c646520783d30@@ 处做二阶 Taylor 展开，得到：

<div class="math-block">
$$
\phi(\tilde x+\tilde\mu_{t+\Delta t},t+\Delta t)=\phi(\tilde\mu_{t+\Delta t},t+\Delta t)+\nabla\phi^\top\tilde x+\frac12\tilde x^\top\nabla^2\phi\,\tilde x+o(\|\tilde x\|^2)
\tag{5.64}
$$
</div>

由高斯恒等式 @@MI5c6d617468626220455b7a5d3d30@@ 与 @@MI5c6d617468626220455b7a7a5e5c746f705d3d495f64@@，可知 @@MI5c6d617468626220455b5c74696c646520785d3d30@@ 且 @@MI5c6d617468626220455b5c74696c646520785c74696c646520785e5c746f705d3d5c74696c64655c5369676d615f7b742b5c44656c746120747d@@。利用这些恒等式并取条件期望，我们有：

<div class="math-block">
$$
\begin{aligned}
\mathbb E[\phi(X_{t+\Delta t},t+\Delta t)|X_t=x]&=\phi(\tilde\mu_{t+\Delta t},t+\Delta t)+\frac12\operatorname{Tr}\left(\tilde\Sigma_{t+\Delta t}\nabla^2\phi(\tilde\mu_{t+\Delta t},t+\Delta t)\right)+o(\Delta t)\\
&\overset{(5.62)}{=}\phi(\tilde\mu_{t+\Delta t},t+\Delta t)+h\frac{\sigma_t^2}{2}\Delta\phi(\tilde\mu_{t+\Delta t},t+\Delta t)+o(\Delta t)
\end{aligned}
\tag{5.65}
$$
</div>

其中第二行来自 (5.62) 的 @@MI5c74696c64655c5369676d615f7b742b5c44656c746120747d3d685c7369676d615f745e32492b6f285c44656c7461207429@@。由 (5.59)，均值展开为 @@MI5c74696c64655c6d755f7b742b5c44656c746120747d3d782b6828535f745e5c746f705c5369676d615f745e7b2d317d28782d5c6d755f74292b5c646f745c6d755f74292b6f285c44656c74612074293d782b4f285c44656c7461207429@@，其中 @@MI68@@ 是某个无穷小时间增量，于是我们可以在 @@MI78@@ 处做 Taylor 展开，得到：

<div class="math-block">
$$
\phi(\tilde\mu_{t+\Delta t},t+\Delta t)=\phi(x,t+\Delta t)+h\left\langle\nabla\phi(x,t+\Delta t),S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right\rangle+o(\Delta t)
\tag{5.66}
$$
</div>

然后，把表达式 (5.66) 代入 (5.65)，我们有：

<div class="math-block">
$$
\begin{aligned}
\mathbb E[\phi(X_{t+\Delta t},t+\Delta t)|X_t=x]&=\phi(\tilde\mu_{t+\Delta t},t+\Delta t)+h\frac{\sigma_t^2}{2}\Delta\phi(\tilde\mu_{t+\Delta t},t+\Delta t)+o(\Delta t)\\
&=\phi(x,t+\Delta t)+h\left\langle\nabla\phi(x,t+\Delta t),S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right\rangle+h\frac{\sigma_t^2}{2}\Delta\phi(x,t+\Delta t)+o(\Delta t)\\
&=\phi(x,t+\Delta t)+h\left(\frac{\sigma_t^2}{2}\Delta\phi(x,t+\Delta t)+\left\langle\nabla\phi(x,t+\Delta t),S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right\rangle\right)+o(\Delta t)
\end{aligned}
\tag{5.67}
$$
</div>

把两边同时除以 @@MI68@@ 并取 @@MI685c746f30@@ 的极限，我们恢复出 @@MI5c70686928782c7429@@ 的生成元 @@MI5c6d61746863616c20415f74@@ 的最终形式：

<div class="math-block">
$$
\begin{aligned}
\mathcal A_t\phi(x,t)&=\lim_{\Delta t\to0}\left\{\frac{\mathbb E[\phi(X_{t+\Delta t},t+\Delta t)|X_t=x]-\phi(x,t)}{h}\right\}\\
&=\lim_{\Delta t\to0}\Bigg\{\frac{\phi(x,t+\Delta t)-\phi(x,t)}{h}+\frac{\sigma_t^2}{2}\Delta\phi(x,t+\Delta t)\\
&\qquad\qquad+\left\langle\nabla\phi(x,t+\Delta t),S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right\rangle+O(\Delta t)\Bigg\}\\
&=\partial_t\phi(x,t)+\frac{\sigma_t^2}{2}\Delta\phi(x,t+\Delta t)+\left\langle\nabla\phi(x,t+\Delta t),S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right\rangle
\end{aligned}
\tag{5.68}
$$
</div>

其中控制漂移具有如下形式：

<div class="math-block">
$$
f_N(x,t):=\underbrace{S_t^\top\Sigma_t^{-1}(x-\mu_t)}_{\text{形状修正项}}+\underbrace{\dot\mu_t}_{\text{均值漂移}}
\tag{Gaussian SB Drift}
$$
</div>

它可以分解为高斯的均值漂移（@@MI5c646f745c6d755f74@@）与一个形状修正项；后者由对均值的偏离 @@MI28782d5c6d755f7429@@、该偏离在协方差 @@MI5c5369676d615f745e7b2d317d@@ 下的代价，以及修正的强度 @@MI535f745e5c746f70@@ 构成。

正如我们在命题 2.23 中所展示的，非线性 SB 问题的最优控制漂移可以写为 Lagrange 乘子 @@MI5c7073695f74287829@@ 的梯度场 @@MI665f4e28782c74293d5c6e61626c615c7073695f74287829@@，使得 @@MI665f4e@@ 的 Jacobian 是对称的，即 @@MI5c7061727469616c5f69665f6a3d5c7061727469616c5f6a665f69@@。由于我们有：

<div class="math-block">
$$
\nabla f_N(x,t)=\nabla\left(S_t^\top\Sigma_t^{-1}(x-\mu_t)+\dot\mu_t\right)=S_t^\top\Sigma_t^{-1}
\tag{5.69}
$$
</div>

这意味着 @@MI535f745e5c746f705c5369676d615f745e7b2d317d@@ 是对称的，从而证明了我们的结论。@@MI5c737175617265@@

由这一结果我们可以确立：当参考动力学为线性–高斯时，（高斯 SB 问题）存在精确的闭式解，且该解仍留在高斯 Markov 过程这一类中——它由均值和协方差的有限维演化、以及具有梯度场结构的仿射漂移场完全刻画。这揭示出核心洞见：高斯边缘之间的熵正则传输保持分布的高斯结构，并诱导出一个保持分布结构的势驱动流。这一高斯情形作为一个可解的模型，为后续各节中更专门的 SB 问题变体奠定了基础。
<figure class="fig-block">
<img src="/images/sb-bridges/fig_10.webp" alt="图 10" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 10</span>广义 Schrödinger 桥问题。广义 SB 问题通过引入一个依赖于演化边缘分布的平均场相互作用代价 @@MI4928782c705f7429@@ 来推广动态 SB 问题。所得目标在动能 @@MI5c6672616331325c7c7528782c74295c7c5e32@@ 与一个对状态密度 @@MI705f74287829@@ 积分的相互作用能项之间取得平衡。最优动力学在把粒子在给定边缘 @@MI285c70695f302c5c70695f5429@@ 之间传输的同时，计入由 @@MI4928782c705f7429@@ 编码的集体相互作用，导出刻画该最优桥的耦合的 Hamilton–Jacobi–Bellman 与 Fokker–Planck 系统。</figcaption>
</figure>

## 5.2 广义 Schrödinger 桥问题

**前置知识：** 第 2.7 节、第 2.8 节、第 4.3 节。

到目前为止，我们一直把粒子视为各自独立地沿 Schrödinger 桥上的最优路径行动，使得大量粒子的总体分布与端点边缘相匹配。然而，在许多设定下，粒子演化的随机轨迹不仅取决于其自身状态与控制，还取决于它与总体分布 @@MI705f74@@ 的相互作用。求解粒子的最优演化被称为求解一个平均场博弈（Mean-Field Game），因为粒子受到总体平均动力学的影响。

在均衡状态下，每个粒子在给定粒子密度 @@MI705f74@@ 的条件下按最优控制演化，而总体 @@MI705f74@@ 又由这些最优受控的粒子生成。为确定最优动力学，我们借助价值函数 @@MI5c7073695f742878293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@ 的定义——它给出在时刻 @@MI74@@ 把 @@MI78@@ 运走的最小代价。函数的梯度 @@MI5c6e61626c615c7073695f742878295c696e5c6d617468626220525e64@@ 定义一个势场，它调整参考过程的漂移，使演化中的分布满足端点约束。

价值函数 @@MI5c7073695f74@@ 与边缘密度 @@MI705f74@@ 通过一个 Hamiltonian 函数 @@MI4828782c5c6e61626c615c7073695f742c705f74293a5c6d617468626220525e645c74696d65735c6d617468626220525c74696d65735c6d61746863616c2050285c6d617468626220525e64295c746f5c6d61746862622052@@ 耦合，该函数描述相互作用粒子的动力学；此外还通过一个可依任务定义的相互作用函数 @@MI4928782c705f74293a5c6d617468626220525e645c74696d65735c6d61746863616c2050285c6d617468626220525e64295c746f5c6d61746862622052@@ 耦合。给定这些函数，最优价值函数与最优状态 PDF 构成的对 @@MI285c7073695f742c705e5c737461725f7429@@ 求解如下 PDE 对：

<div class="math-block">
$$
\begin{cases}
\partial_t\psi_t+H(x,\nabla\psi_t,p^\star_t)+\dfrac{\sigma_t^2}{2}\Delta\psi_t=I(x,p^\star_t)\\[3pt]
\psi_T(x)=\Phi(x)\\[3pt]
\partial_tp^\star_t+\nabla\cdot\left(p^\star_t\,\nabla\nabla_{\psi_t}H(x,\nabla\psi_t,p^\star_t)\right)-\dfrac{\sigma_t^2}{2}\Delta p^\star_t=0\\[3pt]
p_0=\pi_0,\quad p_T=\pi_T
\end{cases}
\tag{5.70}
$$
</div>

其中 @@MI5c5068692878293a5c6d617468626220525e645c746f5c6d61746862622052@@ 是终端代价，在 Schrödinger 桥的情形下可以设定它来强制实现目标分布。给定解对 @@MI285c7073695f742c705e5c737461725f7429@@，每个粒子的动力学按如下 SDE 演化：

<div class="math-block">
$$
dX_t=-\nabla\nabla_{\psi_t(X_t)}H\left(X_t,\nabla\psi_t(X_t),p_t\right)dt+\sigma_t dB_t,\qquad X_0\sim\pi_0
\tag{5.71}
$$
</div>

当粒子数趋于无穷时，它满足由 @@MI705f74@@ 定义的边缘分布。

既然我们已经定义了平均场博弈问题，就可以观察到：(5.70) 中的耦合 PDE 与命题 2.23 中为动态 SB 问题定义的（HJB–FP 系统）相似，只是多了一个平均场相互作用 @@MI4928782c705f7429@@。因此，我们可以利用平均场博弈与动态 SB 之间的这一联系来定义广义 Schrödinger 桥问题（Chen, 2023; Chen et al., 2015; Liu et al., 2022; 2023a）。

**定义 5.6**（广义 Schrödinger 桥问题）给定相互作用代价 @@MI4928782c705f74293a5c6d617468626220525e645c74696d65735c6d61746863616c2050285c6d617468626220525e64295c746f5c6d61746862622052@@、参考漂移 @@MI6628782c7429@@、扩散系数 @@MI5c7369676d615f74@@，以及终端边缘约束 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@，广义 SB 问题可以写为：

<div class="math-block">
$$
\inf_u\mathbb E_{X_{0:T}\sim P^u}\left[\int_0^T\left(\frac12\|u(X_t,t)\|^2+I(X_t,p_t,t)\right)dt\right]
\tag{Generalized SB Problem}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}dX_t=\left(f(X_t,t)+\sigma_tu(X_t,t)\right)dt+\sigma_t dB_t\\ X_0\sim\pi_0,\quad X_T\sim\pi_T\end{cases}
\tag{5.72}
$$
</div>

它也可以写成密度空间中的目标：

<div class="math-block">
$$
\inf_{(u,p_t)}\left[\int_0^T\int_{\mathbb R^d}\left(\frac12\|u(x,t)\|^2+I(x,p_t,t)\right)p_t(x)\,dx\,dt\right]
\tag{5.73}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}\partial_tp_t(x)=-\nabla\cdot\left(p_t(x)(f(x,t)+\sigma_tu(x,t))\right)+\dfrac{\sigma_t^2}{2}\Delta p_t\\ p_0=\pi_0,\quad p_T=\pi_T\end{cases}
\tag{5.74}
$$
</div>

沿用第 2.7 节对非线性 HJB–FP 系统的推导（它定义最优对 @@MI285c7073695f742c705e5c737461725f7429@@）以及第 2.8 节对 Hopf–Cole 变换的推导（它定义最优势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@），我们可以推导出广义 SB 问题的最优性条件。

**定义 5.7**（广义 Schrödinger 桥问题的最优性条件）定义 Hamiltonian 为：

<div class="math-block">
$$
H(x,\nabla\psi_t,p_t):=\frac12\|\sigma_t\nabla\psi_t\|^2-\nabla\psi_t^\top f(x,p_t,t)
\tag{5.75}
$$
</div>

我们可以把最优性条件 @@MI285c7073695f742c705e5c737461725f7429@@ 写为带相互作用项 @@MI4928782c705e5c737461725f74293a5c6d617468626220525e645c74696d65735c6d61746863616c2050285c6d617468626220525e64295c746f5c6d61746862622052@@ 的耦合非线性 HJB–FP 系统：

<div class="math-block">
$$
\begin{cases}
\partial_t\psi_t+\dfrac{\sigma_t^2}{2}\|\nabla\psi_t\|^2+\langle\nabla\psi_t,f\rangle+\dfrac{\sigma_t^2}{2}\Delta\psi_t=I(x,p^\star_t)\\[3pt]
\partial_tp^\star_t+\nabla\cdot\left(p^\star_t(f+\sigma_t^2\nabla\psi_t)\right)-\dfrac{\sigma_t^2}{2}\Delta p^\star_t=0
\end{cases}
\quad\text{s.t.}\quad\begin{cases}p_0=\pi_0\\ p_T=\pi_T\end{cases}
\tag{5.76}
$$
</div>

为把该非线性 PDE 系统变换为线性 PDE，我们可以应用第 2.8 节中讨论的 Hopf–Cole 变换，它定义如下变量替换：

<div class="math-block">
$$
\psi_t(x)=\log\varphi_t(x),\qquad p^\star_t(x)=\varphi_t(x)\hat\varphi_t(x)
\tag{5.77}
$$
</div>

它们满足如下线性 PDE 对：

<div class="math-block">
$$
\begin{cases}
\partial_t\varphi_t=-\langle\nabla\varphi_t,f\rangle-\dfrac{\sigma_t^2}{2}\Delta\varphi_t+I\varphi_t\\[3pt]
\partial_t\hat\varphi_t=-\nabla\cdot(\hat\varphi_tf)+\dfrac{\sigma_t^2}{2}\Delta\hat\varphi_t-I\hat\varphi_t
\end{cases}
\quad\text{s.t.}\quad\begin{cases}\pi_0=\varphi_0\hat\varphi_0\\ \pi_T=\varphi_T\hat\varphi_T\end{cases}
\tag{5.78}
$$
</div>

它与（Hopf–Cole PDE）中的线性 PDE 仅相差一个相互作用项 @@MI4928782c705e5c737461725f7429@@。
在第 4.3 节中，我们建立了一对正倒向 SDE 来定义动态 Schrödinger 桥问题的演化，它刻画了由 Hopf–Cole 变换（第 2.8 节）导出的线性 PDE 系统所给出的 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 的演化。给定广义 SB 问题修正后的 Hopf–Cole 线性 PDE，我们必须定义一组新的 FBSDE，把平均场相互作用项 @@MI49@@ 纳入其中。

**命题 5.8**（广义 SB 正倒向 SDE（Liu et al. (2022) 的定理 2））设 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 求解 (5.78) 中的 Hopf–Cole 线性 PDE，且随机过程 @@MI585f7b303a547d@@ 满足前向时间 SDE，我们定义附加的随机过程：

<div class="math-block">
$$
Y_t=Y(X_t,t):=\log\varphi_t(X_t),\qquad Z_t=Z(X_t,t):=\sigma_t\nabla\log\varphi_t(X_t)
\tag{5.79}
$$
</div>

<div class="math-block">
$$
\hat Y_t=\hat Y(X_t,t):=\log\hat\varphi_t(X_t),\qquad \hat Z_t=\hat Z(X_t,t):=\sigma_t\nabla\log\hat\varphi(X_t)
\tag{5.80}
$$
</div>

那么，@@MI585f7b303a547d@@、@@MI28595f74295f7b745c696e5b302c545d7d@@ 与 @@MI285c68617420595f74295f7b745c696e5b302c545d7d@@ 的前向时间演化 @@MI745c696e5b302c545d@@ 由如下 FBSDE 刻画：

<div class="math-block">
$$
\begin{cases}
dX_t=\left(f(X_t,p^\star_t)+\sigma_tZ_t\right)dt+\sigma_t dB_t\\
dY_t=\left(\dfrac12\|Z_t\|^2+I(X_t,p^\star_t)\right)dt+Z_t^\top dB_t\\
d\hat Y_t=\left(\dfrac12\|\hat Z_t\|^2+\nabla\cdot\left(\sigma_t\hat Z_t-f(X_t,p^\star_t)\right)-\hat Z_t^\top Z_t-I(X_t,p^\star_t)\right)dt+\hat Z_t^\top dB_t
\end{cases}
\tag{5.81}
$$
</div>

为把动力学以目标分布 @@MI5c70695f54@@ 为条件，在反向时间坐标 @@MI733a3d542d745c696e5b302c545d@@ 下，我们定义时间反演的 SDE @@MI285c74696c646520585f73295f7b735c696e5b302c545d7d@@，以及 @@MI28595f73295f7b735c696e5b302c545d7d@@ 与 @@MI285c68617420595f73295f7b735c696e5b302c545d7d@@ 对应的 FBSDE：

<div class="math-block">
$$
\begin{cases}
d\tilde X_s=\left(-f(\tilde X_s,p^\star_s)+\sigma_s\hat Z_s\right)ds+\sigma_t dB_s\\
dY_s=\left(\dfrac12\|Z_s\|^2+\nabla\cdot\left(\sigma_tZ_s+f(\tilde X_s,p^\star_s)\right)-Z_s^\top\hat Z_s-I(\tilde X_s,p^\star_s)\right)dt+Z_s^\top dB_s\\
d\hat Y_s=\left(\dfrac12\|\hat Z_s\|^2+I(X_s,p^\star_s)\right)ds+\hat Z_s^\top dB_s
\end{cases}
\tag{5.82}
$$
</div>

给定 SB 最优性条件 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@，我们把相互作用项 @@MI493a5c6d617468626220525e645c74696d65735c6d61746863616c2050285c6d617468626220525e64295c746f5c6d61746862622052@@ 定义为：

<div class="math-block">
$$
I(X_t,p^\star_t)=I(X_t,\varphi_t\hat\varphi_t),\qquad f(X_t,p^\star_t)=f(X_t,\varphi_t\hat\varphi_t)
\tag{5.83}
$$
</div>

<div class="math-block">
$$
I(\tilde X_s,p^\star_s)=I(\tilde X_s,\varphi_s\hat\varphi_s),\qquad f(\tilde X_s,p^\star_s)=f(\tilde X_s,\varphi_s\hat\varphi_s)
\tag{5.84}
$$
</div>

**证明梗概。** 这一证明紧贴第 4.3 节的推导：我们对 @@MI5c6c6f675c7661727068695f74@@ 与 @@MI5c6c6f675c6861745c7661727068695f74@@ 应用 Itô 公式，但在代入 @@MI5c7061727469616c5f745c7661727068695f74@@ 与 @@MI5c7061727469616c5f745c6861745c7661727068695f74@@ 的 Hopf–Cole 变换时，不是用标准动态 SB 问题的那一套，而是用 (5.78) 中带相互作用项 @@MI49@@ 的 Hopf–Cole 变换。反向时间的 FBSDE 则在把 HJB–FP PDE 用反向时间坐标 @@MI733a3d542d74@@ 重写并应用 Hopf–Cole 变换后，按相同步骤得到。@@MI5c737175617265@@

与第 4.3 节中推导的动态 SB FBSDE 相比，唯一的结构性修改来自相互作用项 @@MI4928782c705e5c737461725f7429@@，它在前向与后向 SDE 中都引入了平均场依赖。前向–后向的结构与动态 SB FBSDE 基本相同，但系统现在通过由 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@ 定义的最优边缘流来编码集体效应。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_11.webp" alt="图 11" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 11</span>多边缘 Schrödinger 桥问题。多边缘 Schrödinger 桥构造一个最优随机过程，其边缘分布与一串预先指定的中间密度 @@MI5c7b5c70695f7b745f6b7d5c7d5f7b6b3d307d5e4b@@ 相匹配。从参考随机过程 @@MI51@@ 出发，最优路径测度 @@MI505e5c73746172@@ 通过最小化路径空间 KL 散度并同时满足边缘约束而得到。</figcaption>
</figure>

**注记 5.9**（动态 SB 的推广）当相互作用项对一切 @@MI28782c74295c696e5c6d617468626220525e645c74696d65735b302c545d@@ 均为零，即 @@MI495c657175697630@@，且参考漂移与边缘无关，即 @@MI6628782c705f742c74293d6628782c7429@@ 时，广义 SB 问题退化为（动态 SB 问题），并可以解释为动态 SB 向带平均场相互作用的 McKean–Vlasov 设定的推广。

总之，广义 Schrödinger 桥通过引入相互作用项 @@MI4928782c705f7429@@ 扩展了经典的动态 SB 表述，使动力学可以依赖演化中的边缘分布 @@MI705f74@@。关键在于，我们表明：把动态 SB 问题扩展到带平均场相互作用的设定，保持了动态 SB 问题的基本结构，唯一的差别是一个加性的相互作用项。因此，许多用于求解动态 SB 问题的框架都可以改造用来求解广义 SB 问题。

## 5.3 多边缘 Schrödinger 桥问题

标准的动态 SB 问题旨在确定把粒子从初始分布 @@MI5c70695f30@@ 输运到终端分布 @@MI5c70695f54@@、同时最小化关于参考测度的 KL 散度的最优桥。该问题的一个自然扩展是：在时间轴上多个点处施加多个边缘约束，这可以用于在粗时间间隔的观测快照之间构造可行的轨迹。SB 问题的这一变体称为多边缘 Schrödinger 桥问题（Chen et al., 2023; Chen et al., 2019; Theodoropoulos et al., 2025）。

**定义 5.10**（标准多边缘 Schrödinger 桥问题）给定无控制的参考测度 @@MI51@@，以及在顺序时间点 @@MI303d745f303c5c63646f74733c745f6b3c5c63646f74733c745f4b3d54@@ 处的一串多边缘约束 @@MI5c7b5c70695f7b745f6b7d5c696e5c6d61746863616c2050285c6d617468626220525e64295c7d5f7b6b3d317d5e4b@@，标准多边缘 Schrödinger 桥问题旨在确定一个控制 @@MI7528782c7429@@，使其最小化：

<div class="math-block">
$$
\inf_u\mathbb E_{X_{0:T}\sim P^u}\left[\int_0^T\frac12\|u(X_t,t)\|^2dt\right]
\tag{Multi-Marginal SB Problem}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}dX_t=\left(f(X_t,t)+\sigma_tu(X_t,t)\right)dt+\sigma_t dB_t\\ X_{t_k}\sim\pi_{t_k},\quad\forall k\in\{0,\ldots,K\}\end{cases}
\tag{5.85}
$$
</div>

其中最优的 @@MI755e5c73746172@@ 生成路径测度 @@MI505e5c73746172@@——它在所有匹配指定边缘的受控测度中相对 @@MI51@@ 的相对熵最小。这等价地也可以写成密度空间中的目标：

<div class="math-block">
$$
\inf_u\mathbb E_{X_{0:T}\sim P^u}\left[\int_0^T\int_{\mathbb R^d}\frac12\|u(x,t)\|^2p_t(x)\,dx\,dt\right]
\tag{5.86}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}\partial_tp_t(x)=-\nabla\cdot\left(p_t(x)(f(x,t)+\sigma_tu(x,t))\right)+\dfrac{\sigma_t^2}{2}\Delta p_t\\ p_{t_k}=\pi_{t_k},\quad\forall k\in\{0,\ldots,K\}\end{cases}
\tag{5.87}
$$
</div>
由于中间边缘状态分布可以带有速度信息，从而决定它如何传播到后续分布，使得 @@MI5c70695f7b745f6b7d28782c76295c696e5c6d61746863616c2050285c6d617468626220525e7b32647d29@@，我们在相空间（phase space）中重新表述多边缘 SB 问题，称为动量多边缘 Schrödinger 桥问题（Momentum Multi-Marginal Schrödinger Bridge problem）（Chen et al., 2023; Theodoropoulos et al., 2025），其中状态由向量 @@MI28782c76295c696e5c6d617468626220525e7b32647d@@ 给出。在这一设定下，参考动力学服从一对二阶 SDE：

<div class="math-block">
$$
\begin{cases}
dx_t=v_tdt\\
dv_t=a_tdt+\sigma_t dB_t
\end{cases}
\tag{5.88}
$$
</div>

其中随机性被引入到二阶 SDE 中。我们把 (5.88) 中 SDE 在相空间上生成的边缘分布记为 @@MI705f745c696e5c6d61746863616c2050285c6d617468626220525e7b32647d29@@，把状态分布记为 @@MI5c6d7528782c74293d5c696e745f7b5c6d617468626220525e647d705f7428782c76296476@@，把速度分布记为 @@MI5c786928762c74293d5c696e745f7b5c6d617468626220525e647d705f7428782c76296478@@。

**定义 5.11**（动量多边缘 Schrödinger 桥问题）给定时间轴上的顺序时间点 @@MI745f302c5c6c646f74732c745f4b5c696e5b302c545d@@ 处定义的相空间上的多个边缘分布 @@MI5c70695f7b745f307d2c5c6c646f74732c5c70695f7b745f4b7d5c696e5c6d61746863616c2050285c6d617468626220525e7b32647d29@@，多边缘 SB 问题旨在确定最优加速度 @@MI615e5c737461725f745c657175697620615e5c737461725f7428782c762c74295c696e5c6d617468626220525e7b32647d@@，使其求解如下 SOC 问题：

<div class="math-block">
$$
a^\star_t=\arg\min_{a_t}\mathbb E_{p_t}\left[\int_0^T\frac12\|a_t\|^2dt\right]\quad\text{s.t.}\quad\begin{cases}dx_t=v_tdt\\ dv_t=a_tdt+\sigma_t dB_t\\ (x_{t_k},v_{t_k})\sim\pi_{t_k},\quad\forall k\in\{0,\ldots,K\}\end{cases}
\tag{5.89}
$$
</div>

等价地，用分布 @@MI705f74@@ 与第 2.4 节的 Fokker–Planck 方程来写这个问题，我们有：

<div class="math-block">
$$
a^\star_t=\arg\min_{a_t}\mathbb E_{p_t}\left[\int_0^T\int_{\mathbb R^d}\int_{\mathbb R^d}\frac12\|a_t\|^2p_t\,dx\,dv\,dt\right]
\tag{5.90}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}
\partial_tp_t(x,v)+v\cdot\nabla p_t+\nabla_v\cdot(a_tp_t)-\dfrac{\sigma_t^2}{2}\Delta_vp_t=0\\
\mu(x,t_k)=\int_{\mathbb R^d}\pi_{t_k}(x,v)dv,\quad\forall k\in\{0,\ldots,K\}
\end{cases}
\tag{5.91}
$$
</div>

FP 方程中的扩散项使得动力学不可逆，因为扩散在单一时间方向上增加熵。为把扩散项吸收进一个确定性漂移，我们可以把速度项 @@MI5c64667261637b5c7369676d615f745e327d7b327d5c44656c74615f76705f74@@ 展开为：

<div class="math-block">
$$
\Delta_vp_t=\nabla_v\cdot(\nabla_vp_t)=\nabla_v\cdot(p_t\nabla_v\log p_t)
\tag{5.92}
$$
</div>

把它代入 (5.91) 中的 FP 方程，得到：

<div class="math-block">
$$
\partial_tp_t(x,v)+v\cdot\nabla p_t+\nabla_v\cdot\left(a_tp_t-\frac{\sigma_t^2}{2}p_t\nabla_v\log p_t\right)=0
$$
</div>

<div class="math-block">
$$
\partial_tp_t(x,v)+v\cdot\nabla p_t+\nabla_v\cdot\left(\underbrace{a_t-\frac{\sigma_t^2}{2}\nabla_v\log p_t}_{=:\hat a_t}p_t\right)=0
\tag{5.93}
$$
</div>

然后，我们可以定义 @@MI5c68617420615f743a3d615f742d5c64667261637b5c7369676d615f745e327d7b327d5c6e61626c615f765c6c6f6720705f74@@，从而得到：

<div class="math-block">
$$
\partial_tp_t(x,v)+v\cdot\nabla p_t+\nabla_v\cdot(\hat a_tp_t)=0
\tag{5.94}
$$
</div>

为用 @@MI5c6861742061@@ 写出代价泛函，我们把 @@MI615f743d5c68617420615f742b5c64667261637b5c7369676d615f745e327d7b327d5c6e61626c615f765c6c6f6720705f74@@ 代入平方代价，得到：

<div class="math-block">
$$
\frac12\|a\|^2=\frac12\left\|\hat a+\frac{\sigma_t^2}{2}\nabla_v\log p_t\right\|^2=\frac12\|\hat a\|^2+\frac{\sigma_t^2}{8}\|\nabla_v\log p_t\|^2+\frac12\left\langle\hat a,\nabla_v\log p_t\right\rangle
\tag{5.95}
$$
</div>

把展开式在时间与相空间上积分，我们有：

<div class="math-block">
$$
\underbrace{\int_0^T\int\frac12\|\hat a\|^2p_t\,dx\,dv\,dt}_{\text{transport cost}}+\underbrace{\int_0^T\int\frac{\sigma_t^2}{8}\|\nabla_v\log p_t\|^2p_t\,dx\,dv\,dt}_{\text{velocity Fisher information}}+\underbrace{\int_0^T\int\frac12\left\langle\hat a,\nabla_v\log p_t\right\rangle p_t\,dx\,dv\,dt}_{\text{cross term}}
\tag{5.96}
$$
</div>

其中第一项是 transport cost。第二项是速度 Fisher 信息（score 函数的平方范数），它度量分布对速度的无穷小变化的敏感性。由于在 (5.88) 中扩散只作用在速度坐标上，在把扩散吸收进确定性漂移之后，这一项起到不确定性正则的作用。最后，交叉项可以展开如下：

<div class="math-block">
$$
\int_0^T\int\frac12\left\langle\hat a,\nabla_v\log p_t\right\rangle p_t\,dx\,dv\,dt=\int_0^T\int\frac12\hat a\cdot(p_t\nabla_v\log p_t)\,dx\,dv\,dt=\int_0^T\int\frac12\hat a\cdot\nabla_vp_t\,dx\,dv\,dt
\tag{5.97}
$$
</div>
现在我们观察到：该交叉项是 transport velocity @@MI5c6861742061@@ 与速度空间中的密度梯度 @@MI5c6e61626c615f76705f74@@ 的对齐。利用恒等式 @@MI5c6e61626c615f765c63646f7428705f745c6861742061293d5c68617420615c63646f745c6e61626c615f76705f742b705f74285c6e61626c615f765c63646f745c686174206129@@，并在消失边界条件@@MI5e7b32337d@@下在速度空间做分部积分，我们得到：

<div class="math-block">
$$
\int_0^T\int_{\mathbb R^d}\frac12\left(\hat a\cdot\nabla_vp_t\right)dv\,dx\,dt=\int_0^T\int\frac12\left(\nabla_v\cdot(p_t\hat a)\right)dv\,dx\,dt-\underbrace{\int_0^T\int\frac12p_t(\nabla_v\cdot\hat a)\,dv\,dx\,dt}_{=0\text{（散度积分为 }0\text{）}}
\tag{5.98}
$$
</div>

其中散度 @@MI5c6e61626c615f765c63646f745c6861742061@@ 在 @@MI5c6d617468626220525e64@@ 上的积分为 0，因为概率质量守恒；又因为速度空间没有边界，通量必须为 0。现在，代入 (5.94) 中的连续性方程，我们得到：

<div class="math-block">
$$
\begin{aligned}
\int_0^T\int\frac12\left(\nabla_v\cdot(p_t\hat a)\right)dv\,dx\,dt&=-\int_0^T\int\frac12\partial_tp_t(x,v)\,dv\,dx\,dt-\underbrace{\int_0^T\int\frac12v\cdot\nabla p_t\,dv\,dx\,dt}_{=0}\\
&=-\int_0^T\int\frac12\partial_tp_t\log p_t\,dv\,dx\,dt=-\int_0^T\frac12\partial_t\int p_t\log p_t\,dv\,dx\,dt
\end{aligned}
\tag{5.99}
$$
</div>

定义 @@MI462874293a3d5c696e7420705f745c6c6f6720705f745c2c64765c2c6478@@，则 @@MI5c7061727469616c5f74462874293d5c7061727469616c5f745c696e7420705f745c6c6f6720705f745c2c64765c2c6478@@，于是我们可以应用微积分基本定理 @@MI5c696e745f305e54462728742964743d462854292d46283029@@，得到：

<div class="math-block">
$$
\int_0^T\int\frac12\left\langle\hat a,\nabla_v\log p_t\right\rangle p_t\,dx\,dv\,dt=\int\frac12\left(p_T\log p_T-p_0\log p_0\right)dv\,dx
\tag{5.100}
$$
</div>

最后，把它代回 (5.96)，我们得到关于 @@MI5c68617420615f74@@ 的代价函数的新形式：

<div class="math-block">
$$
\arg\min_{a_t}\int_0^T\int\left[\frac12\|a_t\|^2p_t+\frac{\sigma_t^2}{8}\|\nabla_v\log p_t\|^2p_t\right]dx\,dv\,dt+\underbrace{\int\frac12\left(p_T\log p_T-p_0\log p_0\right)dx\,dv}_{\text{常数}}
\tag{5.101}
$$
</div>

在 SBM 设定下，相空间边缘被约束为 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@，因此我们可以丢掉最小化问题中的第二项，把多边缘 SB 问题写为：

<div class="math-block">
$$
a^\star_t=\arg\min_{a_t}\int_0^T\int\left[\frac12\|a_t\|^2p_t+\frac{\sigma_t^2}{8}\|\nabla_v\log p_t\|^2p_t\right]dx\,dv\,dt
\tag{5.102}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}
\partial_tp_t(x,v)+v\cdot\nabla p_t+\nabla_v\cdot(\hat a_tp_t)=0\\
\mu(x,t_k)=\int_{\mathbb R^d}\pi_{t_k}(x,v)dv,\quad\forall k\in\{0,\ldots,K\}
\end{cases}
\tag{5.103}
$$
</div>

@@MI5e7b32337d@@ 假定 @@MI705f7428782c76295c746f30@@（当 @@MI5c7c765c7c5c746f5c696e667479@@）成立。

这一推导表明：相空间中的多边缘 Schrödinger 桥问题可以被重新表述为联合位置–速度分布上的熵正则动态最优传输问题。二次加速度代价 @@MI5c646672616331325c7c615f745c7c5e32@@ 支配轨迹在相空间中如何弯折：它惩罚对惯性运动的偏离，并强制平滑的过渡以穿过指定的中间边缘 @@MI5c7b5c70695f7b745f6b7d5c7d5f7b6b3d317d5e4b@@。此外，Fisher 信息项 @@MI5c64667261637b5c7369676d615f745e327d7b387d5c7c5c6e61626c615f765c6c6f6720705f745c7c5e32@@ 专门作用在速度坐标上，正则化由随机性所诱导的速度不确定性与离散度。

正如静态与动态 Schrödinger 桥问题是静态与动态最优传输的熵正则类比一样，多边缘 SB 问题可以解释为测度值样条（measure-valued splines）的随机、熵正则类比。这一视角将帮助我们理解多边缘 SB 在零噪声极限下的行为。
**与测度值样条的联系**

变分样条问题旨在选取一条最光滑的曲线 @@MI2878287429295f7b745c696e5b302c545d7d@@，使它在时间 @@MI303d745f303c5c63646f74733c745f6b3c5c63646f74733c745f4b3d54@@ 处插值于一串顺序点 @@MI5c62617220785f7b745f307d2c5c6c646f74732c5c62617220785f7b745f4b7d5c696e5c6d617468626220525e64@@ 之间，即最小化：

<div class="math-block">
$$
\min_{(x_t)_{t\in[0,T]}}\int_0^T\|\ddot x_t\|^2dt\quad\text{s.t.}\quad x_{t_k}=\bar x_{t_k},\quad\forall k\in\{0,\ldots,K\}
\tag{5.104}
$$
</div>

其中最小化在所有满足插值约束的二阶可微曲线上进行。目标函数惩罚平方加速度 @@MI5c7c5c64646f7420785f745c7c5e32@@，因此所得轨迹是在「使总弯曲能量最小」意义下连接这些指定点的最光滑曲线。

这一原理可以从确定性轨迹推广到演化中的概率分布：把单条曲线 @@MI78287429@@ 换成定义在粒子位置与速度的相空间 @@MI28782c76295c696e5c6d617468626220525e7b32647d@@ 上的时变概率密度 @@MI705f7428782c7629@@。于是，变分样条问题的分布类比——称为测度值样条问题（measure-valued spline problem）——变为：

<div class="math-block">
$$
\inf_{a,p_t}\left\{\int_0^T\int_{\mathbb R^d}\int_{\mathbb R^d}\|a(x,v,t)\|^2p_t(x,v)\,dx\,dv\,dt\right\}
\tag{Measure-Valued Spline Problem}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}
dx_t=vdt,\quad dv_t=a_tdt\\
\partial_tp_t+\langle v,\nabla p_t\rangle+\nabla_v\cdot(a_tp_t)=0\\
\int_{\mathbb R^d}p_t(x,v)dv=\pi_{t_k},\quad\forall k\in\{0,\ldots,K\}
\end{cases}
$$
</div>

其中 @@MI5c7061727469616c5f74705f742b5c6c616e676c6520762c5c6e61626c6120705f745c72616e676c652b5c6e61626c615f765c63646f7428615f74705f74293d30@@ 是相空间连续性方程，而 @@MI5c696e745f7b5c6d617468626220525e647d705f7428782c762964763d5c70695f7b745f6b7d@@ 强制满足位置边缘。直观地说，这个问题给出一个概率分布的演化：它穿过指定的一系列边缘分布，同时最小化粒子的平均平方加速度。

注意，这个问题恰好就是（多边缘 SB 问题），只是取零扩散 @@MI5c7369676d615f745c657175697630@@，此时带 Laplacian 项的 Fokker–Planck 方程 @@MI5c64667261637b5c7369676d615f745e327d7b327d5c44656c74615f76705f745c657175697630@@ 退化为经典的相空间连续性方程。就此而言，多边缘 SB 问题可以解释为测度值样条的随机、熵正则类比。

这一表述沿两个关键方向扩展了动态 Schrödinger 桥问题：纳入多个中间边缘约束，以及把动力学提升到相空间——在相空间中，边缘可以同时编码位置与速度信息。在零噪声极限下，该问题恢复为一个确定性的测度值样条问题，从而揭示出 SB 如何把「分布之间的光滑轨迹插值」推广到带随机不确定性的情形。

## 5.4 非平衡 Schrödinger 桥问题

Schrödinger 桥问题源自最优质量传输（OMT）问题，在 OMT 中，整个时间轴上的概率质量是守恒的，没有质量损失。在许多应用中——例如细胞动力学——概率质量不一定守恒，粒子会生长与死亡，从而产生非平衡的边缘分布。这就带来了一个核心问题：需要确定粒子应如何沿中间时间点传输与消失，才能在重建非平衡边缘的同时，最小化对某个参考动力学的偏离。

为计入终端边缘之间的质量差异，我们可以把标准正则化 OT 问题中的质量守恒约束放松：在最小化目标中引入一个增长率（growth rate）@@MI6728782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@，从而得到动态非平衡最优传输问题（Chizat et al., 2018a; b）。
<figure class="fig-block">
<img src="/images/sb-bridges/fig_12.webp" alt="图 12" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 12</span>非平衡 Schrödinger 桥问题。非平衡 SB 问题把经典表述推广到端点边缘 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 具有不同总质量的设定。除了输运概率的控制 @@MI7528782c7429@@ 之外，动力学中还包含一个增长项 @@MI6728782c7429@@，它允许沿轨迹创生或移除质量，并在最小化目标中贡献一个增长惩罚 @@MI5c507369286729@@。密度的演化服从非平衡 Fokker–Planck 方程，它在标准连续性方程的基础上加入了质量变化项 @@MI67705f74@@。</figcaption>
</figure>

**定义 5.12**（动态非平衡最优传输问题）设 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c204d5f2b285c6d617468626220525e6429@@ 是可能具有不同总质量的非负测度。动态非平衡最优传输问题寻求随时间变化的密度 @@MI705f74@@、传输速度 @@MI7628782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 以及增长率 @@MI6728782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@，使其求解如下最小化：

<div class="math-block">
$$
\inf_{p_t,v,g}\int_0^T\int_{\mathbb R^d}\left\{\frac12\|v(x,t)\|^2+\alpha\Psi(g(x,t))\right\}p_t(x)\,dx\,dt
\tag{5.105}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}\partial_tp_t(x)=-\nabla\cdot(p_t(x)v(x,t))+g(x,t)p_t(x)\\ p_0=\pi_0,\quad p_T=\pi_T\end{cases}
\tag{5.106}
$$
</div>

其中 @@MI5c5073693a5c6d617468626220525c746f5c6d617468626220525f7b5c6765307d@@ 是一个非负函数，用来惩罚质量的变化；@@MI5c616c7068613e30@@ 是控制惩罚强度的超参数。

注意，动态非平衡 OT 问题中的非平衡连续性方程约束 @@MI5c7061727469616c5f74705f743d2d5c6e61626c615c63646f7428705f7476292b67705f74@@ 与标准连续性方程相比多了一个 @@MI67705f74@@ 项。这一项建模局部质量创生与湮灭：@@MI78@@ 处的当前密度 @@MI705f74287829@@ 按 @@MI6728782c7429@@ 成比例地增长或衰减。因此，@@MI67705f74@@ 刻画了由生长或衰退引起的质量密度的瞬时变化，从而允许总质量随时间变化。

增长惩罚 @@MI5c507369286729@@ 通常定义为二次型 @@MI5c507369286728782c7429293a3d7c6728782c74297c5e32@@，它正则化沿传输路径的质量创生或湮灭量。通过惩罚大的增长率，优化在质量传输与质量变化之间取得平衡，从而给出匹配终端边缘所需的最小代价的「传输 + 局部质量变化」组合。

把这一表述推广到形如 @@MI64585f743d286628585f742c74292b5c7369676d615f747528585f742c74292964742b5c7369676d615f742064425f74@@ 的 SDE，就得到非平衡 Schrödinger 桥问题，它寻求两个非平衡边缘之间最可能的随机过程（Chen et al., 2022; Pariset et al., 2023; Zhang et al., 2024）。

**定义 5.13**（非平衡 Schrödinger 桥问题）给定一对非平衡边缘 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@、漂移为 @@MI6628782c7429@@ 的参考路径测度 @@MI51@@，以及惩罚增长率的函数 @@MI5c5073693a5c6d617468626220525c746f5c6d617468626220525f7b5c6765307d@@，非平衡 Schrödinger 桥（SB）问题旨在确定最优的密度演化 @@MI705e5c737461725f74@@、控制漂移 @@MI755e5c73746172@@ 与增长率 @@MI675e5c73746172@@ 所构成的三元组，使其求解如下最小化问题：

<div class="math-block">
$$
\inf_{p_t,u,g}\int_0^T\int_{\mathbb R^d}\left[\frac12\|u(x,t)\|^2+\alpha\Psi(g(x,t))\right]p_t(x)\,dx\,dt
\tag{Unbalanced SB Problem}
$$
</div>

约束为边缘约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@，以及如下定义的非平衡 Fokker–Planck 约束：

<div class="math-block">
$$
\partial_tp_t(x)=-\nabla\cdot\left(p_t(x)(f(x,t)+\sigma_tu(x,t))\right)+\frac{\sigma_t^2}{2}\Delta p_t(x)+g(x,t)p_t(x)
\tag{Unbalanced FP Equation}
$$
</div>

其中 @@MI6728782c7429705f74287829@@ 松弛了标准 Fokker–Planck 方程的质量守恒约束，使质量可以按增长率成比例地变化。

由于 Schrödinger 桥的表述有三个优化参数——密度 @@MI705f74@@、控制漂移 @@MI75@@ 与增长率 @@MI67@@——它们都在（非平衡 FP 方程）中相互耦合，优化一个随机流是一个困难的优化问题。把非平衡 Fokker–Planck 约束重新参数化为一个非平衡连续性方程约束，我们就可以推导出（非平衡 SB 问题）的另一种熵正则动态最优传输形式——该形式曾被引入用来建模随机非平衡动力系统（Baradat et al., 2021; Buze et al., 2023; Chen et al., 2022; Janati et al., 2020），最近还被用来发展可扩展的计算方法以模拟高维真实数据（Zhang et al., 2024）。

**命题 5.14**（熵正则非平衡动态最优传输问题）定义 5.13 中的（非平衡 SB 问题）可以写为：

<div class="math-block">
$$
\inf_{(p_t,v,g)}\int_0^T\int_{\mathbb R^d}\left[\frac12\|v\|^2+\frac{\sigma_t^2}{8}\|\nabla\log p_t\|^2-\frac12\langle\nabla\log p_t,f\rangle-\frac12(1+\log p_t)g+\alpha\Psi(g)\right]p_t\,dx\,dt
\tag{Regularized Unbalanced OT}
$$
</div>

约束为同样的边缘约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@，以及如下定义的非平衡连续性方程约束：

<div class="math-block">
$$
\partial_tp_t(x)=-\nabla\cdot\left(p_t(x)\left(f(x,t)+\sigma_tv(x,t)\right)\right)+g(x,t)p_t(x)
\tag{5.107}
$$
</div>

其中 @@MI6728782c7429705f74287829@@ 松弛了标准（连续性方程）的质量守恒约束@@MI5e7b617d@@。

@@MI5e7b617d@@ 注意，(Zhang et al., 2024) 引入的正则化非平衡最优传输目标与这里给出的略有不同：我们参数化的是控制漂移而非完整的速度场，因而多出一个含参考漂移 @@MI66@@ 的项，系数缩放也不同。
**证明。** 从（非平衡 FP 方程）出发，我们按照与（连续性方程）类似的步骤，推导控制漂移的一个重参数化形式，使其满足带附加增长项 @@MI6728782c7429705f74287829@@ 的连续性方程约束：

<div class="math-block">
$$
\begin{aligned}
\partial_tp_t(x)&=-\nabla\cdot\left(p_t(x)(f(x,t)+\sigma_tu(x,t))\right)+\frac{\sigma_t^2}{2}\Delta p_t(x)+g(x,t)p_t(x)\\
&=-\nabla\cdot\left(p_t(x)\left(f(x,t)+\sigma_t\underbrace{\left(u(x,t)-\frac{\sigma_t}{2}\nabla\log p_t(x)\right)}_{=:v(x,t)}\right)\right)+g(x,t)p_t(x)\\
&=-\nabla\cdot\left(p_t(x)(f(x,t)+\sigma_tv(x,t))\right)+g(x,t)p_t(x)
\end{aligned}
\tag{Unbalanced Continuity Equation}
$$
</div>

它是 (5.14) 中 Fokker–Planck 约束的非平衡形式。定义 @@MI7628782c74293a3d7528782c74292d5c64667261637b5c7369676d615f747d7b327d5c6e61626c615c6c6f6720705f74287829@@，并整理得到变量替换 @@MI7528782c74293d7628782c74292b5c64667261637b5c7369676d615f747d7b327d5c6e61626c615c6c6f6720705f74287829@@，我们可把定义 5.13 中的目标写为：

<div class="math-block">
$$
\begin{aligned}
&\inf_{(p_t,v,g)}\int_0^T\int_{\mathbb R^d}\left[\frac12\|u(x,t)\|^2+\alpha\Psi(g(x,t))\right]p_t(x)\,dx\,dt\\
&=\inf_{(p_t,v,g)}\int_0^T\int_{\mathbb R^d}\left[\frac12\left\|v(x,t)+\frac{\sigma_t}{2}\nabla\log p_t(x)\right\|^2+\alpha\Psi(g(x,t))\right]p_t(x)\,dx\,dt\\
&=\inf_{(p_t,v,g)}\int_0^T\int_{\mathbb R^d}\left[\frac12\left(\|v(x,t)\|^2+\sigma_t\langle v(x,t),\nabla\log p_t(x)\rangle+\frac{\sigma_t^2}{4}\|\nabla\log p_t(x)\|^2\right)+\alpha\Psi(g(x,t))\right]p_t(x)\,dx\,dt\\
&=\inf_{(p_t,v,g)}\int_0^T\int_{\mathbb R^d}\Big\{\underbrace{\frac12\|v(x,t)\|^2}_{\text{kinetic energy}}+\underbrace{\frac{\sigma_t}{2}\langle v(x,t),\nabla\log p_t(x)\rangle}_{\text{cross term}}+\underbrace{\frac{\sigma_t^2}{8}\|\nabla\log p_t(x)\|^2}_{\text{Fisher information}}+\underbrace{\alpha\Psi(g(x,t))}_{\text{growth penalty}}\Big\}p_t(x)\,dx\,dt
\end{aligned}
\tag{5.108}
$$
</div>

它沿用了与第 2.9 节推导相同的步骤。交叉项的展开与第 2.9 节的推导有所不同，因为它把连续性方程替换中额外的增长项也纳入进来：

<div class="math-block">
$$
H(p_T)-H(p_0)\overset{(2.93)}{=}\int_0^T\int_{\mathbb R^d}(1+\log p_t)\partial_tp_t\,dx\,dt
\tag{5.109}
$$
</div>

代入非平衡连续性方程约束 @@MI5c7061727469616c5f74705f743d2d5c6e61626c615c63646f7428705f7428662b5c7369676d615f747629292b67705f74@@，我们有：

<div class="math-block">
$$
\begin{aligned}
H(p_T)-H(p_0)&=\int_0^T\int_{\mathbb R^d}(1+\log p_t)\left(-\nabla\cdot(p_t(f+\sigma_tv))+gp_t\right)dx\,dt\\
&=\int_0^T\int_{\mathbb R^d}(1+\log p_t)\left(-\nabla\cdot(p_t(f+\sigma_tv))\right)dx\,dt+\int_0^T\int_{\mathbb R^d}(1+\log p_t)(gp_t)\,dx\,dt
\end{aligned}
\tag{5.110}
$$
</div>

然后，对散度应用分部积分恒等式并按照 (2.94) 的步骤，我们得到：

<div class="math-block">
$$
\begin{aligned}
H(p_T)-H(p_0)&=\int_0^T\int_{\mathbb R^d}\left\langle\nabla\log p_t,\,p_t(f+\sigma_tv)\right\rangle dx\,dt+\int_0^T\int_{\mathbb R^d}(1+\log p_t)(gp_t)\,dx\,dt\\
&=\int_0^T\int_{\mathbb R^d}\langle\nabla\log p_t,f\rangle p_t\,dx\,dt+\int_0^T\int_{\mathbb R^d}\sigma_t\langle\nabla\log p_t,v\rangle p_t\,dx\,dt+\int_0^T\int_{\mathbb R^d}(1+\log p_t)(gp_t)\,dx\,dt
\end{aligned}
\tag{5.111}
$$
</div>

把两边除以二并整理，以分离出 (5.108) 中的交叉项，我们有：

<div class="math-block">
$$
\begin{aligned}
\int_0^T\int_{\mathbb R^d}\frac{\sigma_t}{2}\langle\nabla\log p_t,v\rangle p_t\,dx\,dt&=\frac12(H(p_T)-H(p_0))+\int_0^T\int_{\mathbb R^d}\frac12\left[-\langle\nabla\log p_t,f\rangle p_t-(1+\log p_t)(gp_t)\right]dx\,dt\\
&=\underbrace{\frac12(H(p_T)-H(p_0))}_{\text{常数}}+\int_0^T\int_{\mathbb R^d}\left[-\frac12\langle\nabla\log p_t,f\rangle-\frac12(1+\log p_t)g\right]p_t\,dx\,dt
\end{aligned}
\tag{5.112}
$$
</div>

由于在边缘约束 @@MI705f303d5c70695f30@@、@@MI705f543d5c70695f54@@ 给定时熵差是固定的，熵差项可以丢掉，于是我们得到：

<div class="math-block">
$$
\inf_{(p_t,u,g)}\int_0^T\int_{\mathbb R^d}\left[\frac12\|v\|^2+\frac{\sigma_t^2}{8}\|\nabla\log p_t\|^2-\frac12\langle\nabla\log p_t,f\rangle-\frac12(1+\log p_t)g+\alpha\Psi(g)\right]p_t\,dx\,dt
\tag{5.113}
$$
</div>

约束为边缘约束 @@MI705f303d5c70695f30@@、@@MI705f543d5c70695f54@@ 以及（非平衡 FP 方程），它把非平衡 SB 问题重新表述为一个熵正则动态 OT 问题。@@MI5c737175617265@@

这一重表述消除了交叉相互作用项 @@MI5c6c616e676c65207628782c74292c5c7369676d615f745e325c6e61626c615c6c6f6720705f742878295c72616e676c65@@ 中 @@MI76@@ 与 @@MI5c6e61626c615c6c6f6720705f74@@ 的耦合，从而得到一个数值上更稳定、计算上更易处理的目标（Zhang et al., 2024）。我们还可以看到：由于终端边缘固定，熵差是常数，目标仅依赖于路径相关的代价。由此得到的问题包含三个关键成分：速度场的二次代价 @@MI5c646672616331325c7c765c7c5e32@@；惩罚密度骤变的 Fisher 信息项；以及由增长惩罚 @@MI5c507369286729@@ 和「通过 @@MI28312b5c6c6f6720705f7429@@ 创生或销毁质量所引起的熵变」共同决定的增长率贡献。
<figure class="fig-block">
<img src="/images/sb-bridges/fig_13.webp" alt="图 13" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 13</span>分支 Schrödinger 桥问题。分支 Schrödinger 桥把经典表述推广为：把初始分布 @@MI5c70695f30@@ 输运到多个目标边缘 @@MI5c7b5c70695f7b542c6b7d5c7d5f7b6b3d317d5e4b@@。一条主轨迹从源分布出发，并以概率方式分叉为若干次级分支路径，每条分支由它自己的控制与增长动力学支配，以到达不同的终端分布。目标函数最小化所有分支上控制的加权动能，产生把单一源连接到多个目标模态的随机分支流。</figcaption>
</figure>

## 5.5 分支 Schrödinger 桥问题

与「沿概率质量的时间演化匹配多个相继边缘」这一问题正交的，是「匹配具有多个模态的复杂终端边缘分布 @@MI5c70695f543d5c70695f7b542c317d5c6f706c75735c63646f74735c6f706c75735c70695f7b542c4b7d@@」这一问题。在实践中，用标准 Schrödinger 桥把密度从初始分布 @@MI5c70695f30@@ 准确输运到多峰分布 @@MI5c70695f54@@ 会遇到若干挑战。

挑战之一是模式坍缩（mode collapse）：概率密度只集中在一个或少数几个终端模态上，从而遗漏了整个分布。为克服这一点，可以增加从初始分布采样的粒子数以提高发现每个终端模态的可能性；但这会增加计算代价，并且不能保证准确重建所有模态及其相对密度权重。此外，Schrödinger 桥不仅从终端分布中采样，还恢复分布之间能量最小的时域桥。对多峰目标分布而言，这一最优桥可以告诉我们分支时刻（branching times）与质量再分配的信息；然而，用标准 SB 方法有效地模拟它仍然颇具挑战。这正是分支 Schrödinger 桥问题（Tang et al., 2026）的动机所在——它使得在随机桥上对分支与质量再分配进行模拟成为可能，从而重建多峰的目标分布。

由于分支可以解释为概率质量从一条主分支向多条发散轨迹的非平衡流动，它可以被形式化为若干非平衡 Schrödinger 桥之和：质量从主分支中逐步耗尽，并被注入发散路径，最终流向多个终端模态。

**定义 5.15**（分支 Schrödinger 桥问题）考虑初始分布 @@MI5c70695f30@@ 与具有 @@MI4b@@ 个不同模态的终端分布 @@MI5c70695f543a3d5c70695f7b542c317d5c6f706c75735c63646f74735c6f706c75735c70695f7b542c4b7d@@，它们位于某个由状态代价 @@MI6328782c7429@@ 定义的势能景观之上。记每条分支的控制漂移为 @@MI5c7b755f6b28782c74295c7d5f7b6b3d307d5e4b@@，每条分支的增长率为 @@MI5c7b675f6b28782c74295c7d5f7b6b3d307d5e4b@@，每条分支的累积权重为 @@MI5c7b775f7b742c6b7d5c7d5f7b6b3d317d5e4b@@，分支 SB 问题寻求最优的控制与增长率集合 @@MI5c7b755e5c737461725f6b2c675e5c737461725f6b5c7d5f7b6b3d307d5e4b@@，使其求解如下最小化：

<div class="math-block">
$$
\begin{aligned}
\inf_{\{u_k,g_k\}_{k=0}^K}\int_0^T\Big\{&\mathbb E_{p_{t,0}}\left[\frac12\|u_0(X_{t,0},t)\|^2+c(X_{t,0},t)\right]w_{t,0}\\
&+\sum_{k=1}^K\mathbb E_{p_{t,k}}\left[\frac12\|u_k(X_{t,k},t)\|^2+c(X_{t,k},t)\right]w_{t,k}\Big\}dt
\end{aligned}
\tag{5.114}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}
dX_{t,k}=\left(f(X_{t,k},t)+\sigma_tu_k(X_{t,k},t)\right)dt+\sigma_t dB_t\\
X_0\sim\pi_0,\quad X_{T,k}\sim\pi_{T,k}\\
w_{0,k}=\delta_{k=0},\quad w_{T,k}=w^\star_{T,k}
\end{cases}
\tag{Branched SB Problem}
$$
</div>

其中主分支的权重为 @@MI775f7b742c307d3d312b5c696e745f305e74675f3028585f7b732c307d2c73296473@@，@@MI4b@@ 条次级分支的权重为 @@MI775f7b742c6b7d3d5c696e745f305e74675f6b28585f7b732c6b7d2c73296473@@。

当考虑所有分支上的总质量守恒这一设定时，我们可以对一切 @@MI745c696e5b302c545d@@ 加上约束 @@MI5c73756d5f7b6b3d307d5e4b775f7b742c6b7d3d31@@，它强制增长率之和为零，即 @@MI675f3028585f7b742c307d2c74292b5c73756d5f7b6b3d317d5e4b675f6b28585f7b742c6b7d2c74293d30@@。在这一设定下，从主分支流失的全部质量（此时增长率为负，@@MI675f303c30@@）都被再分配给次级分支，从而至少有一条分支具有正增长：@@MI5c657869737473206b2c5c20675f6b3e30@@。为得到（分支 SB 问题）的一个可处理形式，我们可以把问题重新表述为一个条件随机最优控制（CondSOC）问题——给定来自经验初始分布 @@MI5c70695f30@@ 与多峰终端分布 @@MI5c70695f54@@ 的有限样本集，该问题可以被可处理地求解。

**命题 5.16**（分支条件随机最优控制（Tang et al. (2026) 的命题 2））定义每条分支的端点条件密度为 @@MI705f7b742c6b7d28585f7b742c6b7d293a3d5c6d617468626220455f7b5c70695f7b302c542c6b7d7d5b705f7b742c6b7d28585f7b742c6b7d7c785f302c785f7b542c6b7d295d@@，其中 @@MI5c70695f7b302c542c6b7d@@ 是初始分布 @@MI5c70695f30@@ 与终端分布第 @@MI6b@@ 个模态 @@MI5c70695f7b542c6b7d@@ 之间的联合耦合。那么，求解定义 5.15 所定义的分支 SB 问题的最优控制漂移与增长项集合 @@MI5c7b755f6b2c675f6b5c7d5f7b6b3d307d5e4b@@，可以通过最小化如下定义的非平衡条件随机最优控制问题之和来得到：

<div class="math-block">
$$
\begin{aligned}
\inf_{\{u_k,g_k\}_{k=0}^K}\ &\mathbb E_{(x_0,x_{T,0})\sim\pi_{0,T,0}}\int_0^T\left\{\mathbb E_{p_{t|0,T,0}}\left[\frac12\|u_0(X_{t,0},t)\|^2+c(X_{t,0},t)\right]w_{t,0}\right\}dt\\
&+\sum_{k=1}^K\mathbb E_{(x_0,x_{T,k})\sim\pi_{0,T,k}}\int_0^T\left\{\mathbb E_{p_{t|0,T,k}}\left[\frac12\|u_k(X_{t,k},t)\|^2+c(X_{t,k},t)\right]w_{t,k}\right\}dt
\end{aligned}
\tag{5.115}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}
dX_{t,k}=\left(f(X_{t,k},t)+\sigma_tu_k(X_{t,k},t)\right)dt+\sigma_t dB_t\\
X_0=x_0,\quad X_{T,k}=x_{T,k}\\
w_{0,k}=\delta_{k=0},\quad w_{T,k}=w^\star_{T,k}
\end{cases}
$$
</div>

其中主分支的权重为 @@MI775f7b742c307d3d312b5c696e745f305e74675f3028585f7b732c307d2c73296473@@，@@MI4b@@ 条次级分支的权重为 @@MI775f7b742c6b7d3d5c696e745f305e74675f6b28585f7b732c6b7d2c73296473@@。
**证明。** 为证明分支化的 CondSOC 问题求解定义 5.15 中的分支 SB 问题，我们首先把每条分支 @@MI6b@@ 定义为求解它自己的非平衡 SB 问题，即：

<div class="math-block">
$$
\inf_{u_k,g_k}\int_0^T\left\{\mathbb E_{p_{t,k}}\left[\frac12\|u_k(X_{t,k})\|^2+c(X_{t,k},t)\right]\left(w_{0,k}+\int_0^tg_{s,k}(X_{s,k})ds\right)\right\}dt
\tag{5.116}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}\partial_tp_{t,k}=-\nabla\cdot\left(p_{t,k}(f+\sigma_tu_k)\right)+\dfrac{\sigma_t^2}{2}\Delta p_{t,k}+g_kp_{t,k}\\ p_0=\pi_0,\quad p_{T,k}=\pi_{T,k}\end{cases}
\tag{5.117}
$$
</div>

现在，只需证明非平衡 CondSOC 问题之和满足所有分支上密度的全局 Fokker–Planck 方程，后者定义为：

<div class="math-block">
$$
\partial_tp_t(X_t)=-\nabla\cdot\left(p_t(X_t)(f+\sigma_tu_t)(X_t,t)\right)+\frac{\sigma_t^2}{2}\Delta p_t(X_t)
\tag{5.118}
$$
</div>

其中概率密度 @@MI705f74@@ 定义为时刻 @@MI74@@ 每条分支密度的加权和 @@MI705f7428585f74293a3d5c73756d5f7b6b3d307d5e4b775f7b742c6b7d705f7b742c6b7d28585f7429@@。为推导 @@MI705f74@@ 的 Fokker–Planck 方程，我们先对 @@MI74@@ 求导并应用链式法则，得到：

<div class="math-block">
$$
\begin{aligned}
\partial_tp_t&=\partial_t\left[\sum_{k=0}^Kw_{t,k}p_{t,k}\right]=\sum_{k=0}^K\Big[w_{t,k}\underbrace{(\partial_tp_{t,k})}_{\text{分支 FP}}+\underbrace{(\partial_tw_{t,k})}_{:=g_k(X_t)}p_{t,k}\Big]\\
&=\sum_{k=0}^K\left[w_{t,k}\left(-\nabla\cdot((f+\sigma_tu_k)p_{t,k})+\frac{\sigma_t^2}{2}\Delta p_{t,k}\right)+g_kp_{t,k}\right]\\
&=\sum_{k=0}^K\left[-w_{t,k}\nabla\cdot((f+\sigma_tu_k)p_{t,k})+w_{t,k}\frac{\sigma_t^2}{2}\Delta p_{t,k}+g_kp_{t,k}\right]\\
&=\underbrace{\sum_{k=0}^K\left(-w_{t,k}\nabla\cdot((f+\sigma_tu_k)p_{t,k})\right)}_{\text{散度}}+\underbrace{\sum_{k=0}^K w_{t,k}\frac{\sigma_t^2}{2}\Delta p_{t,k}}_{\text{扩散}}+\underbrace{\sum_{k=0}^K g_kp_{t,k}}_{\text{增长}}
\end{aligned}
\tag{5.119}
$$
</div>

首先，我们利用散度算子的线性性，把散度项改写为完整 Fokker–Planck 方程 (5.118) 的形式：

<div class="math-block">
$$
\begin{aligned}
\sum_{k=0}^K\left(-w_{t,k}\nabla\cdot((f+\sigma_tu_k)p_{t,k})\right)&=-\nabla\cdot\left(\sum_{k=0}^Kw_{t,k}p_{t,k}(f+\sigma_tu_k)\right)\\
&=-\nabla\cdot\left(f\sum_{k=0}^Kw_{t,k}p_{t,k}+\sigma_t\sum_{k=0}^Kw_{t,k}u_kp_{t,k}\right)\\
&=-\nabla\cdot\left(\left(f\,\underbrace{\frac{1}{p_t}\sum_{k=0}^Kw_{t,k}p_{t,k}}_{=1}+\sigma_t\underbrace{\frac{1}{p_t}\sum_{k=0}^Kw_{t,k}u_kp_{t,k}}_{:=u}\right)p_t\right)\\
&=-\nabla\cdot\left((f+\sigma_tu)p_t\right)
\end{aligned}
\tag{5.120}
$$
</div>

其中最后一个等号来自乘除 @@MI705f74@@。通过定义 @@MI753a3d5c64667261637b317d7b705f747d5c73756d5f7b6b3d307d5e4b775f7b742c6b7d755f6b705f7b742c6b7d@@，我们得到：总的控制漂移是各分支控制漂移的质量加权平均。这在理论上有其根据：在全局语境下，@@MI585f743d78@@ 处沿单条分支 @@MI6b@@ 的粒子的控制漂移 @@MI755f6b28585f742c7429@@ 应当按其位于分支 @@MI6b@@ 的概率 @@MI705f7b742c6b7d28585f7429@@ 以及该粒子自身的权重 @@MI775f7b742c6b7d28585f7429@@ 加权，并以该粒子在所有分支上的总概率 @@MI705f7428585f7429@@ 归一化。

接下来，我们利用 Laplacian 算子的线性性，把扩散项改写为完整分支 Fokker–Planck 方程的扩散项：

<div class="math-block">
$$
\sum_{k=0}^Kw_{t,k}\frac{\sigma_t^2}{2}\Delta p_{t,k}=\frac{\sigma_t^2}{2}\Delta\Big(\underbrace{\sum_{k=0}^Kw_{t,k}p_{t,k}}_{:=p_t}\Big)=\frac{\sigma_t^2}{2}\Delta p_t
\tag{5.121}
$$
</div>

最后，对于 (5.119) 中的增长项，我们观察到它正是每条分支上增长的加权和 @@MI5c73756d5f7b6b3d307d5e4b675f6b705f7b742c6b7d@@，在全局语境下并不改变粒子沿分支场的运动方向或运动本身。因此，(5.119) 中的三项都满足全局 Fokker–Planck 方程，证明完成。@@MI5c737175617265@@

这一推导让我们得以洞悉分支 Schrödinger 桥在全局动力学下的行为。我们观察到：即使每条分支按它自己的控制场与增长场演化，整个系统仍作为单一的随机过程演化，其概率密度是所有分支的加权叠加。从全局 Fokker–Planck 约束的角度看，分支并没有在粒子运动中引入额外的力或不连续性。相反，它诱导的是控制漂移的混合：任意状态处的有效漂移都是各分支专属控制的概率加权平均。
这解决了模式坍缩的挑战：每个模态都由它自己的控制漂移生成，并受到终端权重的约束，以确保正确的概率质量与分布得到重建。此外，支配系统动力学的势能函数 @@MI6328782c7429@@ 在最优的分支质量再分配处达到最小，使得求解定义 5.15 中分支 SB 问题的最优控制场与增长场 @@MI5c7b755e5c737461725f6b2c675f6b5c7d5f7b6b3d307d5e4b@@ 给出这样的分支轨迹及其相对权重：它们使重建终端分布所需的总能量最小。

## 5.6 分数 Schrödinger 桥问题

到目前为止，我们只考虑了由标准的 Markov Brownian 运动（BM）过程驱动的随机微分方程（SDE），其中 SDE 的每一步增量都与之前的所有步独立。这一表述是一种特定的设计选择，用以保证桥的解及相应漂移的可处理性。虽然这一选择通常已是一个足够的近似，但它忽略了复杂真实世界系统中固有的长程时间依赖的影响。

分数 Brownian 运动（fBM）是把标准 BM 推广到非无记忆过程的结果，其中每一步增量都依赖于之前的增量。这种依赖由 Hurst 指数（@@MI48@@）刻画，它决定动力学的粗糙度或路径正则性，以及长程依赖的强度。Hurst 指数 @@MI483d302e35@@ 时恢复标准 BM。

**定义 5.17**（分数 Brownian 运动（Lévy, 1963））给定标准的 @@MI64@@ 维 Brownian 运动（BM）@@MI28425f745c696e5c6d617468626220525e64295f7b745c696e5b302c545d7d@@，分数 BM（fBM）是对 BM 的历史做积分所定义的中心化高斯过程：

<div class="math-block">
$$
B^H_t:=\frac{1}{\Gamma\left(H+\frac12\right)}\int_0^t(t-s)^{H-\frac12}dB_s,\qquad t\ge0
\tag{5.122}
$$
</div>

其中 @@MI5c47616d6d61@@ 为 Gamma 函数，@@MI485c696e28302c3129@@ 为 Hurst 指数。

我们观察到：核 @@MI28742d73295e7b482d5c6672616331327d@@ 给 BM 注入了依赖时间的记忆——它给近期状态（@@MI735c617070726f782074@@）以很大的权重，给久远状态以很小的权重。当 @@MI483e5c667261633132@@ 时，增量呈正相关，从而产生更光滑的轨迹，其中每一步增量更可能接近前一步增量。当 @@MI483c5c667261633132@@ 时，增量呈负相关，从而产生更粗糙的轨迹，其中每一步增量倾向于撤销自身或回归均值。当 @@MI483d5c667261633132@@ 时，核退化为 @@MI28742d73295e7b482d5c6672616331327d3d31@@，从而恢复标准的 BM 过程。

由于依赖先前状态，fBM 不是 Markov 的，导致其漂移难以处理、难以模拟。为克服这一点，人们引入了 fBM 的 Markov 近似（Daems et al., 2023; Harms et al., 2019）：用 @@MI4b@@ 个 Ornstein–Uhlenbeck（OU）过程的加权和来近似 fBM——OU 过程是一类带有把过程拉回均值的恢复力的 Markov BM 过程。

**定义 5.18**（分数 Brownian 运动的 Markov 近似（Daems et al., 2023; Harms et al., 2019））给定 @@MI64@@ 维分数 Brownian 运动（fBM）@@MI28425e485f74295f7b745c696e5b302c545d7d@@，我们定义 Markov 近似 fBM（MA-fBM）@@MI285c68617420425e485f74295f7b745c696e5b302c545d7d@@ 为：

<div class="math-block">
$$
\hat B^H_t:=\sum_{k=1}^K\omega_kY^k_t,\qquad\omega_1,\ldots,\omega_K\in\mathbb R
\tag{5.123}
$$
</div>

其中 @@MI595e6b5f74@@ 表示 @@MI4b@@ 个 Ornstein–Uhlenbeck（OU）过程，形式为：

<div class="math-block">
$$
Y^k_t:=\int_0^te^{-\gamma_k(t-s)}dB_s,\qquad dY^k_t=-\gamma_kY^k_tdt+dB_t,\qquad k=1,\ldots,K
\tag{5.124}
$$
</div>

其中 @@MI5c7b5c67616d6d615f6b5c7d5f7b6b3d317d5e4b@@ 是均值回复系数，决定动力学被拉回均值的强度。为近似 fBM 动力学，取 @@MI5c67616d6d615f6b3a3d725e7b6b2d6e7d@@，其中 @@MI723e31@@、@@MI6e3d5c64667261637b4b2b317d7b327d@@，它产生一个由快回复与慢回复 OU 过程构成的对数均匀分布的时间网格。

直观地说，每个 OU 过程贡献一个指数记忆尺度：短记忆模态由强均值回复的 OU 过程（大 @@MI5c67616d6d615f6b@@）捕捉，长记忆模态由弱均值回复的 OU 过程（小 @@MI5c67616d6d615f6b@@）捕捉。为确定 MA-fBM 的最优有限系数集 @@MI5c7b5c6f6d6567615f6b5c7d5f7b6b3d317d5e4b@@，可以直接最小化真实 fBM 与 OU 近似之间在时间上的期望平方误差：

<div class="math-block">
$$
(\omega_1,\ldots,\omega_K)=\arg\min_{\omega_1,\ldots,\omega_K}\left\{\int_0^T\mathbb E_P\left[\left(B^H_t-\hat B^H_t\right)^2\right]dt\right\}
\tag{5.125}
$$
</div>

它给出一个 @@MI4c5e32285029@@ 最优的近似@@MI5e7b32347d@@。
@@MI5e7b32347d@@ 与 (Harms, 2019) 中的强路径收敛不同，该近似不产生强路径收敛，但在计算上更易处理。

由于 fBM 过程由缩放后的 fBM 过程决定（我们记作 @@MI5c74696c646520585f743a3d5c737172745c766172657073696c6f6e5c68617420425e485f74@@），并由 @@MI4b@@ 个近似 @@MI5c68617420425f74@@ 的 OU 过程 @@MI595f743a3d28595e315f742c5c6c646f74732c595e4b5f7429@@ 决定，我们定义完整的参考过程 @@MI51@@ 为 @@MI5a3a3d285c737172745c766172657073696c6f6e5c68617420425f742c595f7429@@，它服从如下 SDE：

<div class="math-block">
$$
Q:\quad dZ_t=FZ_tdt+\sigma_t dB_t
\tag{5.126}
$$
</div>

其中 @@MI465c696e5c6d617468626220525e7b64284b2b31295c74696d65732064284b2b31297d@@ 是编码状态 @@MI585f74@@ 与辅助 OU 过程 @@MI595f743a3d28595e315f742c5c6c646f74732c595e4b5f7429@@ 之间线性耦合的分块矩阵，@@MI5c7369676d615f74@@ 是扩散系数。

然而，我们观察到过程 @@MI5c74696c646520585f74@@ 单独并不是 Markov 的：若不知道 OU 过程，就无法从 @@MI5c74696c646520585f74@@ 预测下一个状态 @@MI5c74696c646520585f7b742b687d@@；因此只有完整的参考过程 @@MI5a5f743a3d285c74696c646520585f742c595e315f742c5c6c646f74732c595e4b5f7429@@ 才是 Markov 的。以 Markov 的 @@MI51@@ 作为参考过程，我们就可以推导 Markov 分数 Brownian 桥的形式——其中我们利用第 4.4 节描述的 Doob @@MI68@@-变换，把 @@MI5a5f74@@ 以端点边缘为条件。

**命题 5.19**（分数 Brownian 桥的 Markov 近似（Nobis et al., 2025））设 @@MI51@@ 为缩放后的分数 Brownian 运动的 Markov 增广 @@MI5a5f7b747c302c547d@@ 所诱导的参考路径测度，其参考动力学为：

<div class="math-block">
$$
dZ_{t|0,T}=FZ_{t|0,T}dt+\sigma_t dB_t
\tag{5.127}
$$
</div>

固定端点 @@MI585f303d785f30@@ 与 @@MI585f543d785f54@@，则把 @@MI51@@ 以这些端点约束为条件所得到的相应桥测度，由 @@MI51@@ 的 Doob @@MI68@@-变换定义，其中 @@MI68287a2c74293a3d535f7b547c747d28785f547c5a5f7b747c302c547d3d7a29@@；并且该分数 Brownian 桥的 Markov 近似满足如下 SDE：

<div class="math-block">
$$
dZ_{t|0,T}=\left(FZ_{t|0,T}+\sigma_t^2\nabla_z\log S_{T|t}(x_T|Z_{t|0,T}=z)\right)dt+\sigma_t dB_t
\tag{5.128}
$$
</div>

**证明。** 为证明这一点，我们利用第 4.4 节描述的 Doob @@MI68@@-变换，它定义一个端点条件函数 @@MI68287a2c7429@@。这里，我们把 @@MI683a5c6d617468626220525e7b64284b2b31297d5c74696d65735b302c545d5c746f5b302c315d@@ 定义为在增广路径测度 @@MI53@@ 下状态 @@MI585f543d785f54@@ 的端点概率，即：

<div class="math-block">
$$
h(z,t):=S_{T|t}(X_T=x_T|Z_t=z)\equiv S_{T|t}(x_T|z)
\tag{5.129}
$$
</div>

其中 @@MI535f7b547c747d285c63646f747c7a29@@ 是给定 @@MI7a@@ 时 @@MI585f54@@ 的条件密度。

现在，我们希望证明 @@MI535f7b547c747d28785f547c7a29@@ 满足第 4.4 节所定义的 @@MI68@@-函数的性质，这样就可以直接写出分数 Brownian 桥所对应的 SDE。首先，我们验证它满足定义一个合法倾斜函数的（鞅性质）：

<div class="math-block">
$$
h(z,t)=\int_{\mathbb R^d}S_{t+\Delta t|t}(Z_{t+\Delta t}=\tilde z|Z_t=z)h(\tilde z,t+\Delta t)d\tilde z
\tag{5.130}
$$
</div>

为推导 @@MI535f7b742b5c44656c746120747c747d285c74696c6465207a7c7a29@@ 的表达式，我们用 Bayes 规则分解 @@MI535f7b742b5c44656c746120747c742c547d285c74696c6465207a7c7a2c785f5429@@，并利用 Markov 性质 @@MI535f7b547c742c742b5c44656c746120747d28785f547c7a2c5c74696c6465207a293d535f7b547c742b5c44656c746120747d28785f547c5c74696c6465207a29@@，得到：

<div class="math-block">
$$
\begin{aligned}
S_{t+\Delta t|t,T}(\tilde z|z,x_T)&=\frac{S_{T|t,t+\Delta t}(x_T|z,\tilde z)S_{t+\Delta t|t}(\tilde z|z)}{S_{T|t}(x_T|z)}=\frac{S_{T|t+\Delta t}(x_T|\tilde z)S_{t+\Delta t|t}(\tilde z|z)}{S_{T|t}(x_T|z)}\\
\Longrightarrow\quad S_{t+\Delta t|t}(\tilde z|z)&=S_{t+\Delta t|t,T}(\tilde z|z,x_T)\frac{S_{T|t}(x_T|z)}{S_{T|t+\Delta t}(x_T|\tilde z)}=S_{t+\Delta t|t,T}(\tilde z|z,x_T)\frac{h(z,t)}{h(\tilde z,t+\Delta t)}
\end{aligned}
\tag{5.131}
$$
</div>

其中最后一个等号代入了 @@MI68287a2c7429@@ 与 @@MI68285c74696c6465207a2c742b5c44656c7461207429@@ 的定义。现在，把 (5.131) 代入 (5.130)，我们得到：

<div class="math-block">
$$
\begin{aligned}
h(z,t)&=\int_{\mathbb R^d}S_{t+\Delta t|t}(Z_{t+\Delta t}=\tilde z|Z_t=z)h(\tilde z,t+\Delta t)d\tilde z\\
&=\int_{\mathbb R^d}S_{t+\Delta t|t,T}(\tilde z|z,x_T)\frac{h(z,t)}{h(\tilde z,t+\Delta t)}h(\tilde z,t+\Delta t)d\tilde z\\
&=h(z,t)\underbrace{\int_{\mathbb R^d}S_{t+\Delta t|t,T}(\tilde z|z,x_T)d\tilde z}_{=1}=h(z,t)
\end{aligned}
\tag{5.132}
$$
</div>

这意味着 @@MI68287a2c74293a3d535f7b547c747d28785f547c7a29@@ 是一个合法的倾斜函数；于是由命题 4.7 与参考 SDE (5.126)，分数 Brownian 桥的 SDE 可以写为：

<div class="math-block">
$$
dZ_{t|0,T}=\left(FZ_{t|0,T}+\sigma_t^2\nabla_z\log S_{T|t}(x_T|Z_{t|0,T}=z)\right)dt+\sigma_t dB_t
\tag{5.133}
$$
</div>

从而完成了分数 Brownian 桥的证明。@@MI5c737175617265@@

我们可以通过下面的引理推导出 @@MI5c6e61626c615f7a5c6c6f6720535f7b547c747d28785f547c5a5f7b747c302c547d3d7a29@@ 的显式形式，它恰好是高斯型的。

**引理 5.20**（分数 Brownian 桥的高斯形式）分数 Brownian 桥具有高斯转移密度 @@MI535f7b742b5c44656c746120747c747d285c63646f747c7a29@@。以终端状态 @@MI5c74696c646520585f543d785f54@@ 为条件，对数密度的梯度具有如下形式：

<div class="math-block">
$$
\nabla_z\log S_{T|t}(x_T|z)=\left[\nabla_z\log S^1_{T|t}(x_T|z),\ldots,\nabla_z\log S^d_{T|t}(x_T|z)\right]
\tag{5.134}
$$
</div>

其中对每个 @@MI695c696e5c7b312c5c6c646f74732c645c7d@@，有：

<div class="math-block">
$$
\nabla_z\log S^i_{T|t}(x_T|z)=[1,\omega_1\zeta_1(t,T),\ldots,\omega_K\zeta_K(t,T)]^\top\frac{x^i_T-\mu^i_{T|t}(z)}{\sigma^2_{T|t}}
\tag{5.135}
$$
</div>

其中条件均值 @@MI5c6d755f7b547c747d@@ 与协方差 @@MI5c7369676d615e325f7b547c747d@@ 为：

<div class="math-block">
$$
\mu_{T|t}(z)=x+\sum_{k=1}^K\omega_ky_k\zeta_k(t,T),\qquad\sigma^2_{T|t}(z)=\varepsilon\sum_{k=1}^K\sum_{\ell=1}^K\frac{\omega_k\omega_\ell}{\gamma_k+\gamma_\ell}\left(1-e^{-(1-t)(\gamma_k+\gamma_\ell)}\right)
\tag{5.136}
$$
</div>

其中 @@MI7a3d28795f312c5c6c646f74732c795f4b29@@ 是 OU 过程的状态。
**证明。** 首先，我们回顾 Markov 近似分数 BM 过程的定义——它由状态 @@MI585f74@@ 和 OU 随机变量 @@MI28595e315f742c5c6c646f74732c595e4b5f7429@@ 给出：

<div class="math-block">
$$
\tilde X_t:=\sqrt\varepsilon\sum_{k=1}^K\omega_kY^k_t,\qquad dY^k_t=-\gamma_kY^k_tdt+dB_t
\tag{5.137}
$$
</div>

两者结合给出时间演化 @@MI645c74696c646520585f74@@ 的表达式：

<div class="math-block">
$$
d\tilde X_t=\sqrt\varepsilon\sum_{k=1}^K\omega_kdY^k_t=\sqrt\varepsilon\sum_{k=1}^K\omega_k(-\gamma_kY^k_tdt+dB_t)=-\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_kY^k_tdt+\sqrt\varepsilon\sum_{k=1}^K\omega_kdB_t
\tag{5.138}
$$
</div>

现在，我们希望通过积分 @@MI5c696e745f305e7b742b5c44656c746120747d@@ 推导下一状态 @@MI5c74696c646520585f7b742b5c44656c746120747d@@ 的表达式，得到：

<div class="math-block">
$$
\tilde X_{t+\Delta t}:=\int_0^{t+\Delta t}\left(-\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_kY^k_rdr+\sqrt\varepsilon\sum_{k=1}^K\omega_kdB_r\right)=-\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_k\int_0^{t+\Delta t}Y^k_rdr+\sqrt\varepsilon\sum_{k=1}^K\omega_kB_{t+\Delta t}
\tag{5.139}
$$
</div>

把积分拆成 @@MI5c696e745f305e7b742b5c44656c746120747d3d5c696e745f305e742b5c696e745f745e7b742b5c44656c746120747d@@，并把 Brownian 增量写成 @@MI425f7b742b5c44656c746120747d3d425f742b28425f7b742b5c44656c746120747d2d425f7429@@，我们有：

<div class="math-block">
$$
\tilde X_{t+\Delta t}=\underbrace{\sqrt\varepsilon\left(-\sum_{k=1}^K\omega_k\gamma_k\int_0^tY^k_rdr+\sum_{k=1}^K\omega_kB_t\right)}_{=\hat B^H_t}-\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_k\int_t^{t+\Delta t}Y^k_rdr+\sqrt\varepsilon\sum_{k=1}^K\omega_k(B_{t+\Delta t}-B_t)
\tag{5.140}
$$
</div>

利用 (5.124) 中的定义展开 @@MI595e6b5f72@@，我们有：

<div class="math-block">
$$
\begin{aligned}
Y^k_r&=\int_0^re^{-\gamma_k(r-s)}dB_s=\int_0^te^{-\gamma_k(r-s)}dB_s+\int_t^re^{-\gamma_k(r-s)}dB_s\\
&=\int_0^te^{-\gamma_k(r-t)}e^{-\gamma_k(t-s)}dB_s+\int_t^re^{-\gamma_k(r-s)}dB_s=e^{-\gamma_k(r-t)}\underbrace{\int_0^te^{-\gamma_k(t-s)}dB_s}_{=:Y^k_t}+\int_t^re^{-\gamma_k(r-s)}dB_s\\
&=e^{-\gamma_k(r-t)}Y^k_t+\int_t^re^{-\gamma_k(r-s)}dB_s
\end{aligned}
\tag{5.141}
$$
</div>

把它代回 (5.140) 并应用随机 Fubini 定理（Harms et al., 2019），我们得到：

<div class="math-block">
$$
\begin{aligned}
\tilde X_{t+\Delta t}&=\sqrt\varepsilon\hat B_t+\sqrt\varepsilon\sum_{k=1}^K\omega_k\left[-\gamma_k\int_t^{t+\Delta t}\left(e^{-\gamma_k(r-t)}Y^k_t+\int_t^re^{-\gamma_k(r-s)}dB_s\right)dr+(B_{t+\Delta t}-B_t)\right]\\
&=\underbrace{\sqrt\varepsilon\hat B_t}_{=:\tilde X_t}+\sqrt\varepsilon\sum_{k=1}^K\omega_k\Bigg[-\gamma_k\Bigg(Y^k_t\underbrace{\int_t^{t+\Delta t}e^{-\gamma_k(r-t)}dr}_{=\int_0^{\Delta t}e^{-\gamma_ks}ds=\gamma_k^{-1}(1-e^{-\gamma_k\Delta t})}\\
&\qquad\qquad\qquad\qquad\qquad\qquad+\underbrace{\int_t^{t+\Delta t}\int_t^re^{-\gamma_k(r-s)}dB_sdr}_{\int_t^{t+\Delta t}\int_t^r(\cdot)\,dB_sdr=\int_t^{t+\Delta t}\int_s^{t+\Delta t}(\cdot)\,drdB_s}\Bigg)+(B_{t+\Delta t}-B_t)\Bigg]\\
&=\tilde X_t+\sqrt\varepsilon\sum_{k=1}^K\omega_k\left[-(1-e^{-\gamma_k\Delta t})Y^k_t-\gamma_k\int_t^{t+\Delta t}\int_s^{t+\Delta t}e^{-\gamma_k(r-s)}dr\,dB_s+\int_t^{t+\Delta t}dB_s\right]\\
&=\tilde X_t+\sqrt\varepsilon\sum_{k=1}^K\omega_k\left[(e^{-\gamma_k\Delta t}-1)Y^k_t+\gamma_k\int_t^{t+\Delta t}\left(\underbrace{-\int_s^{t+\Delta t}e^{-\gamma_k(r-s)}dr}_{=1-e^{-\gamma_k(t+\Delta t-s)}}+1\right)dB_s\right]\\
&=\tilde X_t+\sqrt\varepsilon\sum_{k=1}^K\omega_k\left[(e^{-\gamma_k\Delta t}-1)Y^k_t+\gamma_k\int_t^{t+\Delta t}e^{-\gamma_k(t+\Delta t-s)}dB_s\right]\\
&=\tilde X_t+\sum_{k=1}^K\omega_kY^k_t\underbrace{\sqrt\varepsilon(e^{-\gamma_k\Delta t}-1)}_{=:\zeta(t,t+\Delta t)}+\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_k\int_t^{t+\Delta t}e^{-\gamma_k(t+\Delta t-s)}dB_s\\
&=\tilde X_t+\sum_{k=1}^K\omega_kY^k_t\zeta(t,t+\Delta t)+\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_k\int_t^{t+\Delta t}e^{-\gamma_k(t+\Delta t-s)}dB_s
\end{aligned}
\tag{5.142}
$$
</div>
为推导条件均值 @@MI5c6d755f7b547c747d287a29@@ 与协方差 @@MI5c7369676d615e325f7b547c747d@@，我们在 (5.142) 中取 @@MI5c44656c746120743d542d74@@，得到：

<div class="math-block">
$$
\tilde X_T=\tilde X_t+\sum_{k=1}^K\omega_kY^k_t\zeta(t,T)+\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_k\int_t^Te^{-\gamma_k(T-s)}dB_s
\tag{5.143}
$$
</div>

定义 @@MI5a5f743a3d285c74696c646520585f742c595e315f742c5c6c646f74732c595e4b5f7429@@，则给定实现 @@MI7a3d28782c795f312c5c6c646f74732c795f4b29@@ 时的条件均值为：

<div class="math-block">
$$
\mu_{T|t}(z):=\mathbb E[\tilde X_T|Z_t=z]=x+\sum_{k=1}^K\omega_ky_k\zeta(t,T)
\tag{5.144}
$$
</div>

其中随机积分在条件期望下消失。为计算条件方差 @@MI5c7369676d615e325f7b547c747d3a3d5c6d617468726d7b5661727d285c74696c646520585f547c5a5f7429@@，令 @@MI495f6b3d5c696e745f745e54655e7b2d5c67616d6d615f6b28542d73297d6473@@ 并展开：

<div class="math-block">
$$
\sigma^2_{T|t}:=\mathrm{Var}(\tilde X_T|Z_t)=\mathrm{Var}\left(\sqrt\varepsilon\sum_{k=1}^K\omega_k\gamma_kI_k\right)=\varepsilon\mathrm{Var}\left(\sum_{k=1}^K\omega_k\gamma_kI_k\right)=\varepsilon\sum_{k=1}^K\sum_{\ell=1}^K\omega_k\omega_\ell\mathrm{Cov}(I_k,I_\ell)
\tag{5.145}
$$
</div>

利用 Itô 等距，它表明 Itô 积分的协方差可以合并为：

<div class="math-block">
$$
\begin{aligned}
\mathrm{Cov}(I_k,I_\ell)&=\mathrm{Cov}\left(\int_t^Te^{-\gamma_k(T-s)}ds,\int_t^Te^{-\gamma_\ell(T-s)}ds\right)=\int_t^Te^{-\gamma_k(T-s)}e^{-\gamma_\ell(T-s)}ds\\
&=\int_t^Te^{-(\gamma_k+\gamma_\ell)(T-s)}ds=\int_0^{T-t}e^{-(\gamma_k+\gamma_\ell)r}dr=\frac{1-e^{-(\gamma_k+\gamma_\ell)(T-t)}}{\gamma_k+\gamma_\ell}
\end{aligned}
\tag{5.146}
$$
</div>

由此我们可以推导出条件协方差的最终表达式：

<div class="math-block">
$$
\sigma^2_{T|t}=\varepsilon\sum_{k=1}^K\sum_{\ell=1}^K\omega_k\omega_\ell\frac{1-e^{-(\gamma_k+\gamma_\ell)(T-t)}}{\gamma_k+\gamma_\ell}=\varepsilon\sum_{k,\ell=1}^K\frac{\omega_k\omega_\ell}{\gamma_k+\gamma_\ell}\left(1-e^{-(\gamma_k+\gamma_\ell)(T-t)}\right)
\tag{5.147}
$$
</div>

因此，我们已经证明 @@MI5c74696c646520585f547c285a5f743d7a295c73696d20535f7b547c747d28785f547c7a293d5c6d61746863616c204e285c6d755f7b547c747d287a292c5c7369676d615e325f7b547c747d29@@。我们对 @@MI785f54@@ 的第 @@MI69@@ 个维度计算对数密度的梯度 @@MI5c6e61626c615f7a5c6c6f6720535e695f7b547c747d28785f547c7a29@@：

<div class="math-block">
$$
\begin{aligned}
\nabla_z\log S^i_{T|t}(x_T|z)&=\nabla_z\log\left(\frac{1}{\sqrt{2\pi\sigma^2_{T|t}}}\exp\left(-\frac{(x^i_T-\mu^i_{T|t}(z))^2}{2\sigma^2_{T|t}}\right)\right)\\
&=\nabla_z\left(-\frac{(x^i_T-\mu^i_{T|t}(z))^2}{2\sigma^2_{T|t}}+C\right)=\frac{x^i_T-\mu^i_{T|t}(z)}{\sigma^2_{T|t}}\nabla_z\mu^i_{T|t}(z)
\end{aligned}
\tag{5.148}
$$
</div>

其中最后一个等号来自链式法则，因为只有 @@MI5c6d755f7b547c747d287a29@@ 依赖于 @@MI7a@@。给定 @@MI7a3a3d28782c795f312c5c6c646f74732c795f4b29@@ 以及我们在 (5.144) 中对 @@MI5c6d755f7b547c747d287a29@@ 的定义，该梯度展开为：

<div class="math-block">
$$
\begin{aligned}
\nabla_z\log S^i_{T|t}(x_T|z)&=\frac{x^i_T-\mu_{T|t}(z)}{\sigma^2_{T|t}}\nabla_z\mu^i_{T|t}(z)\\
&=\frac{x^i_T-\mu^i_{T|t}(z)}{\sigma^2_{T|t}}\left[\frac{\partial\mu^i_{T|t}}{\partial x^i},\frac{\partial\mu^i_{T|t}}{\partial y^i_1},\ldots,\frac{\partial\mu^i_{T|t}}{\partial y^i_K}\right]^\top\\
&=[1,\omega_1\zeta_1(t,T),\ldots,\omega_K\zeta_K(t,T)]^\top\frac{x^i_T-\mu^i_{T|t}(z)}{\sigma^2_{T|t}}
\end{aligned}
\tag{5.149}
$$
</div>

它恰好就是引理中定义的 @@MI68@@-函数的对数梯度的形式。@@MI5c737175617265@@
现在，我们可以把它代入 (5.133) 中分数 Brownian 桥的 SDE，得到其完整形式：

<div class="math-block">
$$
dZ_{t|0,T}=\left(FZ_{t|0,T}+\sigma_t^2u(Z_{t|0,T},t)\right)dt+\sigma_t dB_t
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}
u(Z_{t|0,T},t)=[u^1(Z_{t|0,T},t),\ldots,u^d(Z_{t|0,T},t)]\\
u^i(Z_{t|0,T},t)=\nabla_z\log S^i_{T|t}(x_T|z)=[1,\omega_1\zeta_1(t,T),\ldots,\omega_K\zeta_K(t,T)]^\top\dfrac{x^i_T-\mu^i_{T|t}(z)}{\sigma^2_{T|t}}
\end{cases}
\tag{5.150}
$$
</div>

借助 MA-fBM 近似有限维的 Markov 提升，我们推导出了给定 @@MI5a5f74@@ 时 @@MI5c74696c646520585f54@@ 的显式条件分布：它仍然是高斯分布，均值是仿射的、方差依赖时间，并且其 @@MI68@@-函数可以闭式求得。边缘过程 @@MI585f74@@ 的非 Markov 特性，通过 MA-fBM 的有限维 Markov 近似，为把长程时间相关性纳入生成式随机动力学提供了一条有原则的途径。因此，这一框架把经典的 Schrödinger 桥问题推广到了无记忆动力学之外的设定，并为学习物理上真实的长程依赖提供了一条数学上可处理的途径。

## 5.7 第 5 节结语

在本节中，我们扩展了动态 Schrödinger 桥问题的理论，使其覆盖更广泛的约束与问题设定。我们从高斯 SB 问题出发，证明它存在闭式解，且该解属于高斯 Markov 过程类。随后我们引入了广义 SB 问题，它把经典表述扩展到带平均场相互作用的系统——其中单个粒子的动力学依赖演化中的总体分布。

接下来，我们探讨了在更复杂设定下出现的 SB 框架的若干重要扩展，包括：多边缘 SB 问题，它纳入多个中间边缘约束；非平衡 SB 问题，它允许沿传输轨迹创生或销毁质量；以及分支 SB 问题，它刻画随机轨迹分叉流向多个终端模态的情形。最后，我们考虑了由分数 Brownian 运动驱动的另一类随机过程，由此得到分数 SB 问题的表述。

这些扩展展现了 Schrödinger 桥框架在描述各类复杂随机系统时所具有的巨大灵活性。在介绍了 SB 问题静态表述与动态表述的理论基础、以及它们向多样约束与动力学的扩展之后，我们现在已经准备好深入现代生成建模框架——这些框架利用 Schrödinger 桥理论为高维数据构造可扩展的算法。
