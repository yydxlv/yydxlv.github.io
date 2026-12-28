---
title: "薛定谔桥基础 第 4 章：构造 Schrödinger 桥"
date: 2026-12-29 10:04:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 4 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch3-optimal-control/)　·　[下一章](/2026/12/29/sb-ch5-variations/)

Schrödinger 桥问题给出了两个边缘分布之间最优随机输运的变分刻画，但仅凭这一提法，并不能立刻看出这类桥在实践中如何构造。本节从抽象的提法出发，探讨若干互补的机制，用于在给定的端点分布之间构造随机桥。

我们首先把 Schrödinger 桥解释为条件桥的混合（第 4.1 节），这给出一种直观的逐路径构造。接着研究时间反演（第 4.2 节）以及由此得到的前向–后向 SDE 表示（第 4.3 节），揭示漂移修正如何由演化中分布的 score 产生。然后介绍 Doob h-变换（第 4.4 节）这种用于施加端点约束的测度变换构造，并给出基于 Markov 投影与 reciprocal 投影的解释（第 4.5 节）——把它们看作路径空间中熵最小的投影。最后，把这些思想与随机插值框架（第 4.6 节）联系起来，后者为现代生成建模中使用的桥提供了实用的参数化方式。

本节从头到尾都会轻微滥用记号：把路径测度下从时刻 @@MI74@@ 的 @@MI585f74@@ 到更晚时刻 @@MI5c7461755c67652074@@ 的 @@MI585f5c746175@@ 的转移密度记为 @@MI505f7b5c7461755c6d696420747d28785f5c7461755c6d696420785f7429@@，或等价地记为 @@MI505f7b5c7461755c6d696420747d28585f5c7461753d785f5c7461755c6d696420585f743d785f7429@@。例如，参考测度 @@MI51@@ 下从时刻 @@MI74@@ 的 @@MI78@@ 到时刻 @@MI54@@ 的 @@MI785f54@@ 的转移密度记为 @@MI515f7b545c6d696420747d28785f545c6d69642078293d5128585f543d785f545c6d696420585f743d7829@@。

## 4.1 条件桥的混合

理解 Schrödinger 桥结构的一条有效途径是端点条件化。我们不必把桥看作单个全局随机过程，而可以把它解释为参考过程 @@MI51@@ 下一族条件桥的混合：这些条件桥连接的是从耦合 @@MI5c70695f7b302c547d@@ 中抽取的特定端点对 @@MI28785f302c785f5429@@。每个条件桥描述参考动力学在固定端点条件下的路径分布；当以求解静态 Schrödinger 桥问题的最优耦合 @@MI5c70695e5c737461725f7b302c547d@@ 为条件时，得到的正是最优 Schrödinger 桥。

**命题 4.1**（端点条件桥的混合）考虑参考过程为 @@MI51@@、边缘约束为 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 的动态 SB 问题，其定义为：

<div class="math-block">
$$
P^\star=\operatorname*{arg\,min}_{P^u}\left\{\operatorname{KL}\left(P^u\|Q\right):\ P^u_0=\pi_0,\ P^u_T=\pi_T\right\}
\tag{4.1}
$$
</div>

那么，唯一的最小化子 @@MI505e5c73746172@@ 可以写成端点条件桥 @@MI51285c63646f745c6d696420785f302c785f5429@@ 的混合：

<div class="math-block">
$$
P^\star(X_{0:T})=\int Q(X_{0:T}\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)
\tag{Mixture of Bridges}
$$
</div>

其中 @@MI5c70695e5c737461725f7b302c547d@@ 是求解静态 Schrödinger 桥问题的最优耦合，其参考耦合定义为参考过程的端点分布 @@MI515f7b302c547d@@：

<div class="math-block">
$$
\pi^\star_{0,T}=\operatorname*{arg\,min}_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)}\operatorname{KL}(\pi_{0,T}\|Q_{0,T})
\tag{4.2}
$$
</div>

**证明。** 由全概率公式，可以把参考路径测度 @@MI51@@ 分解为：

<div class="math-block">
$$
Q(X_{0:T})=Q(X_{0:T}\mid X_0=x_0,X_T=x_T)\,Q_{0,T}(x_0,x_T)
\tag{4.3}
$$
</div>

按定义，参考过程的条件分布 @@MI51285c63646f745c6d696420785f302c785f5429@@ 就是连接 @@MI785f30@@ 与 @@MI785f54@@ 的桥。类似地，对端点分布为 @@MI505f7b302c547d5c65717569765c70695f7b302c547d@@ 的任意候选路径测度 @@MI505e75@@，可以分解为：

<div class="math-block">
$$
P(X_{0:T})=P(X_{0:T}\mid X_0=x_0,X_T=x_T)\,\pi_{0,T}(x_0,x_T)
\tag{4.4}
$$
</div>

应用（KL 散度链式法则），可以把动态 SB 目标拆成端点耦合的 KL 散度与端点条件路径分布之间的条件 KL 散度两部分：

<div class="math-block">
$$
\operatorname{KL}(P^u\|Q)=\underbrace{\operatorname{KL}(\pi_{0,T}\|Q_{0,T})}_{(\star)}+E_{(x_0,x_T)\sim\pi_{0,T}}\Big[\underbrace{\operatorname{KL}\big(P(\cdot\mid x_0,x_T)\|Q(\cdot\mid x_0,x_T)\big)}_{(\diamond)}\Big]
\tag{4.5}
$$
</div>

显然，对任意固定的端点分布 @@MI5c70695f7b302c547d@@，@@MI285c6469616d6f6e6429@@ 在 @@MI50285c63646f745c6d696420785f302c785f54293d51285c63646f745c6d696420785f302c785f5429@@ 时取到最小值，且此时该 KL 为零。因此，在满足 @@MI50285c63646f745c6d696420785f302c785f54293d51285c63646f745c6d696420785f302c785f5429@@ 的受限路径测度空间上求解动态 SB，就归结为求解静态 SB 问题，从而得到最优端点分布：

<div class="math-block">
$$
\pi^\star_{0,T}=\operatorname*{arg\,min}_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)}\operatorname{KL}(\pi_{0,T}\|Q_{0,T})
\tag{4.6}
$$
</div>

既然已证明最优 @@MI505e5c73746172@@ 满足 @@MI505e5c73746172285c63646f745c6d696420785f302c785f54293d51285c63646f745c6d696420785f302c785f5429@@ 且 @@MI505e5c737461725f7b302c547d3d5c70695e5c737461725f7b302c547d@@，便可断定最小化子由下式给出：

<div class="math-block">
$$
P^\star(X_{0:T})=\int Q(X_{0:T}\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)
\tag{4.7}
$$
</div>

其唯一性由命题 1.9 中静态 SB 问题唯一性的证明给出。@@MI5c737175617265@@

我们指出，这一结果是 Föllmer (2006) 结论的推广：当参考过程为纯 Brownian 过程时，动态 SB 问题的解是端点条件 Brownian 桥的混合，权重由带二次输运代价的熵正则 OT 计划给出。

**推论 4.2**（Brownian 桥的混合（Föllmer (2006)））考虑动态 SB 问题，其参考过程为 Brownian 过程 @@MI513a5c2064585f743d5c7369676d615f745c2c64425f74@@，边缘约束为 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@。那么，唯一的最小化子 @@MI505e5c73746172@@ 可以写成端点条件 Brownian 桥 @@MI51285c63646f745c6d696420785f302c785f5429@@ 的混合：

<div class="math-block">
$$
P^\star(X_{0:T})=\int Q(X_{0:T}\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)
\tag{Mixture of Brownian Bridges}
$$
</div>

其中 @@MI5c70695e5c737461725f7b302c547d@@ 求解二次状态代价 @@MI6328782c79293a3d5c7c782d795c7c5e32@@ 的（熵正则 OT 问题）。

（动态 SB 问题）的这种因子化定义，可以用来定义一个基于条件随机最优控制的可处理目标：它从最优边缘律 @@MI5c70695e5c737461725f7b302c547d@@ 中采样端点对，并优化插值的受控动力学，使其与参考漂移之间的 KL 散度最小。

**命题 4.3**（条件随机最优控制（Liu et al. (2023a) 中的命题 2））考虑受控路径测度 @@MI505e75@@，其边缘密度 @@MI705f74@@ 可以分解为 @@MI705f742878293d5c696e7420705f7428785c6d696420785f302c785f54295c2c5c70695f7b302c547d2864785f302c64785f5429@@。给定求解以 @@MI515f7b302c547d@@ 为参考分布的静态 SB 问题的最优端点分布 @@MI5c70695e5c737461725f7b302c547d@@，动态 SB 问题的目标便分解为一族条件随机最优控制问题，其端点采自 @@MI5c70695e5c737461725f7b302c547d@@：

<div class="math-block">
$$
\begin{aligned}
&\inf_u\ E_{\pi^\star_{0,T}(dx_0,dx_T)}\int_0^T E_{p_t(\cdot\mid x_0,x_T)}\Big[\frac12\|u(X_t,t\mid x_0,x_T)\|^2\Big]dt\\
&\text{s.t.}\quad dX_t=(f(X_t,t)+\sigma_t u(X_t,t\mid x_0,x_T))\,dt+\sigma_t\,dB_t
\end{aligned}
\tag{Conditional SOC Objective}
$$
</div>

**证明。** 回忆带 Fokker–Planck 约束的动态 SB 问题：

<div class="math-block">
$$
\inf_u\int_0^T E_{p_t}\Big[\frac12\|u(X_t,t)\|^2\Big]dt\quad\text{s.t.}\quad
\begin{cases}
\partial_t p_t=-\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x)\big)+\dfrac{\sigma_t^2}{2}\Delta p_t(x)\\[4pt]
p_0=\pi_0,\quad p_T=\pi_T
\end{cases}
\tag{4.8}
$$
</div>

**第 1 步：分解最小化目标。** 设 @@MI5c70695e5c737461725f7b302c547d@@ 为求解以 @@MI515f7b302c547d@@ 为参考端点分布的静态 SB 问题的最优端点耦合。于是边缘密度 @@MI705f74@@ 可以分解为：

<div class="math-block">
$$
p^\star_t(x)=\int p_t(x\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)
\tag{4.9}
$$
</div>

在温和的正则性假设下（允许使用 Leibniz 法则、Fubini 定理与积分号下求导¹³），可以把最优端点分布 @@MI5c70695e5c737461725f7b302c547d@@ 从积分中分离出来、以端点为条件，并把目标分解为：

<div class="math-block">
$$
\begin{aligned}
\int_0^T E_{p_t}\Big[\frac12\|u(X_t,t)\|^2\Big]dt
&=\int_0^T E_{\pi^\star_{0,T}}\Big[E_{p_t(\cdot\mid x_0,x_T)}\Big[\frac12\|u(X_t,t\mid x_0,x_T)\|^2\Big]\Big]dt &&\text{（全期望公式）}\\
&=E_{\pi^\star_{0,T}}\Big[\int_0^T E_{p_t(\cdot\mid x_0,x_T)}\Big[\frac12\|u(X_t,t\mid x_0,x_T)\|^2\Big]dt\Big] &&\text{（Fubini 定理）}
\end{aligned}
$$
</div>

这就还原出（条件 SOC 目标）中的条件 SOC 目标。

¹³ 我们假设标准的正则性条件：它们保证期望与时间积分可以互换，且积分号下求导合法。对具有光滑漂移与非退化扩散系数的扩散过程，这类条件通常满足。

**第 2 步：推导条件 Fokker–Planck 约束。** 还需要证明条件动力学 @@MI705f74285c63646f745c6d696420785f302c785f5429@@ 满足条件 Fokker–Planck 约束。为此，把 (4.9) 中对 @@MI705e5c737461725f74@@ 的分解代入 Fokker–Planck 约束的每一项。该约束写作：

<div class="math-block">
$$
\underbrace{\partial_t p_t(x)}_{(\star)}=-\underbrace{\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x)\big)}_{(\diamond)}+\underbrace{\frac{\sigma_t^2}{2}\Delta p_t(x)}_{(\diamond\!\diamond)}
\tag{4.10}
$$
</div>

首先，时间导数项 @@MI285c7374617229@@ 可以写成关于最优耦合的期望：

<div class="math-block">
$$
\begin{aligned}
\partial_t p_t(x)
&=\partial_t\int p_t(x\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)=\int\big[\partial_t p_t(x\mid x_0,x_T)\big]\,\pi^\star_{0,T}(dx_0,dx_T)\\
&=E_{\pi^\star_{0,T}}\big[\partial_t p_t(x\mid x_0,x_T)\big]
\end{aligned}
\tag{4.11}
$$
</div>

其中积分可以提到外面，是因为 @@MI5c70695e5c737461725f7b302c547d@@ 不依赖时间。接下来改写散度项 @@MI285c6469616d6f6e6429@@：

<div class="math-block">
$$
\begin{aligned}
\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x)\big)
&=\nabla\cdot\Big((f(x,t)+\sigma_t u(x,t))\int p_t(x\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)\Big)\\
&=\nabla\cdot\Big(\int (f(x,t)+\sigma_t u(x,t))p_t(x\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)\Big)\qquad\text{（积分的线性性）}\\
&=\int\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x\mid x_0,x_T)\big)\,\pi^\star_{0,T}(dx_0,dx_T)\qquad\text{（Leibniz 法则）}\\
&=E_{\pi^\star_{0,T}}\Big[\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x\mid x_0,x_T)\big)\Big]
\end{aligned}
\tag{4.12}
$$
</div>

最后，把 Laplacian 项 @@MI285c6469616d6f6e645c215c6469616d6f6e6429@@ 也写成关于最优耦合的期望：

<div class="math-block">
$$
\begin{aligned}
\Delta p_t(x)=\nabla\cdot\nabla p_t(x)
&=\nabla\cdot\nabla\Big(\int p_t(x\mid x_0,x_T)\,\pi^\star_{0,T}(dx_0,dx_T)\Big)\\
&=\int\big(\nabla\cdot\nabla p_t(x\mid x_0,x_T)\big)\,\pi^\star_{0,T}(dx_0,dx_T)\qquad\text{（Leibniz 法则）}\\
&=E_{\pi^\star_{0,T}}\big[\nabla\cdot\nabla p_t(x\mid x_0,x_T)\big]=E_{\pi^\star_{0,T}}\big[\Delta p_t(x\mid x_0,x_T)\big]
\end{aligned}
\tag{4.13}
$$
</div>

把上述各条件表达式代入 (4.10)，得到：

<div class="math-block">
$$
\begin{aligned}
\underbrace{E_{\pi^\star_{0,T}}[\partial_t p_t(x\mid x_0,x_T)]}_{(\star)}
&=-\underbrace{E_{\pi^\star_{0,T}}\Big[\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x\mid x_0,x_T)\big)\Big]}_{(\diamond)}+\underbrace{\frac{\sigma_t^2}{2}E_{\pi^\star_{0,T}}[\Delta p_t(x\mid x_0,x_T)]}_{(\diamond\!\diamond)}\\
\Longrightarrow\quad &E_{\pi^\star_{0,T}}\Big[\partial_t p_t(x\mid x_0,x_T)+\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x\mid x_0,x_T)\big)-\frac{\sigma_t^2}{2}\Delta p_t(x\mid x_0,x_T)\Big]=0\\
\Longrightarrow\quad &\partial_t p_t(x\mid x_0,x_T)+\nabla\cdot\big((f(x,t)+\sigma_t u(x,t))p_t(x\mid x_0,x_T)\big)-\frac{\sigma_t^2}{2}\Delta p_t(x\mid x_0,x_T)=0
\end{aligned}
\tag{Conditional FP Equation}
$$
</div>

最后一步蕴含成立，是因为若期望要对所有 @@MI78@@ 逐点等于零，则期望内的各项必须对 @@MI5c70695e5c737461725f7b302c547d@@-几乎处处的 @@MI28785f302c785f5429@@ 等于零。最后一行正是以端点 @@MI28785f302c785f5429@@ 为条件的（受控 Fokker–Planck 方程）。既然已证明条件密度 @@MI705f74285c63646f745c6d696420785f302c785f5429@@ 满足（条件 FP 方程），便可断定它是一个带端点约束 @@MI705f30285c63646f745c6d696420785f302c785f54293d455f7b5c70695e5c737461725f7b302c547d7d5b5c64656c74615f7b785f307d5d@@ 与 @@MI705f54285c63646f745c6d696420785f302c785f54293d455f7b5c70695e5c737461725f7b302c547d7d5b5c64656c74615f7b785f547d5d@@ 的合法密度演化。由条件 Fokker–Planck 方程与 @@MI7528585f742c745c6d696420785f302c785f5429@@ 生成的受控 SDE 之间的等价性，还可以写出相应的 SDE 表示：

<div class="math-block">
$$
dX_t=\big(f(X_t,t)+\sigma_t u(X_t,t\mid x_0,x_T)\big)dt+\sigma_t\,dB_t,\qquad X_0=x_0,\quad X_T=x_T
\tag{4.14}
$$
</div>

这表明，一旦端点从最优耦合 @@MI5c70695e5c737461725f7b302c547d@@ 中采得，（动态 SB 问题）就分解为条件 SOC 问题的混合。@@MI5c737175617265@@

这个条件 SOC 混合问题把命题 4.1 中路径空间 KL 最小化到最优测度（桥的混合）的问题，分解为一个静态 SB 问题与一族条件桥问题。这种提法避免直接在整个路径测度上做优化，使我们能够通过一条可处理的两阶段流程求解动态 SB 问题：先估计最优静态耦合 @@MI28785f302c785f54295c73696d5c70695e5c737461725f7b302c547d@@，再学习相应的条件随机控制律 @@MI7528585f742c745c6d696420785f302c785f5429@@。我们将在第 6.4 节利用这一想法，借助 score matching 与 flow matching 高效地学习参数化的 Schrödinger 桥。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_6.webp" alt="图 6" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 6</span>随机微分方程的时间反演。左：@@MI745c696e5b302c545d@@ 上的前向扩散过程从初始状态 @@MI585f303d785f30@@ 出发，按前向时间 SDE @@MI64585f74@@ 演化，产生的边缘密度 @@MI705f74287829@@ 按 Fokker–Planck 方程演化。右：对应的反向时间随机过程在反转的时间坐标 @@MI733d542d745c696e5b302c545d@@ 上遍历同一串边缘密度。其漂移包含额外的 score 修正 @@MI5c6e61626c615c6c6f6720705f7b542d737d287829@@，用以补偿前向动力学的概率流。借由这条反向 SDE，可以从终端分布出发模拟轨迹，从而重建初始分布。</figcaption>
</figure>

## 4.2 时间反演

构造随机桥的一种有效途径是分析随机过程的时间反演：其核心想法是，以终端约束为条件会诱导出一种修正的反向时间动力学，其漂移与原来的前向漂移不同。我们不去直接施加端点条件，而是把前向过程重新解释为一个后向过程，并推导出在时间反演下复现同一边缘密度演化的前向 Markov 动力学，从而揭示关于终端分布的信息如何沿着 SDE 动力学向后传播。

考虑定义在时间区间 @@MI745c696e5b302c545d@@ 上、由如下 SDE 生成的前向时间随机过程：

<div class="math-block">
$$
dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t,\qquad X_0=x_0
\tag{4.15}
$$
</div>

要构造一条按 (4.15) 演化、并以到达目标状态 @@MI585f543d785f54@@ 为条件的随机桥，一种方法是把原前向过程的时间坐标反转，使其能够以目标状态为条件，进而推导出一个在时间反演下与前向过程密度演化相匹配的反向随机过程。

**命题 4.4**（时间反演公式）考虑如下形式的前向时间 SDE：

<div class="math-block">
$$
dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t
\tag{4.16}
$$
</div>

其中 @@MI6628782c7429@@ 是漂移，@@MI5c7369676d615f74@@ 是标量扩散系数。设 @@MI705f74287829@@ 为 @@MI585f74@@ 在时刻 @@MI74@@ 的边缘密度。那么，时间反演过程 @@MI5c74696c646520585f733a3d585f7b542d737d@@ 服从 SDE：

<div class="math-block">
$$
d\tilde X_s=\big[-f(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
\tag{4.17}
$$
</div>

其中 @@MI5c74696c646520425f73@@ 是关于反向时间滤波 @@MI5c74696c64657b5c6d61746863616c20467d3d5c7369676d61285c74696c646520585f5c7461753a305c6c655c7461755c6c65207329@@ 的 Brownian 运动。前向与反向时间 SDE 组成的一对写作：

<div class="math-block">
$$
\begin{cases}
dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t\\[2pt]
d\tilde X_s=\big[-f(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
\end{cases}
\tag{Time Reversal Formula}
$$
</div>

**证明。** 直观上，要定义一条在反转时间坐标上模拟随机过程的 SDE、并使其边缘分布与前向时间随机过程的边缘分布一致，需要先把前向过程的时间坐标重参数化，再推导一个后向漂移，让粒子在反转时间坐标上传播，并与重参数化后的前向过程的相应边缘一致。为此把证明拆成两步。

**第 1 步：定义带时间反演的前向过程。** 这只是对时间坐标做一次简单的重参数化，令其满足 @@MI733d542d74@@：从 @@MI743d30@@（此时 @@MI733d54@@）出发，终止于 @@MI743d54@@（此时 @@MI733d30@@）。把这个过程记为 @@MI5c6f7665726c6566746172726f7720585f733d585f7b542d747d@@。这一重参数化让我们可以定义初始条件 @@MI5c6f7665726c6566746172726f7720585f303d785f54@@ 与密度 @@MI5c74696c646520705f73287829@@，使 @@MI7128782c30293d5c70695f54@@。取相同的漂移项与扩散项，定义时间反演过程的 SDE 为：

<div class="math-block">
$$
d\overleftarrow X_s=\underbrace{f(\overleftarrow X_s,T-s)}_{:=\overleftarrow f(X_s,s)}ds+\sigma_{T-s}\,dB_s,\qquad \overleftarrow X_s=x_T
\tag{4.18}
$$
</div>

边缘密度 @@MI705f74287829@@ 按第 2.4 节推导的 Fokker–Planck 方程演化：

<div class="math-block">
$$
\partial_t p(x,t)=-\nabla\cdot(f(x,t)p(x,t))+\frac{\sigma_t^2}{2}\Delta p(x,t)
\tag{4.19}
$$
</div>

为把它写成时间坐标 @@MI733d542d74@@ 上的演化，作变量替换：

<div class="math-block">
$$
\frac{\partial}{\partial s}\underbrace{\frac{\partial s}{\partial t}}_{=-1}\underbrace{p(x,T-s)}_{\tilde p_s(x)}=-\nabla\cdot\big(f(x,T-s)\underbrace{p(x,T-s)}_{\tilde p_s(x)}\big)+\frac{\sigma^2_{T-s}}{2}\underbrace{\Delta p(x,T-s)}_{\Delta\tilde p_s(x)}
$$
</div>

<div class="math-block">
$$
-\frac{\partial}{\partial s}\tilde p_s(x)=-\nabla\cdot\big(f(x,T-s)\tilde p_s(x)\big)+\frac{\sigma^2_{T-s}}{2}\Delta\tilde p_s(x)
\tag{4.20}
$$
</div>

两侧同乘 @@MI2d31@@，得到时间反演密度 @@MI5c74696c646520705f73287829@@ 的演化满足 PDE：

<div class="math-block">
$$
\frac{\partial}{\partial s}\tilde p_s(x)=\nabla\cdot\big(f(x,T-s)\tilde p_s(x)\big)-\frac{\sigma^2_{T-s}}{2}\Delta\tilde p_s(x)
\tag{4.21}
$$
</div>

**第 2 步：推导反向随机过程的 Fokker–Planck 方程。** 虽然反转时间坐标定义了以目标分布为条件的密度演化，但它并没有告诉我们沿时间反向模拟路径时应遵循怎样的漂移与扩散——因为漂移和扩散仍按前向方向定义。

我们把 @@MI285c74696c646520585f73295f7b735c696e5b302c545d7d@@ 定义为随时间反向演化的 Itô 过程。记 @@MI62285c74696c646520585f732c7329@@ 为未知漂移的占位符。由于 @@MI285c74696c646520585f73295f7b735c696e5b302c545d7d@@ 必须适应于后向滤波 @@MI285c6d61746863616c20465f73295f7b735c696e5b302c545d7d@@（即在反方向上只依赖过去与现在），把这条新的 @@MI5c6d61746863616c20465f73@@-适应 Brownian 运动记为 @@MI645c74696c646520425f73@@。为定义反向过程的扩散系数，记 @@MI5c74696c64655c7369676d615f735c65717569765c7369676d615f7b542d737d@@。于是后向随机过程的 SDE 可写为：

<div class="math-block">
$$
d\tilde X_s=b(\tilde X_s,s)ds+\tilde\sigma_s\,d\tilde B_s
\tag{4.22}
$$
</div>

相应的 Fokker–Planck 方程为：

<div class="math-block">
$$
\frac{\partial}{\partial s}\tilde p_s(x)=-\nabla\cdot(b(x,s)\tilde p_s(x))+\frac{\tilde\sigma_s^2}{2}\Delta\tilde p_s(x)
\tag{4.23}
$$
</div>

令 (4.23) 与 (4.21) 相等，得：

<div class="math-block">
$$
-\nabla\cdot(b(x,s)\tilde p_s(x))+\frac{\tilde\sigma_s^2}{2}\Delta\tilde p_s(x)=\nabla\cdot(f(x,T-s)\tilde p_s(x))-\frac{\tilde\sigma_s^2}{2}\Delta\tilde p_s(x)
$$
</div>

<div class="math-block">
$$
-\nabla\cdot(b(x,s)\tilde p_s(x))-\nabla\cdot(f(x,T-s)\tilde p_s(x))=\tilde\sigma_s^2\Delta\tilde p_s(x)
$$
</div>

<div class="math-block">
$$
\nabla\cdot\Big(\big[b(x,s)+f(x,T-s)\big]\tilde p_s(x)\Big)=\tilde\sigma_s^2\Delta\tilde p_s(x)
\tag{4.24}
$$
</div>

按定义，Laplacian 是梯度的散度 @@MI5c44656c74615c65717569765c6e61626c615c63646f745c6e61626c61@@，故可写为：

<div class="math-block">
$$
\nabla\cdot\Big(\big[b(x,s)+f(x,T-s)\big]\tilde p_s(x)\Big)=\nabla\cdot\big(\tilde\sigma_s^2\nabla\tilde p_s(x)\big)
\tag{4.25}
$$
</div>

由于散度内的项未知，而我们要确定后向漂移 @@MI6228782c7329@@ 关于前向漂移与扩散的表达式，可以使用与第 2.4 节推导 Fokker–Planck 方程时类似的技术：用任意检验函数 @@MI5c706869287829@@ 对两侧积分：

<div class="math-block">
$$
\int_{\mathbb R^d}\nabla\cdot\Big(\big[b(x,s)+f(x,T-s)\big]\tilde p_s(x)\Big)\phi(x)\,dx=\int_{\mathbb R^d}\nabla\cdot\big(\tilde\sigma_s^2\nabla\tilde p_s(x)\big)\phi(x)\,dx
\tag{4.26}
$$
</div>

对两侧应用分部积分恒等式 @@MI5c696e745f7b5c6d617468626220525e647d5c6e61626c615c63646f7420662878295c7068692878295c2c64783d2d5c696e745f7b5c6d617468626220525e647d662878295c63646f745c6e61626c615c7068692878295c2c6478@@¹⁴，得到：

<div class="math-block">
$$
\int_{\mathbb R^d}\underbrace{\Big(\big[b(x,s)+f(x,T-s)\big]\tilde p_s(x)\Big)}_{(\star)}\cdot\nabla\phi(x)\,dx=\int_{\mathbb R^d}\underbrace{\big(\tilde\sigma_s^2\nabla\tilde p_s(x)\big)}_{(\diamond)}\cdot\nabla\phi(x)\,dx
\tag{4.27}
$$
</div>

由于 @@MI5c706869287829@@ 取任意检验函数，@@MI285c7374617229@@ 与 @@MI285c6469616d6f6e6429@@ 必须对所有 @@MI78@@ 相等，因此可以写出：

<div class="math-block">
$$
\big[b(x,s)+f(x,T-s)\big]\tilde p_s(x)=\tilde\sigma_s^2\nabla\tilde p_s(x)
\tag{4.28}
$$
</div>

移项，并两侧同除以 @@MI5c74696c646520705f732878295c676530@@，得：

<div class="math-block">
$$
b(x,s)\tilde p_s(x)=-f(x,T-s)\tilde p_s(x)+\tilde\sigma_s^2\nabla\tilde p_s(x)
$$
</div>

<div class="math-block">
$$
b(x,s)=-f(x,T-s)+\tilde\sigma_s^2\underbrace{\frac{\nabla\tilde p_s(x)}{\tilde p_s(x)}}_{\text{score 函数}}
\tag{4.29}
$$
</div>

由于 @@MI5c64667261637b5c6e61626c615c74696c646520705f732878297d7b5c74696c646520705f732878297d3d5c6e61626c615c6c6f675c74696c646520705f73287829@@ 正是密度 @@MI5c74696c646520705f73287829@@ 的 score 函数，最终的后向漂移可写为：

<div class="math-block">
$$
b(x,s)=-f(x,T-s)+\tilde\sigma_s^2\nabla\log\tilde p_s(x)
\tag{4.30}
$$
</div>

¹⁴ 这里假设 @@MI66@@ 连续可微、@@MI5c706869@@ 光滑且在无穷远处衰减足够快，使分部积分产生的边界项为零。

它也可以用前向密度 @@MI5c74696c646520705f732878293d7028782c542d7329@@ 与前向扩散 @@MI5c74696c64655c7369676d615f733d5c7369676d615f7b542d737d@@ 表示为：

<div class="math-block">
$$
b(x,s)=-f(x,T-s)+\sigma^2_{T-s}\nabla\log p(x,T-s)
\tag{4.31}
$$
</div>

把 @@MI6228782c7329@@ 代入 (4.23)，得到后向随机过程（或桥）满足的 Fokker–Planck 方程：

<div class="math-block">
$$
\frac{\partial}{\partial s}p_{T-s}(x)=-\nabla\cdot\Big(\big(-f(x,T-s)+\sigma^2_{T-s}\nabla\log p_{T-s}(x)\big)p_{T-s}(x)\Big)+\frac{\sigma^2_{T-s}}{2}\Delta p_{T-s}(x)
\tag{4.32}
$$
</div>

以及相应的 SDE：

<div class="math-block">
$$
d\tilde X_s=\big[-f(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
$$
</div>

这就补全了前向与反向时间 SDE 这一对：

<div class="math-block">
$$
\begin{cases}
dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t\\[2pt]
d\tilde X_s=\big[-f(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
\end{cases}
\tag{4.33}
$$
</div>

证毕。@@MI5c737175617265@@

利用（时间反演公式），去噪扩散可以看作 Schrödinger 桥问题的一个特例：其参考过程是零漂移的方差爆炸 SDE。

**去噪扩散是 Schrödinger 桥的特例**

这里将证明，Schrödinger 桥是 (Huang et al., 2021; Song et al., 2019; 2020a; b) 中提出的基于 score 的扩散模型的推广。具体而言，基于 score 的模型是一个特例：其前向时间随机过程是零漂移的方差爆炸 SDE：

<div class="math-block">
$$
dX_t=\sigma_t\,dB_t,\qquad X_0=x_0\sim p_{\text{data}}
\tag{4.34}
$$
</div>

其中噪声方差随时间按 @@MI5c626574615f743a3d5c696e745f305e745c7369676d615f735e326473@@ 累积。应用上述时间反演，可以得到后向随机过程 @@MI5c74696c646520585f733d585f7b542d737d@@ 的 SDE：

<div class="math-block">
$$
d\tilde X_s=\Big[\underbrace{-f(x,T-s)}_{=0\ \text{（无漂移）}}+\sigma^2_{T-s}\nabla\log\tilde p_s(x)\Big]ds+\sigma_{T-s}\,d\tilde B_s=\big[\sigma^2_{T-s}\nabla\log\tilde p_s(x)\big]ds+\sigma_{T-s}\,d\tilde B_s
\tag{4.35}
$$
</div>

其中初始分布是方差很大的高斯 @@MI5c74696c646520585f305c73696d204e28785f302c5c626574615f5429@@。由于前向过程的方差为 @@MI5c626574615f743a3d5c696e745f305e745c7369676d615f735e326473@@，后向过程的方差可写为总方差减去后向过程进行到时刻 @@MI73@@ 时已减掉的方差：@@MI5c74696c64655c626574615f733d5c626574615f542d5c626574615f73@@。因此后向过程的密度可以显式写为均值 @@MI78@@、方差 @@MI5c74696c64655c626574615f73@@ 的高斯，记为 @@MI5c74696c646520705f732878293d4e28785f302c5c626574615f542d5c626574615f7329@@。于是 score 函数可以改写为：

<div class="math-block">
$$
\begin{aligned}
\tilde p_s(x)&=\frac{1}{(2\pi(\beta_T-\beta_s))^{d/2}}\exp\Big(-\frac{\|x-x_0\|^2}{2(\beta_T-\beta_s)}\Big)\\
\log\tilde p_s(x)&=-\frac{d}{2}\log(2\pi(\beta_T-\beta_s))-\frac{1}{2(\beta_T-\beta_s)}\|x-x_0\|^2\\
\nabla\log\tilde p_s(x)&=-\frac{1}{2(\beta_T-\beta_s)}\nabla\big(\|x-x_0\|^2\big)=-\frac{1}{2(\beta_T-\beta_s)}\cdot 2(x-x_0)=-\frac{x-x_0}{\beta_T-\beta_s}
\end{aligned}
\tag{4.36}
$$
</div>

把 score 的这一表达式代入后向 SDE，得到 Brownian 桥的 SDE：

<div class="math-block">
$$
d\tilde X_s=\Big[\sigma^2_{T-s}\frac{x_0-\tilde X_s}{\beta_T-\beta_s}\Big]ds+\sigma_{T-s}\,d\tilde B_s
\tag{4.37}
$$
</div>

实践中我们并不知道后向过程中干净的样本 @@MI785f305c73696d20705f7b5c746578747b646174617d7d@@，因此不从 @@MI5c74696c646520585f305c73696d204e28785f302c5c626574615f5420495f6429@@ 初始化分布，而是用 @@MI5c74696c646520585f305c73696d204e28302c5c626574615f5420495f6429@@ 近似——当 @@MI5c626574615f54@@ 相对于数据方差足够大时这是可行的。

我们也可以把时间反演公式推广到受控 SDE：只需把漂移 @@MI6628585f742c7429@@ 换成控制漂移 @@MI286628585f742c74292b5c7369676d615f74207528585f742c742929@@，并沿用同样的推导。

**推论 4.5**（受控 SDE 的时间反演）考虑如下形式的前向时间受控 SDE：

<div class="math-block">
$$
dX_t=(f(X_t,t)+\sigma_t u(X_t,t))\,dt+\sigma_t\,dB_t
\tag{4.38}
$$
</div>

其中 @@MI7528782c7429@@ 为控制漂移，@@MI5c7369676d615f74@@ 为标量扩散系数。设 @@MI705f74287829@@ 为 @@MI585f74@@ 在时刻 @@MI74@@ 的边缘密度。那么，时间反演过程 @@MI5c74696c646520585f733a3d585f7b542d737d@@ 服从 SDE：

<div class="math-block">
$$
d\tilde X_s=\big[-f(\tilde X_s,T-s)-\sigma_{T-s}u(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
\tag{4.39}
$$
</div>

前向与反向时间 SDE 这一对为：

<div class="math-block">
$$
\begin{cases}
dX_t=(f(X_t,t)+\sigma_t u(X_t,t))\,dt+\sigma_t\,dB_t\\[2pt]
d\tilde X_s=\big[-f(\tilde X_s,T-s)-\sigma_{T-s}u(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
\end{cases}
\tag{4.40}
$$
</div>

本节的关键要点是：反转一个前向时间随机过程，并不像把轨迹的时间坐标倒过来那么简单。前向过程按其漂移 @@MI6628585f742c7429@@ 与扩散系数传播密度 @@MI705f74@@，而要把过程反向运行，必须推导出一个新的随机过程，其漂移能在反向时间方向上正确地传播边缘密度，从而复现与前向过程相同的边缘密度（@@MI733d542d745c696e5b302c545d@@）。

最终的（时间反演公式）表明，反向时间漂移包含前向漂移取负所得的 @@MI2d6628585f732c542d7329@@，外加一项与 score 函数 @@MI5c6e61626c615c6c6f6720705f7b542d737d287829@@ 成正比的修正，用来补偿前向扩散造成的概率密度铺开。这一洞见是现代生成建模框架（如基于 score 的扩散模型与 Schrödinger 桥方法）的基础：学习 score 函数使得模拟反向时间动力学成为可能，从而能从复杂目标分布中生成样本。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_7.webp" alt="图 7" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 7</span>时间反演 vs. 前向–后向 SDE。上：反转无控前向扩散需要用 score 函数 @@MI5c6e61626c615c6c6f6720705f74287829@@ 修正漂移；它依赖演化中的边缘密度，可能导致轨迹不稳定或不受控。下：在更一般的 Schrödinger 桥设定中，前向过程按控制漂移 @@MI7528782c74293a3d5c7369676d615f745c6e61626c615f785c6c6f675c7661727068695f74287829@@ 演化，其中包含前向 Schrödinger 势 @@MI5c7661727068695f74@@。这一受控前向过程诱导出相应的后向 SDE，其控制为 @@MI5c7369676d615f745c6e61626c615f785c6c6f675c6861745c7661727068695f74287829@@，包含后向 Schrödinger 势 @@MI5c6861745c7661727068695f74@@。由此，两个结构化分布之间能够以最优桥动力学实现精确输运。</figcaption>
</figure>

## 4.3 前向–后向随机微分方程

第 4.2 节的标准时间反演公式有一个关键局限：它假定前向 SDE 是无控的，其漂移 @@MI6628782c7429@@ 是确定的、两个方向都容易模拟——例如去噪扩散中，前向过程是已知的方差爆炸 SDE。然而在一般的 Schrödinger 桥设定下，目标是在两个结构化分布之间插值，而把 @@MI5c70695f30@@ 输运到 @@MI5c70695f54@@ 的最优前向漂移本身未知，必须作为优化问题的一部分求解。因此，（时间反演公式）自身不再够用，我们必须推导一对耦合的前向–后向 SDE，同时刻画前向与后向的受控动力学。

回忆（动态 SB 问题）：其最优控制与最优边缘密度 @@MI28755e5c737461722c705e5c737461725f7429@@ 由非线性的（HJB–FP 系统）定义：

<div class="math-block">
$$
\begin{cases}
\partial_t\psi_t+\dfrac{\sigma_t^2}{2}\|\nabla\psi_t\|^2+\langle\nabla\psi_t,f\rangle=-\sigma_t^2\Delta\psi_t\\[4pt]
\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla\psi)\big)=\sigma_t^2\Delta p^\star_t
\end{cases}
\quad\text{s.t.}\quad
\begin{cases}
p^\star_0(x)=\pi_0\\
p^\star_T(x)=\pi_T
\end{cases}
\tag{4.41}
$$
</div>

第 2.8 节描述的 Hopf–Cole 变换把这类非线性 PDE 化为线性 PDE，但求解它们仍然困难。在第 6.1 节中，我们将展示基于 score 的生成建模可以从第 4.2 节所述前向 SDE 的时间反演导出。这自然引出一个问题：我们怎样把定义动态 SB 问题解的那些 PDE，转化成可以用似然训练求解的 SDE？

为了回答这个问题，可以借助前向–后向 SDE 理论（Exarchos et al., 2018）。该理论延拓了第 2.4 节的 Feynman–Kac 理论——后者把某类线性抛物型 PDE 的解表示为前向随机过程轨道上的期望。前向–后向 SDE 理论推广了这一思想：它引入一个耦合系统，由一个生成轨道的前向 SDE 与一个沿这些轨道演化、编码 PDE 解的后向随机过程组成。

**前向–后向 SDE 理论**

考虑函数 @@MI5c7073695f742878293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@，以及如下形式的抛物型 PDE：

<div class="math-block">
$$
\partial_t\psi_t+\frac{\sigma_t^2}{2}\Delta\psi_t+\langle f,\nabla\psi_t\rangle+h(x,t,\psi_t,\sigma_t\nabla\psi_t)=0,\qquad \psi_T(x)=\Phi(x)
\tag{4.42}
$$
</div>

其中 @@MI5c7073695f542878293d5c506869287829@@ 是终端约束。假设状态 @@MI585f743d78@@ 是一个随机过程 @@MI585f7b303a547d@@，通过如下前向 SDE 演化：

<div class="math-block">
$$
dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t,\qquad X_0=x_0
\tag{4.43}
$$
</div>

那么，可以定义随机过程 @@MI595f743a3d5c7073695f7428585f7429@@ 与 @@MI5a5f743a3d5c7369676d615f745c6e61626c615c7073695f7428585f7429@@，它们通过如下后向 SDE 演化：

<div class="math-block">
$$
dY_t=-h(X_t,t,Y_t,Z_t)\,dt+Z_t^\top dB_t,\qquad Y_T=\Phi(X_T)
\tag{4.44}
$$
</div>

使得 (4.42) 的解 @@MI5c7073695f74@@ 与 (4.43)、(4.44) 所定义的前向–后向 SDE 的解等价。

虽然这给了我们把单个非线性 PDE 转化为一对 FBSDE 的方法，但带任意参考动力学的动态 SB 问题，是由第 2.8 节中经 Hopf–Cole 变换给出的一对耦合 PDE 定义的。因此，我们必须推导一个能同时描述两个势演化的前向–后向 SDE 系统。

**动态 Schrödinger 桥的前向–后向 SDE**

在第 2.8 节中，我们用 Hopf–Cole 变换把非线性的（HJB–FP 系统）化为线性 PDE 系统，它定义了带任意参考动力学的 Schrödinger 桥问题的解：

<div class="math-block">
$$
\begin{cases}
\partial_t\varphi_t+\langle\nabla\varphi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\varphi_t\\[6pt]
\partial_t\hat\varphi_t+\nabla\cdot(\hat\varphi_t f)=\dfrac{\sigma_t^2}{2}\Delta\hat\varphi_t
\end{cases}
\quad\text{s.t.}\quad
\begin{cases}
p^\star_0=\varphi_0\hat\varphi_0\\
p^\star_T=\varphi_T\hat\varphi_T
\end{cases}
\tag{4.45}
$$
</div>

其中 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 是一对 Schrödinger 势，它们唯一地刻画了最优控制与最优状态 PDF @@MI28755e5c737461722c705e5c737461725f7429@@：

<div class="math-block">
$$
u^\star(x,t)=\sigma_t\nabla\log\varphi_t(x)
\tag{4.46}
$$
</div>

<div class="math-block">
$$
p^\star_t(x)=\varphi_t(x)\hat\varphi_t(x)
\tag{4.47}
$$
</div>

给定随机过程 @@MI585f7b303a547d@@，可以定义与前向、后向势相关联的随机变量：

<div class="math-block">
$$
Y_t\equiv Y_t(X_t,t)=\log\varphi_t(X_t),\qquad Z_t\equiv Z_t(X_t,t)=\sigma_t\nabla\log\varphi_t(X_t)
\tag{4.48}
$$
</div>

<div class="math-block">
$$
\hat Y_t\equiv\hat Y_t(X_t,t)=\log\hat\varphi_t(X_t),\qquad \hat Z_t\equiv\hat Z_t(X_t,t)=\sigma_t\nabla\log\hat\varphi_t(X_t)
\tag{4.49}
$$
</div>

那么，定义这些随机变量演化的前向–后向 SDE 为：

<div class="math-block">
$$
\begin{cases}
dX_t=(f(X_t,t)+\sigma_t Z_t)\,dt+\sigma_t\,dB_t\\[2pt]
dY_t=\tfrac12\|Z_t\|^2\,dt+Z_t^\top\,dB_t\\[2pt]
d\hat Y_t=\big[\nabla\cdot(\sigma_t\hat Z_t-f)+\tfrac12\|\hat Z_t\|^2+Z_t^\top\hat Z_t\big]dt+\hat Z_t^\top dB_t
\end{cases}
\quad\text{s.t.}\quad
\begin{cases}
X_0=x_0\\
Y_T+\hat Y_T=\log\pi_T(X_T)\\
Y_t+\hat Y_t=\log p^\star_t(X_t)\\
u^\star(X_t,t)=Z_t
\end{cases}
\tag{4.50}
$$
</div>

其中 (4.50) 中 FBSDE 的解就是 (4.45) 中线性 PDE 的解。

**推导。** **第 1 步：推导编码最优性条件的随机过程。** 回忆定理 2.24：动态 SB 问题有控制漂移 @@MI755e5c7374617228782c74293d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74287829@@，它定义前向 SDE：

<div class="math-block">
$$
dX_t=\big[f(X_t,t)+\sigma_t^2\nabla\log\varphi_t(X_t)\big]dt+\sigma_t\,dB_t
\tag{4.51}
$$
</div>

此外，最优边缘密度 @@MI705e5c737461725f74287829@@ 由前向、后向两个势共同给出 @@MI705e5c737461725f742878293d5c7661727068695f742878295c6861745c7661727068695f74287829@@，取对数可写成：

<div class="math-block">
$$
\log p^\star_t(x)=\log\varphi_t(x)+\log\hat\varphi_t(x)
\tag{4.52}
$$
</div>

因此，最优控制漂移与最优边缘密度都可以用 SB 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 的对数表示。@@MI5c6c6f675c7661727068695f74@@ 与 @@MI5c6c6f675c6861745c7661727068695f74@@ 沿随机轨道 @@MI585f7b303a547d@@ 的演化，可以用一对随机过程 @@MI28595f74295f7b745c696e5b302c545d7d@@ 与 @@MI285c68617420595f74295f7b745c696e5b302c545d7d@@ 来描述：

<div class="math-block">
$$
\begin{cases}
Y_t:=\log\varphi_t(X_t)\\
\hat Y_t:=\log\hat\varphi_t(X_t)
\end{cases}
\quad\text{s.t.}\quad \log p^\star_t(X_t)=Y_t+\hat Y_t
\tag{4.53}
$$
</div>

与基于 score 的生成建模不同，这里的 score 函数 @@MI5c6e61626c615c6c6f6720715f74287829@@ 被替换为对数势的梯度 @@MI5c6e61626c615c6c6f675c7661727068695f74287829@@ 与 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f74287829@@。由随机过程定义的随机变量，其梯度仍是随机变量，因此我们定义跟踪对数势梯度的辅助随机过程 @@MI285a5f74295f7b745c696e5b302c545d7d@@ 与 @@MI285c686174205a5f74295f7b745c696e5b302c545d7d@@：

<div class="math-block">
$$
\begin{cases}
Z_t:=\sigma_t\nabla\log\varphi_t(X_t)\\
\hat Z_t:=\sigma_t\nabla\log\hat\varphi_t(X_t)
\end{cases}
\quad\text{s.t.}\quad u^\star(X_t,t)=Z_t
\tag{4.54}
$$
</div>

由此把前向 SDE 变为：

<div class="math-block">
$$
dX_t=[f(X_t,t)+\sigma_t Z_t]\,dt+\sigma_t\,dB_t
\tag{4.55}
$$
</div>

既然已经定义了编码最优性约束的时间指标随机变量 @@MI28595f742c5c68617420595f7429@@ 与 @@MI285a5f742c5c686174205a5f7429@@，就可以推导相应的前向–后向 SDE。

**第 2 步：推导前向–后向 SDE。** 为确定 @@MI595f74@@ 与 @@MI5c68617420595f74@@ 的时间演化，应用（Itô 公式）。为简化，推导中省略显式的 @@MI28585f742c7429@@ 依赖，记 @@MI5c7661727068695f745c65717569765c7661727068695f7428585f7429@@、@@MI665c6571756976206628585f742c7429@@。从 @@MI595f743d5c6c6f675c7661727068695f7428585f7429@@ 出发，应用 Itô 公式得到 SDE：

<div class="math-block">
$$
\begin{aligned}
d\log\varphi_t&=\Big[\partial_t\log\varphi_t+\langle f+\sigma_t^2\nabla\log\varphi_t,\nabla\log\varphi_t\rangle+\frac{\sigma_t^2}{2}\Delta\log\varphi_t\Big]dt+\nabla\log\varphi_t^\top\sigma_t\,dB_t\\
&=\Big[\underbrace{\partial_t\log\varphi_t}_{\text{由 PDE 给出}}+\langle f,\nabla\log\varphi_t\rangle+\sigma_t^2\|\nabla\log\varphi_t\|^2+\frac{\sigma_t^2}{2}\Delta\log\varphi_t\Big]dt+\nabla\log\varphi_t^\top\sigma_t\,dB_t
\end{aligned}
\tag{4.56}
$$
</div>

由（Hopf–Cole PDE），势函数 @@MI5c7661727068695f74@@ 按如下线性 PDE 演化：

<div class="math-block">
$$
\partial_t\varphi_t=-\langle\nabla\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\Delta\varphi_t
\tag{4.57}
$$
</div>

用链式法则有 @@MI5c7061727469616c5f745c6c6f675c7661727068695f743d5c667261637b5c7061727469616c5c6c6f675c7661727068695f747d7b5c7061727469616c5c7661727068695f747d5c7061727469616c5f745c7661727068695f74@@，于是该 PDE 给出 @@MI5c6c6f675c7661727068695f74@@ 时间演化的如下形式：

<div class="math-block">
$$
\partial_t\log\varphi_t=\frac{\partial\log\varphi_t}{\partial\varphi_t}\partial_t\varphi_t=\frac{1}{\varphi_t}\Big(-\langle\nabla\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\Delta\varphi_t\Big)=-\Big\langle\underbrace{\frac{\nabla\varphi_t}{\varphi_t}}_{=\nabla\log\varphi_t},f\Big\rangle-\frac{\sigma_t^2}{2}\frac{1}{\varphi_t}\Delta\varphi_t=-\langle\nabla\log\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\Delta\log\varphi_t
\tag{4.58}
$$
</div>

把 @@MI5c7061727469616c5f745c6c6f675c7661727068695f74@@ 的表达式代入 SDE (4.56)，得：

<div class="math-block">
$$
\begin{aligned}
d\log\varphi_t&=\Big[\underbrace{\partial_t\log\varphi_t}_{\text{由 PDE 给出}}+\langle f,\nabla\log\varphi_t\rangle+\sigma_t^2\|\nabla\log\varphi_t\|^2+\frac{\sigma_t^2}{2}\Delta\log\varphi_t\Big]dt+(\sigma_t\nabla\log\varphi_t)^\top dB_t\\
&=\Big[-\langle\nabla\log\varphi_t,f\rangle-\frac{\sigma_t^2}{2}\Delta\log\varphi_t+\langle f,\nabla\log\varphi_t\rangle+\sigma_t^2\|\nabla\log\varphi_t\|^2+\frac{\sigma_t^2}{2}\Delta\log\varphi_t\Big]dt+(\sigma_t\nabla\log\varphi_t)^\top dB_t\\
&=\underbrace{\|\sigma_t\nabla\log\varphi_t\|^2}_{=:\|Z_t\|^2}\,dt+\underbrace{(\sigma_t\nabla\log\varphi_t)^\top}_{=:Z_t^\top}dB_t\\
&=\frac12\|Z_t\|^2\,dt+Z_t^\top dB_t
\end{aligned}
\tag{4.59}
$$
</div>

这正是 @@MI595f74@@ 的 SDE：

<div class="math-block">
$$
dY_t=\frac12\|Z_t\|^2dt+Z_t^\top dB_t
\tag{4.60}
$$
</div>

现在，对 @@MI5c68617420595f743d5c6c6f675c6861745c7661727068695f7428585f7429@@ 应用 Itô 公式：

<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t(X_t,t)&=\Big[\partial_t\log\hat\varphi_t+(f+\sigma_t^2\nabla\log\varphi_t)^\top\nabla\log\hat\varphi_t+\frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t\Big]dt+(\sigma_t\nabla\log\hat\varphi_t)^\top dB_t\\
&=\Big[\underbrace{\partial_t\log\hat\varphi_t}_{\text{由 PDE 给出}}+\langle f,\nabla\log\hat\varphi_t\rangle+\langle\sigma_t^2\nabla\log\varphi_t,\nabla\log\hat\varphi_t\rangle+\frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t\Big]dt+(\sigma_t\nabla\log\hat\varphi_t)^\top dB_t
\end{aligned}
\tag{4.61}
$$
</div>

与 @@MI5c7661727068695f74@@ 类似，（Hopf–Cole PDE）通过如下线性 PDE 定义 @@MI5c6861745c766172706869@@ 的时间演化：

<div class="math-block">
$$
\partial_t\hat\varphi_t=-\nabla\cdot(\hat\varphi_t f)+\frac{\sigma_t^2}{2}\Delta\hat\varphi_t
\tag{4.62}
$$
</div>

应用链式法则，有：

<div class="math-block">
$$
\partial_t\log\hat\varphi_t=\frac{\partial\log\hat\varphi_t}{\partial\hat\varphi_t}\partial_t\hat\varphi_t=\frac{1}{\hat\varphi_t}\Big(-\nabla\cdot(\hat\varphi_t f)+\frac{\sigma_t^2}{2}\Delta\hat\varphi_t\Big)=-\Big\langle\underbrace{\frac{\nabla\hat\varphi_t}{\hat\varphi_t}}_{=\nabla\log\hat\varphi_t},f\Big\rangle-\nabla\cdot f+\frac{\sigma_t^2}{2}\frac{\Delta\hat\varphi_t}{\hat\varphi_t}
\tag{4.63}
$$
</div>

把该表达式代入 SDE (4.61)，消去相同项，得：

<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t(X_t)&=\Big[-\langle\nabla\log\hat\varphi_t,f\rangle-\nabla\cdot f+\frac{\sigma_t^2}{2}\frac{\Delta\hat\varphi_t}{\hat\varphi_t}+\langle f,\nabla\log\hat\varphi_t\rangle\\
&\qquad+\langle\sigma_t^2\nabla\log\varphi_t,\nabla\log\hat\varphi_t\rangle+\frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t\Big]dt+(\sigma_t\nabla\log\hat\varphi_t)^\top dB_t\\
&=\Big[-\nabla\cdot f+\frac{\sigma_t^2}{2}\frac{\Delta\hat\varphi_t}{\hat\varphi_t}+\langle\sigma_t^2\nabla\log\varphi_t,\nabla\log\hat\varphi_t\rangle+\frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t\Big]dt+(\sigma_t\nabla\log\hat\varphi_t)^\top dB_t
\end{aligned}
\tag{4.64}
$$
</div>

可以用乘积法则展开 Laplacian：

<div class="math-block">
$$
\begin{aligned}
\Delta\log\hat\varphi_t&=\nabla\cdot(\hat\varphi_t^{-1}\nabla\hat\varphi_t)=\nabla(\hat\varphi_t^{-1})^\top\nabla\hat\varphi_t+\hat\varphi_t^{-1}\Delta\hat\varphi_t=(-\hat\varphi_t^{-2}\nabla\hat\varphi_t)^\top\nabla\hat\varphi_t+\hat\varphi_t^{-1}\Delta\hat\varphi_t\\
&=-\frac{\|\nabla\hat\varphi_t\|^2}{\hat\varphi_t^2}+\frac{\Delta\hat\varphi_t}{\hat\varphi_t}=-\|\nabla\log\hat\varphi_t\|^2+\frac{\Delta\hat\varphi_t}{\hat\varphi_t}
\end{aligned}
\tag{4.65}
$$
</div>

<div class="math-block">
$$
\Longrightarrow\quad\frac{\Delta\hat\varphi_t}{\hat\varphi_t}=\Delta\log\hat\varphi_t+\|\nabla\log\hat\varphi_t\|^2
\tag{4.66}
$$
</div>

把 @@MI5c667261637b5c44656c74615c6861745c7661727068695f747d7b5c6861745c7661727068695f747d@@ 的表达式代回 (4.64)，得：

<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t(X_t)&=\Big[-\nabla\cdot f+\frac{\sigma_t^2}{2}\big(\Delta\log\hat\varphi_t+\|\nabla\log\hat\varphi_t\|^2\big)+\langle\sigma_t^2\nabla\log\varphi_t,\nabla\log\hat\varphi_t\rangle+\frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t\Big]dt+(\sigma_t\nabla\log\hat\varphi_t)^\top dB_t\\
&=\Big[\underbrace{-\nabla\cdot f+\sigma_t^2\Delta\log\hat\varphi_t}_{\nabla\cdot(\sigma_t^2\nabla\log\hat\varphi_t-f)}+\frac{\sigma_t^2}{2}\|\nabla\log\hat\varphi_t\|^2+\langle\sigma_t^2\nabla\log\varphi_t,\nabla\log\hat\varphi_t\rangle\Big]dt+(\sigma_t\nabla\log\hat\varphi_t)^\top dB_t\\
&=\Big[\nabla\cdot(\underbrace{\sigma_t^2\nabla\log\hat\varphi_t}_{=:\sigma_t\hat Z_t}-f)+\underbrace{\frac12\|\sigma_t\nabla\log\hat\varphi_t}_{=:\hat Z_t}\|^2+\langle\underbrace{\sigma_t\nabla\log\varphi_t}_{=:Z_t},\underbrace{\sigma_t\nabla\log\hat\varphi_t}_{=:\hat Z_t}\rangle\Big]dt+\underbrace{(\sigma_t\nabla\log\hat\varphi_t)^\top}_{=:\hat Z_t^\top}dB_t\\
&=\Big[\nabla\cdot(\sigma_t\hat Z_t-f)+\frac12\|\hat Z_t\|^2+Z_t^\top\hat Z_t\Big]dt+\hat Z_t^\top dB_t
\end{aligned}
\tag{4.67}
$$
</div>

这就给出 @@MI5c68617420595f74@@ 的 SDE：

<div class="math-block">
$$
d\hat Y_t=\Big[\nabla\cdot(\sigma_t\hat Z_t-f)+\frac12\|\hat Z_t\|^2+Z_t^\top\hat Z_t\Big]dt+\hat Z_t^\top dB_t
\tag{4.68}
$$
</div>

最后，把三个 SDE 合并，就证明了动态 SB 问题的解等价于如下四元 FBSDE 系统的解：

<div class="math-block">
$$
\begin{cases}
dX_t=(f(X_t,t)+\sigma_t Z_t)\,dt+\sigma_t\,dB_t\\[2pt]
d\tilde X_s=\big(-f(\tilde X_s,T-s)+\sigma_{T-s}\hat Z_s\big)ds+\sigma_{T-s}\,d\tilde B_s\\[2pt]
dY_t=\tfrac12\|Z_t\|^2dt+Z_t^\top dB_t\\[2pt]
d\hat Y_t=\big[\nabla\cdot(\sigma_t\hat Z_t-f)+\tfrac12\|\hat Z_t\|^2+Z_t^\top\hat Z_t\big]dt+\hat Z_t^\top dB_t
\end{cases}
\tag{Forward-Backward SDEs}
$$
</div>

它们把刻画最优控制漂移 @@MI755e5c7374617228585f742c74293d5a5f74@@ 与边缘密度 @@MI5c6c6f6720705e5c737461725f7428585f74293d595f742b5c68617420595f74@@ 的 Schrödinger 桥势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 的演化，描述成可以在时间上向前、向后模拟的 SDE。@@MI5c737175617265@@

现在把 FBSDE 表示与时间反演表示联系起来，说明 Schrödinger 桥势把时间反演策略推广到了前向 SDE 带有额外非确定性控制漂移 @@MI5c7369676d615f74207528782c7429@@ 的情形。

**注记 4.6**（前向–后向 SDE 理论推广了时间反演公式）前向–后向 SDE 提法给出了无控前向 SDE 的经典时间反演公式的一个自然推广。在前向动力学不含控制漂移（即 @@MI5a5f745c657175697630@@）的特殊情形下，前向 SDE 退化为参考扩散，而后向控制 @@MI5c686174205a5f74@@ 与边缘密度 @@MI705e5c737461725f74@@ 的 score 成正比：

<div class="math-block">
$$
Y_t=\log\varphi_t(X_t)\equiv0\ \Longrightarrow\ \log p^\star_t(X_t)=0+\hat Y_t=\log\hat\varphi_t(X_t)\ \Longrightarrow\ \hat Z_t=\sigma_t\nabla\log\hat\varphi_t(X_t)=\sigma_t\nabla\log p^\star_t(X_t)
\tag{4.69}
$$
</div>

由此得到的反向时间 SDE，正是（时间反演公式）中推导出的时间反演 SDE：

<div class="math-block">
$$
d\tilde X_s=\big[-f(\tilde X_s,T-s)+\sigma^2_{T-s}\nabla\log p(\tilde X_s,T-s)\big]ds+\sigma_{T-s}\,d\tilde B_s
\tag{4.70}
$$
</div>

它刻画了基于 score 的扩散模型的生成过程。因此，我们可以把前向–后向 SDE 解释为时间反演公式的推广，把动态 SB 问题解释为基于 score 的扩散的推广。

在第 6.2 节中，我们会把这一 FBSDE 构造转化为可处理的基于似然的训练目标。不过，在引入任何训练提法之前，我们先继续探讨 Schrödinger 桥的构造。接下来讨论通过 Doob h-变换施加端点条件，它能让人们进一步洞察 Schrödinger 桥的结构。

## 4.4 Doob h-变换

求解 Schrödinger 桥问题的核心目标，是通过对一条从初始分布 @@MI5c70695f30@@ 出发的参考随机过程做最小幅度的改造、并使其以终端分布 @@MI5c70695f54@@ 为条件，从而导出受控随机过程。实现这种条件过程的一种途径是使用 Doob h-变换（Rogers et al., 2000; Särkkä et al., 2019）：它引入一个倾斜函数（称为 h-函数），使得把参考随机过程的转移密度乘以该 h-函数并重新归一化后，得到的就是最优 Schrödinger 桥的转移密度。

**命题 4.7**（Doob h-变换）在参考随机过程 @@MI51@@ 下，记 @@MI5128585f5c7461753d795c6d696420585f743d7829@@ 为从时刻 @@MI74@@ 的 @@MI78@@ 到时刻 @@MI5c7461755c67652074@@ 的 @@MI79@@ 的转移核。定义一个函数 @@MI6828782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@，满足如下时空 Markov 一致性：

<div class="math-block">
$$
h(x,t)=E_Q[h(X_\tau,\tau)\mid X_t=x]=\int_{\mathbb R^d}Q(X_\tau=y\mid X_t=x)\,h(y,\tau)\,dy
\tag{h-Function}
$$
</div>

然后，通过如下倾斜定义随机过程 @@MI505e68@@：

<div class="math-block">
$$
P^h(X_\tau=y\mid X_t=x)=Q(X_\tau=y\mid X_t=x)\,\frac{h(y,\tau)}{h(x,t)}
\tag{Doob's h-Transform}
$$
</div>

其中 @@MI505e6828585f5c7461753d795c6d696420585f743d7829@@ 是 @@MI505e68@@ 的倾斜转移核。那么 @@MI505e68@@ 是 Markov 的，其关联 SDE 为：

<div class="math-block">
$$
dX_t=\big[f(x,t)+\sigma_t^2\nabla\log h(x,t)\big]dt+\sigma_t\,dB_t
\tag{Doob's h-Transform SDE}
$$
</div>

**证明。** 首先证明倾斜转移密度积分为一：

<div class="math-block">
$$
\int_{\mathbb R^d}P^h(X_\tau=y\mid X_t=x)\,dy=\int_{\mathbb R^d}Q(X_\tau=y\mid X_t=x)\frac{h(y,\tau)}{h(x,t)}\,dy=\frac{1}{h(x,t)}\underbrace{\int_{\mathbb R^d}Q(X_\tau=y\mid X_t=x)h(y,\tau)\,dy}_{=:h(x,t)}=1
\tag{4.71}
$$
</div>

这证明 @@MI505e68@@ 是一个只依赖 @@MI585f74@@ 的合法 Markov 过程。接着，我们通过定义一个光滑检验函数 @@MI5c70686928782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525c696e20435e7b322c317d285c6d617468626220525e645c74696d65735b302c545d29@@ 来推导生成 @@MI505e68@@ 的相应 SDE：先导出生成元 @@MI415f74@@ 的表达式，再用 Itô 公式恢复漂移场 @@MI7628782c7429@@ 的表达式。按定义，随机过程的生成元为：

<div class="math-block">
$$
(A^h_t\phi)(x):=\lim_{\Delta t\to0}\left\{\frac{E^h[\phi(X_{t+\Delta t},t+\Delta t)\mid X_t=x]-\phi(x)}{\Delta t}\right\}
\tag{4.72}
$$
</div>

由（Doob h-变换），倾斜测度下检验函数的期望可写为：

<div class="math-block">
$$
E^h[\phi(X_{t+\Delta t},t+\Delta t)\mid X_t=x]:=\frac{1}{h(x,t)}E[\phi(X_{t+\Delta t},t+\Delta t)h(X_{t+\Delta t},t+\Delta t)\mid X_t=x]
\tag{4.73}
$$
</div>

代回 (4.72) 得：

<div class="math-block">
$$
\begin{aligned}
(A^h_t\phi)(X_t)&=\lim_{\Delta t\to0}\left\{\frac{E[\phi(X_{t+\Delta t},t+\Delta t)h(X_{t+\Delta t},t+\Delta t)\mid X_t=x]-\phi(x)h(x,t)}{h(x,t)\Delta t}\right\}\\
&=\frac{1}{h(x,t)}\underbrace{\lim_{\Delta t\to0}\left\{\frac{E[\phi(X_{t+\Delta t},t+\Delta t)h(X_{t+\Delta t},t+\Delta t)\mid X_t=x]-\phi(x)h(x,t)}{\Delta t}\right\}}_{=:A_t(\phi(x)h(x,t))}\\
&=\frac{1}{h(x,t)}A_t(\phi(x)h(x,t))
\end{aligned}
\tag{4.74}
$$
</div>

其中 @@MI415f74@@ 是（无控生成元）中定义的、未倾斜参考过程的生成元。现在，利用（无控生成元）中导出的生成元展开形式，并简记 @@MI5c7068695c65717569765c70686928782c7429@@、@@MI685c6571756976206828782c7429@@，有：

<div class="math-block">
$$
\begin{aligned}
A^h_t\phi&=\frac{1}{h}\Big[\partial_t(\phi h)+\langle f,\nabla(\phi h)\rangle+\frac{\sigma_t^2}{2}\Delta(\phi h)\Big]\\
&=\frac{1}{h}\Big[\phi\partial_t h+\langle f,h\nabla\phi\rangle+\langle f,\phi\nabla h\rangle+\frac{\sigma_t^2}{2}\nabla\cdot(h\nabla\phi+\phi\nabla h)\Big]\\
&=\frac{1}{h}\Big[\phi\partial_t h+h\langle f,\nabla\phi\rangle+\phi\langle f,\nabla h\rangle+\frac{\sigma_t^2}{2}(h\Delta\phi+\phi\Delta h+2\nabla\phi\cdot\nabla h)\Big]
\end{aligned}
\tag{4.75}
$$
</div>

由于我们把 h-函数定义为条件期望 @@MI6828782c74293d455f515b6828585f5c7461752c5c746175295c6d696420585f743d785d@@，它满足（鞅性质），无条件生成元的表达式为零：

<div class="math-block">
$$
\begin{aligned}
A^h_t\phi&=\frac{1}{h}\phi\underbrace{\Big[\partial_t h+\langle f,\nabla h\rangle+\frac{\sigma_t^2}{2}\Delta h\Big]}_{=A_t h=0\ (h\ \text{是鞅})}+\frac{1}{h}\Big[h\langle f,\nabla\phi\rangle+\frac{\sigma_t^2}{2}(h\Delta\phi+2\nabla\phi\cdot\nabla h)\Big]\\
&=\langle f,\nabla\phi\rangle+\frac{\sigma_t^2}{2}\Delta\phi+\sigma_t^2\underbrace{\frac{\nabla\phi\cdot\nabla h}{h}}_{\nabla\log h}\\
&=\langle f,\nabla\phi\rangle+\frac{\sigma_t^2}{2}\Delta\phi+\langle\nabla\phi,\sigma_t^2\nabla\log h\rangle\\
&=\Big\langle\underbrace{f+\sigma_t^2\nabla\log h}_{v(x,t)},\nabla\phi\Big\rangle+\frac{\sigma_t^2}{2}\Delta\phi
\end{aligned}
\tag{4.76}
$$
</div>

这说明 Doob h-变换后过程的控制漂移定义为 @@MI7628782c74293a3d6628782c74292b5c7369676d615f745e325c6e61626c615c6c6f67206828782c7429@@，相应的 SDE 为：

<div class="math-block">
$$
dX_t=\big[f(x,t)+\sigma_t^2\nabla\log h(x,t)\big]dt+\sigma_t\,dB_t
\tag{Doob's h-Transform SDE}
$$
</div>

证毕。@@MI5c737175617265@@

上面的推导明确展示了：用正的时空函数 @@MI6828782c7429@@ 对参考扩散重新加权，会如何改变过程的无穷小生成元。下面的推论以紧凑的形式总结这一结果，并给出重加权路径测度的生成元表达式。

**推论 4.8**（重加权路径测度的生成元）设 @@MI51@@ 是无穷小生成元为 @@MI415f74@@ 的参考路径测度，@@MI6828782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@ 为（h-函数）中定义的 h-函数。那么，用 @@MI68@@ 重加权的路径测度是 @@MI51@@ 的 h-变换，其生成元定义为：

<div class="math-block">
$$
A^h_t\phi(x):=\frac{A_t(\phi(x)h(x,t))-\phi(x)A_t h(x,t)}{h(x,t)}=A_t\phi(x)+\langle\sigma_t^2\nabla\log h(x,t),\nabla\phi(x)\rangle
\tag{4.77}
$$
</div>

因此，Doob h-变换提供了一种把端点信息纳入参考过程动力学的精确机制。借助这一机制，我们可以定义一个 h-函数，使其恰好恢复最优 Schrödinger 桥的 Markov 动力学。

**推论 4.9**（Schrödinger 桥作为 Doob h-变换）给定生成（动态 SB 问题）解的 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@，可以定义 h-函数：

<div class="math-block">
$$
h(x,t):=\varphi_t(x)=E_Q[\varphi_T(X_T)\mid X_t=x]=\int_{\mathbb R^d}Q(X_T=y\mid X_t=x)\,\varphi_T(X_T)\,dy
\tag{h-Function for SB}
$$
</div>

那么，最优 Schrödinger 桥路径测度 @@MI505e5c73746172@@ 就是 @@MI51@@ 的 Doob h-变换：对任意 @@MI305c6c6520745c6c655c7461755c6c652054@@，有

<div class="math-block">
$$
P^\star(X_\tau=y\mid X_t=x)=Q(X_\tau=y\mid X_t=x)\,\frac{h(y,\tau)}{h(x,t)}
\tag{Doob's h-Transform for SB}
$$
</div>

等价地，@@MI505e5c73746172@@ 是 Markov 的，其关联 SDE 为：

<div class="math-block">
$$
dX_t=\big[f(x,t)+\sigma_t^2\nabla\log h(x,t)\big]dt+\sigma_t\,dB_t
\tag{Doob's h-Transform SDE}
$$
</div>

**证明概要。** 由（Schrödinger 势）的推导，最优路径测度满足：

<div class="math-block">
$$
\frac{dP^\star}{dQ}(X_{0:T})=\hat\varphi_0(X_0)\,\varphi_T(X_T)
\tag{4.78}
$$
</div>

以 @@MI585f743d78@@ 为条件，并利用 @@MI51@@ 的 Markov 性，可以观察到：从时刻 @@MI74@@ 到 @@MI5c746175@@ 的未来演化，只通过如下的终端重加权与过去发生关联：

<div class="math-block">
$$
\varphi_t(x)=E_Q[\varphi_T(X_T)\mid X_t=x]
\tag{4.79}
$$
</div>

因此 @@MI505e5c73746172@@ 下的条件转移核，是通过用比值 @@MI5c667261637b5c7661727068695f5c7461752879297d7b5c7661727068695f742878297d@@ 对参考核做倾斜得到的——这正是 Doob h-变换。@@MI5c737175617265@@

这一视角表明，Schrödinger 桥对应于通过一个调和函数 @@MI6828782c74293a3d5c7661727068695f74287829@@ 对参考过程 @@MI51@@ 做精确重加权，该函数把前向漂移修改为 @@MI6628782c74292b5c7369676d615f745e325c6e61626c615c6c6f67206828782c7429@@。由此得到的过程按受控漂移 @@MI6628782c74292b5c7369676d615f745e325c6e61626c615c6c6f67206828782c7429@@ 演化，可以把它理解为：为施加所需的端点约束，对参考动力学所做的最小修改。

## 4.5 Markov 投影与 reciprocal 投影

在很多情形下，Schrödinger 桥给出的路径测度的依赖横跨整条轨迹，直接模拟很困难。这引出一个自然的问题：能否把一个一般的桥近似为一个更易模拟的 Markov 过程，同时让相对熵尽可能接近？

Markov 投影为这个问题提供了有原则的答案。给定任意路径测度，我们把它投影到 Markov 测度空间 @@MI5c6d61746863616c204d@@ 上，即在这个类上最小化 KL 散度，该类中的过程满足“未来状态只依赖当前状态”。这样得到的就是与原桥最接近的 Markov 近似。形式上，定义 Markov 测度空间为：

<div class="math-block">
$$
\mathcal M:=\Big\{M\in\mathcal P(C([0,T];\mathbb R^d))\ \Big|\ \forall\,0\le s<t\le T,\ E_M[f(X_t)\mid X_s]=E_M[f(X_t)\mid\mathcal F_s]\Big\}
\tag{4.80}
$$
</div>

其中 @@MI5c6d61746863616c20465f73@@ 表示由该过程截至时刻 @@MI73@@ 的历史生成的滤波（定义 2.3）。

在 Schrödinger 桥设定中，我们想要在经验端点分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间构造一个随机桥，使它与由如下 SDE 定义的参考测度 @@MI51@@ 在相对熵意义下接近：

<div class="math-block">
$$
Q:\quad dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t
\tag{Reference SDE}
$$
</div>

给定端点分布之间的耦合 @@MI5c70695f7b302c547d5c696e5c6d61746863616c2050285c6d617468626220525e645c74696d65735c6d617468626220525e6429@@，我们考虑由端点条件桥的混合生成的路径测度：

<div class="math-block">
$$
\Pi=\pi_{0,T}Q_{\cdot\mid0,T}\in\mathcal P(C([0,T];\mathbb R^d))
\tag{Mixture of Bridges}
$$
</div>

它可以理解为：先采端点 @@MI28785f302c785f54295c73696d5c50695f7b302c547d@@，再按以端点为条件的参考路径测度生成中间的桥动力学。对固定的 @@MI28785f302c785f5429@@，参考测度 @@MI51@@ 下相应的条件桥动力学由（Doob h-变换 SDE）给出：

<div class="math-block">
$$
Q_{\cdot\mid0,T}(\cdot\mid x_0,x_T):\quad dX_t=\big[f(X_t,t)+\sigma_t^2\nabla\log Q_{T\mid t}(x_T\mid X_t)\big]dt+\sigma_t\,dB_t
\tag{Bridge SDE}
$$
</div>

其中 @@MI515f7b545c6d696420747d28785f545c6d696420585f7429@@ 是经由 @@MI51@@ 的 SDE 从当前状态 @@MI585f74@@ 到达 @@MI785f54@@ 的概率。由于（Bridge SDE）中的漂移以未来端点 @@MI785f54@@ 为条件，它关于 @@MI585f74@@ 不是 Markov 的。因此，模拟这条 SDE 需要在每一步计算转移密度 @@MI515f7b545c6d696420747d28785f545c6d696420585f7429@@，而这在一般情况下计算上不可行。

为得到一个可处理的过程，我们转而构造桥测度 @@MI5c5069@@ 的 Markov 投影：它是漂移只依赖当前状态 @@MI585f74@@、且与原始桥测度之间 KL 散度最小的 Markov 过程。

**命题 4.10**（Markov 投影（Shi et al. (2023) 中的命题 2））考虑桥的混合 @@MI5c50693d5c50695f7b302c547d515f7b5c63646f745c6d6964302c547d@@，它通过端点分布 @@MI5c50695f7b302c547d@@ 连接分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@，其中每个条件桥都由参考测度生成的（Bridge SDE）定义。那么，@@MI5c5069@@ 的 Markov 投影记为：

<div class="math-block">
$$
M^\star:=\operatorname{proj}_{\mathcal M}(\Pi)\in\mathcal M
\tag{Markovian Projection}
$$
</div>

其关联 SDE 为：

<div class="math-block">
$$
M^\star:\quad dX_t=[f(X_t,t)+\sigma_t u^\star(X_t,t)]\,dt+\sigma_t\,dB_t
\tag{Markovian Projection SDE}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad u^\star(x,t)=\sigma_t E_{\Pi_{T\mid t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\mid X_t=x\big]
\tag{Markovian Projection Drift}
$$
</div>

其中 @@MI5c7369676d615f743e30@@。那么 @@MI4d5e5c73746172@@ 满足如下性质：

(i) 它是在 Markov 测度类中使与混合桥 @@MI5c5069@@ 之间的 reverse KL 散度最小的 Markov 测度 @@MI4d5e5c737461725c696e5c6d61746863616c204d@@：

<div class="math-block">
$$
M^\star=\operatorname*{arg\,min}_{M}\big\{\operatorname{KL}(\Pi\|M):\ M\in\mathcal M\big\}
\tag{4.81}
$$
</div>

<div class="math-block">
$$
\operatorname{KL}(\Pi\|M)=\frac12\int_0^T E_{\Pi_{0,t}}\Big[\Big\|\sigma_t E_{\Pi_{T\mid0,t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\mid X_0,X_T\big]-u^\star(X_t,t)\Big\|^2\Big]dt
\tag{4.82}
$$
</div>

(ii) 它保持 @@MI5c5069@@ 在任意时刻 @@MI745c696e5b302c545d@@ 的时间边缘，即：

<div class="math-block">
$$
\forall t\in[0,T],\quad M^\star_t=\Pi_t
\tag{4.83}
$$
</div>

**证明。** 把证明分成三步。

**第 1 步：推导 Markov 投影的最优控制漂移。** 回忆：桥路径测度可以通过用端点耦合 @@MI5c50695f7b302c547d@@ 关于参考端点分布 @@MI515f7b302c547d@@ 的 Radon–Nikodym 导数对参考测度 @@MI51@@ 重加权得到：

<div class="math-block">
$$
\pi_{0,T}(x_0,x_T):=\frac{d\Pi_{0,T}}{dQ_{0,T}}(x_0,x_T)\ \Longrightarrow\ \Pi(X_{0:T})=\pi_{0,T}(X_0,X_T)Q(X_{0:T})
\tag{4.84}
$$
</div>

以初始状态 @@MI585f303d785f30@@ 为条件，相应的条件桥分布变为：

<div class="math-block">
$$
\Pi(X_{0:T}\mid X_0=x_0)=h(X_T,T)Q(X_{0:T}\mid X_0=x_0),\qquad\text{其中}\quad h(X_T,T):=\frac{d\Pi(X_T\mid X_0=x_0)}{dQ(X_T\mid X_0=x_0)}
\tag{4.85}
$$
</div>

这意味着：给定初始状态 @@MI785f30@@，桥分布是通过用一个终端权重对参考扩散重加权得到的。这恰恰是（Doob h-变换）中 @@MI745c746f2054@@ 时的（h-函数）：

<div class="math-block">
$$
h(x,t)=\int_{\mathbb R^d}Q_{T\mid t}(X_T=x_T\mid X_t=x)h(X_T,T)\,dx_T=E_Q[h(X_T,T)\mid X_t=x,X_0=x_0]
\tag{Doob's h-transform}
$$
</div>

它是端点权重在参考过程下的条件期望。

推论 4.8 确立了如下事实：用 h-函数对 @@MI51@@ 的路径重加权，会使生成元增加 @@MI5c6c616e676c655c7369676d615f745e325c6e61626c615c6c6f67206828782c74292c5c6e61626c61206628782c74295c72616e676c65@@ 这一项漂移，且仍保持 Markov 性。因此，以 @@MI585f303d785f30@@ 为条件的桥测度 @@MI5c50695f7b5c63646f745c6d6964303d785f307d@@ 服从 SDE：

<div class="math-block">
$$
dX_t=\big[f(X_t,t)+\sigma_t^2\nabla_x\log h(X_t,t)\big]dt+\sigma_t\,dB_t
\tag{4.86}
$$
</div>

为用 @@MI51@@ 表示修正项 @@MI5c6e61626c615c6c6f67206828585f742c7429@@ 的形式，可以对（Doob h-变换）关于 @@MI78@@ 求导，得到：

<div class="math-block">
$$
\nabla h(x,t)=\nabla\int_{\mathbb R^d}Q_{T\mid t}(X_T=x_T\mid X_t=x)h(X_T,T)\,dx_T=\int_{\mathbb R^d}h(X_T,T)\nabla Q_{T\mid t}(X_T=x_T\mid X_t=x)\,dx_T
\tag{4.87}
$$
</div>

为得到对数梯度的表达式，两侧同除以 @@MI6828782c7429@@：

<div class="math-block">
$$
\nabla\log h(x,t)=\int_{\mathbb R^d}\frac{h(X_T,T)}{h(x,t)}\nabla Q_{T\mid t}(X_T=x_T\mid X_t=x)\,dx_T
\tag{4.88}
$$
</div>

由于我们想得到参考过程的类 score 函数，可以把 @@MI5c6e61626c6120515f7b545c6d696420747d@@ 改写为 @@MI515f7b545c6d696420747d5c6e61626c615c6c6f6720515f7b545c6d696420747d@@，再代入 (4.85) 中的恒等式 @@MI6828782c54293d5c667261637b645c50695f7b545c6d6964307d7d7b64515f7b545c6d6964307d7d28785c6d696420785f3029@@：

<div class="math-block">
$$
\nabla\log h(x,t)=\int_{\mathbb R^d}\frac{h(X_T,T)Q_{T\mid t}(x_T\mid x)}{h(x,t)}\nabla\log Q_{T\mid t}(x_T\mid x)\,dx_T=\int_{\mathbb R^d}\frac{\Pi_{T\mid0}(x_T\mid x_0)Q_{T\mid t}(x_T\mid x)}{Q_{T\mid0}(x_T\mid x_0)h(x,t)}\nabla\log Q_{T\mid t}(x_T\mid x)\,dx_T
\tag{4.89}
$$
</div>

参考条件分布之间的比值 @@MI5c667261637b515f7b545c6d696420747d28785f545c6d69642078297d7b515f7b545c6d6964307d28785f545c6d696420785f30297d@@ 可以利用参考测度的 Markov 性改写。Markov 性表明：给定 @@MI785f30@@ 时 @@MI782c785f54@@ 的联合分布与采样顺序 @@MI305c746f20545c746f2074@@ 还是 @@MI305c746f20745c746f2054@@ 无关：

<div class="math-block">
$$
Q_{T\mid0}(x_T\mid x_0)Q_{t\mid0,T}(x\mid x_0,x_T)=Q_{t\mid0}(x\mid x_0)Q_{T\mid t}(x_T\mid x)\ \Longrightarrow\ \frac{Q_{T\mid t}(x_T\mid x)}{Q_{T\mid0}(x_T\mid x_0)}=\frac{Q_{t\mid0,T}(x\mid x_0,x_T)}{Q_{t\mid0}(x\mid x_0)}
\tag{4.90}
$$
</div>

把该表达式代入 (4.89)，得：

<div class="math-block">
$$
\nabla\log h(x,t)=\int_{\mathbb R^d}\frac{\Pi_{T\mid0}(x_T\mid x_0)Q_{t\mid0,T}(x\mid x_0,x_T)}{Q_{t\mid0}(x\mid x_0)h(x,t)}\nabla\log Q_{T\mid t}(x_T\mid x)\,dx_T
\tag{4.91}
$$
</div>

现在观察到，分子 @@MI5c50695f7b545c6d6964307d28785f545c6d696420785f3029515f7b745c6d6964302c547d28785c6d696420785f302c785f5429@@ 等价于给定 @@MI585f303d785f30@@ 时 @@MI28782c785f5429@@ 的联合分布：

<div class="math-block">
$$
\Pi_{T\mid0}(x_T\mid x_0)Q_{t\mid0,T}(x\mid x_0,x_T)=\Pi_{t,T\mid0}(x,x_T\mid x_0)
\tag{式 (4.91) 的分子}
$$
</div>

此外，把 (4.85) 中的条件桥分布 @@MI5c506928585f7b303a547d5c6d696420585f303d785f30293d6828585f542c54295128585f7b303a547d5c6d696420585f303d785f3029@@ 边缘化到时刻 @@MI74@@，得到分母的如下表达式：

<div class="math-block">
$$
Q_{t\mid0}(x\mid x_0)h(x,t)=\Pi_{t\mid0}(x\mid x_0)
\tag{式 (4.91) 的分母}
$$
</div>

这里用到了（Doob h-变换）的定义 @@MI6828782c74293d455f515b6828585f542c54295c6d696420585f743d782c585f303d785f305d@@。把这些表达式代入 (4.91) 得：

<div class="math-block">
$$
\begin{aligned}
\nabla\log h(x,t)&=\int_{\mathbb R^d}\underbrace{\frac{\Pi_{t,T\mid0}(x,x_T\mid x_0)}{\Pi_{t\mid0}(x\mid x_0)}}_{=\Pi_{T\mid0,t}(x_T\mid x,x_0)}\nabla\log Q_{T\mid t}(x_T\mid x)\,dx_T &&\text{（Bayes 法则）}\\
&=\int_{\mathbb R^d}\underbrace{\nabla\log Q_{T\mid t}(x_T\mid x)\,d\Pi_{T\mid0,t}(x_T\mid x,x_0)}_{\text{给定 }X_0=x_0,\ X_t=x\text{ 时关于 }\Pi\text{ 的期望}}\\
&=E_{\Pi_{T\mid t,0}}\big[\nabla\log Q_{T\mid t}(x_T\mid x)\mid X_0=x_0,X_t=x\big]
\end{aligned}
\tag{4.92}
$$
</div>

它可以把 (4.86) 中的修正漂移表示为端点条件漂移的条件期望。把该表达式代入 (4.86) 中 @@MI5c50695f7b745c6d6964307d@@ 的 SDE，得到一条漂移非 Markov 的 SDE：

<div class="math-block">
$$
dX_t=\big[f(X_t,t)+\sigma_t^2 E_{\Pi_{T\mid t,0}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\mid X_t,X_0\big]\big]dt+\sigma_t\,dB_t
\tag{4.93}
$$
</div>

**第 2 步：证明 Markov 投影是 reverse KL 散度的最小化者。** 设 @@MI4d@@ 是沿 SDE @@MI64585f743d5b6628585f742c74292b7528585f742c74295d64742b5c7369676d615f742064425f74@@ 演化的任意 Markov 路径测度。那么，利用推论 2.21，在扩散系数同为 @@MI5c7369676d615f74@@ 时，可以用二者漂移差的平方写出 @@MI5c5069@@ 与 @@MI4d@@ 之间的 KL 散度：

<div class="math-block">
$$
\operatorname{KL}(\Pi\|M)=\frac12\int_0^T E_{\Pi_{0,t}}\big[\big\|\sigma_t E_{\Pi_{T\mid0,t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\mid X_t,X_0\big]-u(X_t,t)\big\|^2\big]dt
\tag{4.94}
$$
</div>

最小化这个 KL 散度，就得到最优的 @@MI755e5c7374617228782c7429@@：它在所有时刻 @@MI74@@ 上仅用 @@MI585f74@@ 来最佳逼近非 Markov 漂移 @@MI5c7369676d615f7420455f7b5c50695f7b545c6d696420742c307d7d5c6269675b5c6e61626c615c6c6f6720515f7b545c6d696420747d28785f545c6d69642078295c6d696420585f302c585f745c6269675d@@。对任意随机变量 @@MI5a@@，关于函数的平方损失期望的最小化者，等于只给定该函数输入时随机变量的条件期望：

<div class="math-block">
$$
\operatorname*{arg\,min}_{b(X_t)}E\big[\|Z-b(X_t)\|^2\big]=E[Z\mid X_t]
\tag{4.95}
$$
</div>

因此，最小化者是如下最优 Markov 漂移：

<div class="math-block">
$$
u^\star(x,t)=\sigma_t E_{\Pi_{T\mid t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\mid X_t=x\big]
\tag{4.96}
$$
</div>

这就完成了命题 4.10 中第一个条件 (i) 的证明。

**第 3 步：证明边缘分布相等。** 为证明第二个条件 (ii)，即对所有 @@MI745c696e5b302c545d@@ 有 @@MI4d5e5c737461725f743d5c50695f74@@，我们先说明 @@MI4d5e5c737461725f74@@ 与 @@MI5c50695f74@@ 求解同一个 Fokker–Planck 方程：

<div class="math-block">
$$
\partial_t p_t(X_t,t)=-\nabla\cdot\big((f(X_t,t)+u^\star(X_t,t))p_t(X_t)\big)+\frac{\sigma_t^2}{2}\Delta p_t(X_t)
\tag{Fokker-Planck Equation}
$$
</div>

由于散度只提取依赖 @@MI585f74@@ 的漂移部分，而 @@MI5c5069@@ 的漂移只额外依赖 @@MI585f30@@，因此（Fokker–Planck 方程）中对 @@MI5c50695f74@@ 与 @@MI4d5e5c737461725f74@@ 有效的漂移是相同的。又因二者的扩散系数也相同，我们断定它们满足同一个（Fokker–Planck 方程）。由 Fokker–Planck 方程在给定初始条件下解的唯一性¹⁵，得出二者的时间边缘相等：@@MI4d5e5c737461725f743d5c50695f74@@。@@MI5c737175617265@@

¹⁵ 证明见 (Bogachev et al., 2021)。

虽然 Markov 投影给出了模拟端点条件桥的一条途径——只依赖当前状态——但它一般不能保留 @@MI515f7b5c63646f745c6d6964302c547d5c65717569762051285c63646f745c6d696420785f302c785f5429@@ 这一桥测度，即给定一对端点 @@MI28785f302c785f54295c73696d5c50695f7b302c547d@@ 时桥路径上的分布。为定义一个与端点条件参考测度 @@MI515f7b5c63646f745c6d6964302c547d@@ 的桥完全匹配的测度，我们引入 reciprocal 投影：它把任意路径测度投影到 @@MI51@@ 的 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 上。要理解 reciprocal 投影，我们首先定义一个 reciprocal 过程，以及一条在后续小节中会用到的独特性质。

**命题 4.11**（reciprocal 过程（Jamison (1974) 中的引理 1.4））可测状态空间 @@MI5c6d61746863616c2058@@ 上的随机过程 @@MI28585f74295f7b745c696e5b302c545d7d@@ 称为 reciprocal 过程，若对任意 @@MI305c6c6520733c743c5c7461755c6c652054@@ 与任意有界可测函数 @@MI5c7068692878293a5c6d61746863616c20585c746f5c6d61746862622052@@，reciprocal 性质成立：

<div class="math-block">
$$
E[\phi(X_t)\mid X_{0:s},X_{\tau:T}]=E[\phi(X_t)\mid X_s,X_\tau]
\tag{Reciprocal Property}
$$
</div>

也就是说，任意区间 @@MI28732c5c74617529@@ 的内部在给定两个边界状态 @@MI28585f732c585f5c74617529@@ 后，条件独立于轨迹的其余部分。虽然 reciprocal 过程一般不是 Markov 的，但只要把任一端的边界状态（@@MI585f73@@ 或 @@MI585f5c746175@@）固定为常数，它就变成 Markov 过程。

**证明。** 为证明 reciprocal 过程在端点为固定常数时具有 Markov 性，首先观察到：以固定常数为条件不会改变条件期望。先设 @@MI585f5c7461753d5c6261722078@@ 几乎必然成立。令 @@MI735c6c6520745f313c5c63646f74733c745f6b3c743c5c746175@@，@@MI5c7068692878293a5c6d61746863616c20585c746f5c6d61746862622052@@ 为任意有界可测检验函数。由于 @@MI585f5c746175@@ 是常数，以 @@MI585f5c746175@@ 为条件不改变条件期望：

<div class="math-block">
$$
E[\phi(X_t)\mid X_{t_1},\dots,X_{t_k}]=E[\phi(X_t)\mid X_{t_1},\dots,X_{t_k},X_\tau]
\tag{4.97}
$$
</div>

由 reciprocal 性质，一旦给定两个边界状态 @@MI28585f7b745f6b7d2c585f5c74617529@@，区间 @@MI28745f6b2c5c74617529@@ 的内部就条件独立于 @@MI745f6b@@ 之前的历史。因此有：

<div class="math-block">
$$
E[\phi(X_t)\mid X_{t_1},\dots,X_{t_k},X_\tau]=E[\phi(X_t)\mid X_{t_k},X_\tau]
\tag{4.98}
$$
</div>

由于 @@MI585f5c7461753d5c6261722078@@ 是常数，上式退化为：

<div class="math-block">
$$
E[\phi(X_t)\mid X_{t_k},X_\tau]=E[\phi(X_t)\mid X_{t_k}]
\tag{4.99}
$$
</div>

因此我们断定，未来状态 @@MI585f74@@ 只需知道当前状态 @@MI585f7b745f6b7d@@ 即可确定，而与 @@MI745f6b@@ 之前的过去轨迹无关：

<div class="math-block">
$$
E[\phi(X_t)\mid X_{t_1},\dots,X_{t_k}]=E[\phi(X_t)\mid X_{t_k}]
\tag{4.100}
$$
</div>

这正是 Markov 性。若改为固定 @@MI585f73@@，则由时间反演可得同样的结论，因为 reciprocal 性与 Markov 性在时间反演下都保持不变。@@MI5c737175617265@@

既然已说明 reciprocal 过程由它们的条件独立结构刻画，现在把这一思想用于路径测度层面。特别地，reciprocal 过程自然地以“端点之间共享同一条件动力学的 Markov 桥的混合”形式出现。这一观察引出参考路径测度 @@MI51@@ 的 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 的概念。

直观上，reciprocal 类 @@MI5c6d61746863616c2052285129@@ 中的所有路径测度都生成与 @@MI51@@ 相同的桥动力学，区别只在于如何把概率质量分配给端点对 @@MI28785f302c785f5429@@。具体而言，这个类由所有“保留 @@MI51@@ 的条件桥分布、只对 @@MI51@@ 的端点分布重新加权”得到的路径测度构成。

**定义 4.12**（reciprocal 类）@@MI51@@ 的 reciprocal 类，是所有在固定端点 @@MI28785f302c785f54295c73696d5c50695f7b302c547d@@ 下与 @@MI51@@ 共享同一条件桥分布、但端点分布（即端点的加权方式）可以不同的路径测度构成的集合。形式上，定义 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 为：

<div class="math-block">
$$
\mathcal R(Q):=\big\{\Pi\in\mathcal P(C([0,T];\mathbb R^d)):\ \Pi=\Pi_{0,T}Q_{\cdot\mid0,T}\big\}
\tag{4.101}
$$
</div>

其中 @@MI5c50695f7b302c547d5c696e5c6d61746863616c2050285c6d617468626220525e642c5c6d617468626220525e6429@@ 表示任意端点耦合，@@MI515f7b5c63646f745c6d6964302c547d@@ 是 @@MI51@@ 的端点条件桥分布。等价地，路径测度属于 reciprocal 类 @@MI5c50695c696e5c6d61746863616c2052285129@@，当且仅当它允许桥的混合表示：

<div class="math-block">
$$
\Pi(\cdot)=\int_{\mathbb R^d\times\mathbb R^d}Q_{\cdot\mid0,T}(\cdot\mid x_0,x_T)\,d\Pi_{0,T}(x_0,x_T)
\tag{4.102}
$$
</div>

它也可以等价地写成 @@MI5c50693d5c50695f7b302c547d515f7b5c63646f745c6d6964302c547d@@。

在把 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 刻画为与参考过程 @@MI51@@ 共享同一桥动力学的路径测度族之后，我们现在考虑如何用 reciprocal 类中的元素来近似任意路径测度 @@MI50@@。一种自然的做法是选取 @@MI5c6d61746863616c2052285129@@ 中与 @@MI50@@ 在相对熵意义下最近的测度。这正是 reciprocal 投影的目标；下面证明，它是 @@MI50@@ 的 KL 散度的唯一最小化者。

**命题 4.13**（reciprocal 投影（Shi et al. (2023) 中的命题 4））设 @@MI51@@ 为参考路径测度，@@MI50@@ 为要投影到 @@MI51@@ 的 reciprocal 类上的任意路径测度。@@MI50@@ 到 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 上的 reciprocal 投影定义为：

<div class="math-block">
$$
\Pi^\star:=\operatorname{proj}_{\mathcal R(Q)}(P)\in\mathcal R(Q)
\tag{Reciprocal Projection}
$$
</div>

那么，@@MI5c50695e5c73746172@@ 是 reciprocal 类中使与 @@MI50@@ 的 KL 散度最小的元素：

<div class="math-block">
$$
\Pi^\star=\operatorname*{arg\,min}_{\Pi\in\mathcal R(Q)}\operatorname{KL}(P\|\Pi)
\tag{4.103}
$$
</div>

此外，reciprocal 投影允许桥的混合表示：

<div class="math-block">
$$
\Pi^\star(X_{0:T})=\int_{\mathbb R^d\times\mathbb R^d}Q_{\cdot\mid0,T}(X_{0:T}\mid x_0,x_T)\,dP_{0,T}(x_0,x_T)\iff \Pi^\star=P_{0,T}Q_{\cdot\mid0,T}
\tag{4.104}
$$
</div>

其中 @@MI505f7b302c547d@@ 是 @@MI50@@ 的端点分布，@@MI515f7b5c63646f745c6d6964302c547d285c63646f745c6d696420785f302c785f5429@@ 是以端点为条件的参考桥。

**证明。** 首先应用引理 1.4 的（KL 散度链式法则），把 @@MI5c6f70657261746f726e616d657b4b4c7d28505c7c5c506929@@ 分解为端点之间的散度与桥测度上的散度之和：

<div class="math-block">
$$
\operatorname{KL}(P\|\Pi)=\underbrace{\operatorname{KL}(P_{0,T}\|\Pi_{0,T})}_{\text{端点散度}}+E_{(X_0,X_T)\sim P_{0,T}}\big[\underbrace{\operatorname{KL}(P_{\cdot\mid0,T}(\cdot\mid X_0,X_T)\|\Pi_{\cdot\mid0,T}(\cdot\mid X_0,X_T))}_{\text{桥散度}}\big]
\tag{4.105}
$$
</div>

由于 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 的所有元素与 @@MI51@@ 共享同一桥，即 @@MI5c50695f7b5c63646f745c6d6964302c547d285c63646f745c6d696420785f302c785f54293d515f7b5c63646f745c6d6964302c547d285c63646f745c6d696420785f302c785f5429@@，可以写出：

<div class="math-block">
$$
\operatorname{KL}(P\|\Pi)=\operatorname{KL}(P_{0,T}\|\Pi_{0,T})+E_{(X_0,X_T)\sim P_{0,T}}\big[\underbrace{\operatorname{KL}(P_{\cdot\mid0,T}(\cdot\mid X_0,X_T)\|Q_{\cdot\mid0,T}(\cdot\mid X_0,X_T))}_{\text{不依赖 }\Pi}\big]
\tag{4.106}
$$
</div>

既然桥散度不再依赖我们优化中的测度 @@MI5c5069@@，剩下需要最小化的只有端点散度 @@MI5c6f70657261746f726e616d657b4b4c7d28505f7b302c547d5c7c5c50695f7b302c547d29@@，它在且仅在如下情形取到唯一最小：

<div class="math-block">
$$
\Pi^\star_{0,T}=P_{0,T}
\tag{4.107}
$$
</div>

这由 KL 散度的严格凸性可得。既然 @@MI5c50695e5c737461725c696e5c6d61746863616c2052285129@@ 且 @@MI5c50695e5c737461725f7b302c547d3d505f7b302c547d@@，可以写出：

<div class="math-block">
$$
\Pi^\star(\cdot)=\int_{\mathbb R^d\times\mathbb R^d}Q_{\cdot\mid0,T}(\cdot\mid x_0,x_T)\,dP_{0,T}(x_0,x_T)
\tag{4.108}
$$
</div>

它也可以等价地写为 @@MI5c50695e5c737461723d505f7b302c547d515f7b5c63646f745c6d6964302c547d@@，这正是我们对（reciprocal 投影）的定义。@@MI5c737175617265@@

既然已说明任意路径测度都可以投影到桥测度 @@MI51@@ 的 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 上且保持桥不变，接下来我们证明 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 中存在唯一的 Markov 测度，它也正是 (2.2) 的解。

**命题 4.14**（动态 Schrödinger 桥的解）@@MI51@@ 的 reciprocal 类中满足 @@MI4d5f303d5c70695f30@@ 且 @@MI4d5f543d5c70695f54@@ 的 Markov 测度 @@MI4d5c696e5c6d61746863616c2052285129@@，是 Schrödinger 桥的唯一解 @@MI4d3d505e5c73746172@@。

**证明。** 由 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 的定义，@@MI4d@@ 与 @@MI51@@ 共享完全相同的桥：对所有 @@MI745c696e5b302c545d@@ 有 @@MI4d5f7b745c6d6964302c547d3d515f7b745c6d6964302c547d@@。因此，Radon–Nikodym 导数 @@MI5c667261637b644d7d7b64517d28585f7b303a547d29@@ 只依赖端点 @@MI28585f302c585f5429@@，可以写成：

<div class="math-block">
$$
\frac{dM}{dQ}(X_{0:T})=\xi(X_0,X_T)
\tag{4.109}
$$
</div>

其中 @@MI5c78693a5c6d617468626220525e645c74696d65735c6d617468626220525e645c746f5c6d61746862622052@@ 是可测函数。由于我们定义 @@MI50@@ 是 Markov 的，而参考测度 @@MI51@@ 按构造也是 Markov 的，以某个中间状态 @@MI585f74@@ 为条件便得到分解：

<div class="math-block">
$$
\frac{dM(X_{0:T}\mid X_t)}{dQ(X_{0:T}\mid X_t)}=\frac{dM(X_{0:t},X_{t:T}\mid X_t)}{dQ(X_{0:t},X_{t:T}\mid X_t)}=\frac{dM(X_{0:t}\mid X_t)}{dQ(X_{0:t}\mid X_t)}\frac{dM(X_{t:T}\mid X_t)}{dQ(X_{t:T}\mid X_t)}
\tag{4.110}
$$
</div>

其中给定 @@MI585f74@@ 时过去与未来是独立的。由于 RND 只通过可测函数 @@MI5c786928585f302c585f5429@@ 依赖端点，必存在两个分别只依赖各自端点的可测函数 @@MI612c623a5c6d617468626220525e645c746f5c6d61746862622052@@，使得：

<div class="math-block">
$$
\frac{dM}{dQ}(X_{0:T})=\xi(X_0,X_T)=a(X_0)b(X_T)
\tag{4.111}
$$
</div>

回忆第 1 节：求解静态 SB 问题的最优端点分布 @@MI5c70695e5c737461725f7b302c547d@@ 可以分解为 Schrödinger 势 @@MI285c7661727068692c5c6861745c76617270686929@@，它们在相差一个常数的意义下唯一。因此我们断定：

<div class="math-block">
$$
\frac{dM}{dQ}(X_{0:T})=\frac{d\pi^\star_{0,T}}{dq}(X_0,X_T)=e^{\varphi(X_0)}e^{\hat\varphi(X_T)}
\tag{4.112}
$$
</div>

由此证明 reciprocal 类中的 Markov 测度 @@MI4d5c696e5c6d61746863616c2052285129@@ 是唯一的，并且等于 Schrödinger 桥 @@MI4d3d505e5c73746172@@。@@MI5c737175617265@@

在 Markov 投影与 reciprocal 投影的思想之上，可以定义迭代 Markov 拟合（IMF）方案（Shi et al., 2023）：它通过对一条 SDE 交替做 Markov 投影与 reciprocal 投影来构造最优 SB。这一方案成为实用 DSBM 算法的基础——该算法通过匹配控制漂移来拟合参数化的速度场。

**迭代 Markov 拟合（IMF）** 生成一列交替做 Markov 投影与 reciprocal 投影的路径测度 @@MI28505f6e295f7b6e5c696e5c6d6174686262204e7d@@：

<div class="math-block">
$$
P_{2n+1}=\operatorname{proj}_{\mathcal M}(P_{2n}),\qquad P_{2n+2}=\operatorname{proj}_{\mathcal R(Q)}(P_{2n+1})
\tag{4.113}
$$
</div>

其中序列中的第一个路径测度 @@MI505f30@@，是参考测度的 reciprocal 类中满足边缘约束 @@MI505e305f303d5c70695f30@@、@@MI505e305f543d5c70695f54@@ 的路径测度 @@MI505f305c696e5c6d61746863616c2052285129@@。IMF 过程建立在三条关键理论结果之上，概述如下：

<figure class="fig-block">
<img src="/images/sb-bridges/fig_8.webp" alt="图 8" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 8</span>迭代 Markov 拟合（IMF）vs. 迭代比例拟合（IPF）。IPF 交替向边缘约束集 @@MI5c5069285c70695f302c5c63646f7429@@ 与 @@MI5c5069285c63646f742c5c70695f5429@@ 投影，中间迭代一般不保持端点耦合。相比之下，IMF 执行 Markov 投影与 reciprocal 投影，在每次迭代中都保持两条边缘约束 @@MI505f6e5c696e5c5069285c70695f302c5c70695f5429@@，逐步精化路径测度，直至收敛到最优桥测度 @@MI505e5c73746172@@。</figcaption>
</figure>

(i) **勾股恒等式（引理 4.15）**：@@MI51@@ 的 reciprocal 类中的混合桥 @@MI5c50695c696e5c6d61746863616c2052285129@@ 与任意 Markov 测度 @@MI4d5c696e5c6d61746863616c204d@@ 之间的 KL 散度满足勾股恒等式：

<div class="math-block">
$$
\operatorname{KL}(\Pi\|M)=\underbrace{\operatorname{KL}(\Pi\|\operatorname{proj}_{\mathcal M}(\Pi))}_{\text{到 Markov 投影的距离}}+\underbrace{\operatorname{KL}(\operatorname{proj}_{\mathcal M}(\Pi)\|M)}_{\text{到目标的剩余距离}}
\tag{4.114}
$$
</div>

类似地，路径测度 @@MI50@@ 与其 reciprocal 投影 @@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c20522851297d285029@@ 之间的 KL 散度满足如下勾股恒等式：

<div class="math-block">
$$
\operatorname{KL}(P\|\Pi)=\underbrace{\operatorname{KL}(P\|\operatorname{proj}_{\mathcal R(Q)}(P))}_{\text{到 reciprocal 投影的距离}}+\underbrace{\operatorname{KL}(\operatorname{proj}_{\mathcal R(Q)}(P)\|\Pi)}_{\text{到目标的剩余距离}}
\tag{4.115}
$$
</div>

(ii) **单调改进（命题 4.16）**：到最优 SB 测度 @@MI505e5c73746172@@ 的距离随 IMF 的每次迭代严格减小：

<div class="math-block">
$$
\operatorname{KL}(P_{n+1}\|P^\star)\le\operatorname{KL}(P_n\|P^\star),\qquad \lim_{n\to+\infty}\operatorname{KL}(P_n\|P_{n+1})=0
\tag{4.116}
$$
</div>

(iii) **收敛保证（定理 4.17）**：IMF 生成的路径测度序列 @@MI28505f6e295f7b6e5c696e5c6d6174686262204e7d@@ 收敛到一个唯一的不动点 @@MI505e5c73746172@@，它正是 SB 测度 @@MI505e5c73746172@@：

<div class="math-block">
$$
\lim_{n\to+\infty}\operatorname{KL}(P_n\|P^\star)=0,\qquad\text{其中}\quad P^\star=P^\star
\tag{4.117}
$$
</div>

为理解这些陈述为何成立、并建立关于 Markov 投影与 reciprocal 投影结构的直觉，我们将逐一证明它们，最后讨论 IMF 过程的收敛性。

**引理 4.15**（Markov 投影与 reciprocal 投影的勾股定理（Shi et al. (2023) 中的引理 6））设 @@MI5c50695c696e5c6d61746863616c2052285129@@ 是 @@MI51@@ 的 reciprocal 类中的桥测度，@@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c204d7d285c506929@@ 是 @@MI5c5069@@ 的 Markov 投影。对任意与 @@MI5c5069@@ 及 @@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c204d7d285c506929@@ 都有有限 KL 散度的 Markov 测度，成立如下恒等式：

<div class="math-block">
$$
\operatorname{KL}(\Pi\|M)=\operatorname{KL}(\Pi\|\operatorname{proj}_{\mathcal M}(\Pi))+\operatorname{KL}(\operatorname{proj}_{\mathcal M}(\Pi)\|M)
\tag{Markovian Projection Identity}
$$
</div>

也就是说，@@MI5c5069@@ 与 @@MI4d@@ 之间的 KL 散度，等于把 @@MI5c5069@@ 投影到 Markov 类所产生的 KL 与把 @@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c204d7d285c506929@@ 投影到 Markov 测度 @@MI4d@@ 所产生的 KL 之和。类似地，对任意路径测度 @@MI505c696e5c6d61746863616c20502843285b302c545d3b5c6d617468626220525e642929@@，其投影到 reciprocal 类上的 @@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c20522851297d285029@@ 与 @@MI5c50695c696e5c6d61746863616c2052285129@@ 的 KL 散度可分解为：

<div class="math-block">
$$
\operatorname{KL}(P\|\Pi)=\operatorname{KL}(P\|\operatorname{proj}_{\mathcal R(Q)}(P))+\operatorname{KL}(\operatorname{proj}_{\mathcal R(Q)}(P)\|\Pi)
\tag{Reciprocal Projection Identity}
$$
</div>

**证明。** **第 1 步：推导 Markov 投影恒等式。** 直观上，这一步要推导到 Markov 测度的 KL 散度，它可以解释为：在 @@MI5c5069@@ 中以 @@MI28585f302c585f7429@@ 为条件，转到 @@MI4d@@ 中只以 @@MI585f74@@ 为条件时所损失的信息。为此，定义同时出现在 Markov 投影漂移与混合桥 @@MI5c5069@@ 中的一个关键量：

<div class="math-block">
$$
G_t:=\nabla\log Q_{T\mid t}(X_T\mid X_t)
\tag{4.118}
$$
</div>

于是，用 @@MI475f74@@ 改写（Markov 投影漂移）以及 reciprocal 过程（额外以 @@MI585f30@@ 为条件）的漂移，得到：

<div class="math-block">
$$
A_t:=\underbrace{E_\Pi[G_t\mid X_0,X_t]}_{\text{reciprocal 测度 }\Pi\text{ 的漂移}},\qquad B_t:=\underbrace{E_\Pi[G_t\mid X_t]}_{\text{Markov 测度 }M\text{ 的漂移}}
\tag{4.119}
$$
</div>

利用这些定义，可以按第 2.6 节推导的那样，用漂移之差的积分来改写 Markov 投影恒等式。先回忆恒等式：

<div class="math-block">
$$
\underbrace{\operatorname{KL}(\Pi\|M)}_{(\star)}=\underbrace{\operatorname{KL}(\Pi\|\operatorname{proj}_{\mathcal M}(\Pi))}_{(\diamond)}+\underbrace{\operatorname{KL}(\operatorname{proj}_{\mathcal M}(\Pi)\|M)}_{(\diamond\!\diamond)}
\tag{4.120}
$$
</div>

对控制漂移为 @@MI5c7369676d615f7420415f74@@ 的 @@MI5c50695c696e5c6d61746863616c2052285129@@ 与控制漂移为 @@MI75@@ 的 Markov 测度 @@MI4d@@，其 KL 散度即 @@MI285c7374617229@@，可写成积分差：

<div class="math-block">
$$
\operatorname{KL}(\Pi\|M)=\frac12\int_0^T E_{\Pi_{0,t}}\big[\|u(X_t,t)-\sigma_t A_t\|^2\big]dt
\tag{4.121}
$$
</div>

对 @@MI285c6469616d6f6e6429@@：Markov 投影 @@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c204d7d285c506929@@ 的控制漂移为 @@MI5c7369676d615f7420425f74@@，它去掉了对 @@MI585f30@@ 的条件，于是与 @@MI5c5069@@ 的 KL 散度为：

<div class="math-block">
$$
\operatorname{KL}(\Pi\|\operatorname{proj}_{\mathcal M}(\Pi))=\frac12\int_0^T E_{\Pi_{0,t}}\big[\|\sigma_t A_t-\sigma_t B_t\|^2\big]dt
\tag{4.122}
$$
</div>

最后对 @@MI285c6469616d6f6e645c215c6469616d6f6e6429@@：控制漂移为 @@MI5c7369676d615f7420425f74@@ 的 Markov 投影 @@MI5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c204d7d285c506929@@ 与漂移为 @@MI7528585f742c7429@@ 的 Markov 测度 @@MI4d@@ 之间的 KL 散度由下式给出：

<div class="math-block">
$$
\operatorname{KL}(\operatorname{proj}_{\mathcal M}(\Pi)\|M)=\frac12\int_0^T E_{\Pi_{0,t}}\big[\|u(X_t,t)-\sigma_t B_t\|^2\big]dt
\tag{4.123}
$$
</div>

现在，把 (4.120) 右侧的 @@MI285c6469616d6f6e6429@@ 与 @@MI285c6469616d6f6e645c215c6469616d6f6e6429@@ 相加，并注意到向 @@MI425f74@@ 张成的子空间投影给出 @@MI5c6c616e676c6520415f742c425f745c72616e676c653d5c7c425f745c7c5e32@@ 与 @@MI425f743d455f5c50695b415f745c6d696420585f745d@@，有：

<div class="math-block">
$$
\begin{aligned}
\underbrace{\operatorname{KL}(\Pi\|\operatorname{proj}_{\mathcal M}(\Pi))}_{(\diamond)}+\underbrace{\operatorname{KL}(\operatorname{proj}_{\mathcal M}(\Pi)\|M)}_{(\diamond\!\diamond)}
&=\frac12\int_0^T E_{\Pi_{0,t}}\big[\|\sigma_t A_t-\sigma_t B_t\|^2\big]dt+\frac12\int_0^T E_{\Pi_{0,t}}\big[\|u(X_t,t)-\sigma_t B_t\|^2\big]dt\\
&=\frac12\int E_{\Pi_{0,t}}\Big[\sigma_t^2\|A_t\|^2-\underbrace{2\sigma_t^2\langle A_t,B_t\rangle}_{=2\sigma_t^2\|B_t\|^2}+\sigma_t^2\|B_t\|^2+\|u(X_t,t)\|^2-2\sigma_t\langle u(X_t,t),B_t\rangle+\sigma_t^2\|B_t\|^2\Big]\\
&=\frac12\int E_{\Pi_{0,t}}\Big[\sigma_t^2\|A_t\|^2-2\sigma_t^2\|B_t\|^2+\sigma_t^2\|B_t\|^2+\|u(X_t,t)\|^2-2\sigma_t\langle u(X_t,t),B_t\rangle+\sigma_t^2\|B_t\|^2\Big]\\
&=\frac12\int E_{\Pi_{0,t}}\Big[\sigma_t^2\|A_t\|^2+\|u(X_t,t)\|^2-\underbrace{2\sigma_t\langle u(X_t,t),B_t\rangle}_{=\langle u(X_t,t),A_t\rangle}\Big]\\
&=\frac12\int E_{\Pi_{0,t}}\big[\sigma_t^2\|A_t\|^2+\|u(X_t,t)\|^2-2\sigma_t\langle u(X_t,t),A_t\rangle\big]\qquad(\text{取 }E_{\Pi_t}[\langle u,B_t\rangle]=E_{\Pi_{0,t}}[\langle u,A_t\rangle])\\
&=\frac12\int_0^T E_{\Pi_{0,t}}\big[\|u(X_t,t)-\sigma_t A_t\|^2\big]dt=\operatorname{KL}(\Pi\|M)
\end{aligned}
\tag{4.124}
$$
</div>

其中最后一个等号恰好得到 @@MI5c6f70657261746f726e616d657b4b4c7d285c50695c7c4d29@@，这就证明了（Markov 投影恒等式）。接下来用更少的步骤证明（reciprocal 投影恒等式）。

**第 2 步：推导 reciprocal 投影恒等式。** 记 @@MI5c50695e5c737461723d5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c20522851297d285029@@ 为 @@MI50@@ 的 reciprocal 投影。由 reciprocal 投影的定义，@@MI5c50695e5c73746172@@ 与 @@MI50@@ 有相同的端点分布、与 @@MI51@@ 有相同的条件桥，即：

<div class="math-block">
$$
\Pi^\star=Q_{\cdot\mid0,T}P_{0,T}
\tag{4.125}
$$
</div>

应用（KL 散度链式法则），有：

<div class="math-block">
$$
\operatorname{KL}(P\|\Pi)=E_P\Big[\log\frac{dP}{d\Pi}\Big]=E_P\Big[\log\frac{dP}{d\Pi^\star}+\log\frac{d\Pi^\star}{d\Pi}\Big]=E_P\Big[\log\frac{dP}{d\Pi^\star}\Big]+E_P\Big[\log\frac{d\Pi^\star}{d\Pi}\Big]=\operatorname{KL}(P\|\Pi^\star)+\int\log\frac{d\Pi^\star}{d\Pi}\,dP
\tag{4.126}
$$
</div>

现在利用同一 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 中的测度共享 @@MI51@@ 的同一条件桥这一关键性质。因此，对数的 RND 只依赖端点 @@MI28585f302c585f5429@@。此外，原路径测度 @@MI50@@ 与其 reciprocal 投影 @@MI5c50695e5c73746172@@ 有相同的端点分布，于是可以把 (4.126) 写成：

<div class="math-block">
$$
\begin{aligned}
\operatorname{KL}(P\|\Pi)&=\operatorname{KL}(P\|\Pi^\star)+\int\underbrace{\log\frac{d\Pi^\star}{d\Pi}(X_{0:T})}_{\text{只依赖 }(X_0,X_T)}\,dP(X_{0:T})\\
&=\operatorname{KL}(P\|\Pi^\star)+\underbrace{\int\log\frac{d\Pi^\star_{0,T}}{d\Pi_{0,T}}(X_0,X_T)\,dP(X_0,X_T)}_{=d\Pi^\star_{0,T}}\\
&=\operatorname{KL}(P\|\Pi^\star)+\underbrace{\int\log\frac{d\Pi^\star_{0,T}}{d\Pi_{0,T}}(X_0,X_T)\,d\Pi^\star_{0,T}(X_0,X_T)}_{=\operatorname{KL}(\Pi^\star\|\Pi)}\\
&=\operatorname{KL}(P\|\Pi^\star)+\operatorname{KL}(\Pi^\star\|\Pi)
\end{aligned}
\tag{4.127}
$$
</div>

代回 @@MI5c50695e5c737461723d5c6f70657261746f726e616d657b70726f6a7d5f7b5c6d61746863616c20522851297d285029@@，就还原出（reciprocal 投影恒等式）。@@MI5c737175617265@@

利用引理 4.15，可以证明在 Markov 投影与 reciprocal 投影之间迭代，会使到 Schrödinger 桥测度的 KL 散度单调下降；这将是我们最终收敛性证明的基础。

**命题 4.16**（KL 散度单调递减（Shi et al. (2023) 中的命题 7））给定由 Markov 投影与 reciprocal 投影交替组成的序列 @@MI28505f6e295f7b6e5c696e5c6d6174686262204e7d@@ 与 Schrödinger 桥路径测度 @@MI505e5c73746172@@，@@MI505f6e@@ 与 @@MI505e5c73746172@@ 之间的 reverse KL 散度单调下降：

<div class="math-block">
$$
\forall n\in\mathbb N,\qquad \operatorname{KL}(P_{n+1}\|P^\star)\le\operatorname{KL}(P_n\|P^\star)\le\infty
\tag{4.128}
$$
</div>

且在 @@MI6e5c746f5c696e667479@@ 的极限下，相邻两次投影之间的 KL 散度收敛到零：

<div class="math-block">
$$
\lim_{n\to\infty}\operatorname{KL}(P_n\|P_{n+1})=0
\tag{4.129}
$$
</div>

**证明。** 回忆 Schrödinger 桥是唯一既 Markov（@@MI505e5c737461725c696e5c6d61746863616c204d@@）又在 reciprocal 类中（@@MI505e5c737461725c696e5c6d61746863616c2052285129@@）的路径测度。因此，引理 4.15 中的（Markov 投影恒等式）与（reciprocal 投影恒等式）对 @@MI505e5c73746172@@ 都成立。这意味着对所有 @@MI505f6e@@，下述恒等式成立：

<div class="math-block">
$$
\operatorname{KL}(P_n\|P^\star)=\underbrace{\operatorname{KL}(P_n\|P_{n+1})}_{\ge0}+\operatorname{KL}(P_{n+1}\|P^\star)\ \Longrightarrow\ \operatorname{KL}(P_n\|P^\star)\ge\operatorname{KL}(P_{n+1}\|P^\star)
\tag{4.130}
$$
</div>

其中：若 @@MI505f6e@@ 是由 reciprocal 投影生成的，则 @@MI505f7b6e2b317d@@ 是 @@MI505f6e@@ 的 Markov 投影；若 @@MI505f6e@@ 是由 Markov 投影生成的，则 @@MI505f7b6e2b317d@@ 是 @@MI505f6e@@ 的 reciprocal 投影。这就证明了命题的第一部分。

接着证明当 @@MI6e5c746f5c696e667479@@ 时，相邻迭代之间的 KL 收敛到零。为此，用同一个 (4.130) 中的恒等式计算 @@MI4e@@ 次迭代上的累积 KL 散度。对每次迭代 @@MI6e3d302c5c646f74732c4e@@ 应用该恒等式，得到：

<div class="math-block">
$$
\begin{aligned}
n=0&:\quad \operatorname{KL}(P_0\|P^\star)=\operatorname{KL}(P_0\|P_1)+\operatorname{KL}(P_1\|P^\star)\\
n=1&:\quad \operatorname{KL}(P_1\|P^\star)=\operatorname{KL}(P_1\|P_2)+\operatorname{KL}(P_2\|P^\star)\\
&\ \ \vdots\\
n=N&:\quad \operatorname{KL}(P_N\|P^\star)=\operatorname{KL}(P_N\|P_{N+1})+\operatorname{KL}(P_{N+1}\|P^\star)
\end{aligned}
\tag{4.131}
$$
</div>

观察到对 @@MI6e3d302c5c646f74732c4e@@ 求和后，与 @@MI505e5c73746172@@ 的中间 KL 散度（原文以蓝色标出）相互抵消（望远镜恒等式），故可写出：

<div class="math-block">
$$
\underbrace{\operatorname{KL}(P_0\|P^\star)}_{\text{固定 }\le\infty}=\sum_{n=0}^N\operatorname{KL}(P_n\|P_{n+1})+\operatorname{KL}(P_{N+1}\|P^\star)\ \Longrightarrow\ \sum_{n=0}^N\operatorname{KL}(P_n\|P_{n+1})\le\infty
\tag{4.132}
$$
</div>

其中初始路径测度 @@MI505f30@@ 与 @@MI505e5c73746172@@ 的 KL 散度是固定且有界的。由于 (4.132) 在 @@MI4e@@ 趋于无穷时仍成立，我们已证明非负 KL 散度构成的级数有界（@@MI5c6f70657261746f726e616d657b4b4c7d28505f6e5c7c505f7b6e2b317d29@@ 有限且有界），因此其加项必须收敛到零：

<div class="math-block">
$$
\forall n\in\mathbb N,\quad \sum_{n=0}^N\operatorname{KL}(P_n\|P_{n+1})\le\infty\ \Longrightarrow\ \lim_{n\to\infty}\operatorname{KL}(P_n\|P_{n+1})=0
\tag{4.133}
$$
</div>

证毕。@@MI5c737175617265@@

这引向最终结果，它保证 IMF 序列收敛到最优 SB 路径测度 @@MI505e5c73746172@@。

**命题 4.17**（迭代 Markov 拟合收敛到唯一的 Schrödinger 桥）IMF 算法中交替做 Markov 投影与 reciprocal 投影生成的路径测度序列 @@MI28505f6e295f7b6e5c696e5c6d6174686262204e7d@@ 有唯一的不动点 @@MI505e5c73746172@@，它等于 Schrödinger 桥。此外，当 @@MI6e5c746f5c696e667479@@ 时，KL 散度收敛到该不动点：

<div class="math-block">
$$
\lim_{n\to\infty}\operatorname{KL}(P_n\|P^\star)=0
\tag{4.134}
$$
</div>

**证明概要。** 由命题 4.16，序列 @@MI28505f6e295f7b6e5c696e5c6d6174686262204e7d@@ 中每个路径测度都减小了到 @@MI505e5c73746172@@ 的 KL 散度，因此该序列被困在路径空间中一个以零为下界的紧区域内（KL 散度非负）。因此，Markov 投影子列与 reciprocal 投影子列分别收敛到各自的最优不动点 @@MI4d5e5c737461725c696e5c6d61746863616c204d@@ 与 @@MI5c50695e5c737461725c696e5c6d61746863616c2052285129@@。再由命题 4.16，相邻迭代之间的 KL 散度趋于零，这意味着 Markov 投影与 reciprocal 投影的不动点恰好重合¹⁶：

<div class="math-block">
$$
\lim_{n\to\infty}\operatorname{KL}(P_n\|P_{n+1})=0\ \Longrightarrow\ \operatorname{KL}(M^\star\|\Pi)=0\ \Longrightarrow\ M^\star=\Pi^\star=P^\star
\tag{4.135}
$$
</div>

也就是说，Markov 投影与 reciprocal 投影的公共极限既 Markov 又在 reciprocal 类 @@MI5c6d61746863616c2052285129@@ 中，因此它必须是 Schrödinger 桥 @@MI505e5c73746172@@。既然两个子列都收敛到 @@MI505e5c73746172@@，则整个序列 @@MI28505f6e295f7b6e5c696e5c6d6174686262204e7d@@ 也收敛到 @@MI505e5c73746172@@，且 KL 散度收敛到零。¹⁷ @@MI5c737175617265@@

¹⁶ 注意 @@MI4d5e5c73746172@@ 与 @@MI5c50695e5c73746172@@ 用来表示任意路径测度的 Markov 投影与 reciprocal 投影，只有当它们等于 Schrödinger 桥时，才在唯一的不动点处重合。

¹⁷ 更严格的证明见 (Shi et al., 2023)。

Markov 投影与 reciprocal 投影之间的关系揭示了 Schrödinger 桥的一个关键结构性质。（Markov 投影）通过选取与某个桥测度在相对熵意义下最近的 Markov 过程来施加 Markov 性；（reciprocal 投影）则调整路径测度，使端点边缘与给定分布匹配，同时保留从参考过程继承来的桥结构。

关键在于，Schrödinger 桥 @@MI505e5c73746172@@ 恰好位于这两个约束的均衡点：它是唯一同时满足端点条件、并且是与参考桥动力学最接近的 Markov 测度的路径测度。我们进一步说明，交替进行 Markov 投影与 reciprocal 投影会得到唯一的不动点，该不动点恰与 @@MI505e5c73746172@@ 重合——这正是迭代 Markov 拟合（IMF）过程的定义。我们将在第 6.3 节再次回到 IMF 过程，在那里把它应用到生成建模的语境中。

## 4.6 从随机插值到 Schrödinger 桥

随机插值框架（Albergo et al., 2025）可以用来构造 Schrödinger 桥的解。我们首先介绍该框架的一些背景，这将自然地引出它在求解 SB 问题上的推广。

**定义 4.18**（随机插值（Albergo et al., 2025））设 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 是状态空间上的两个概率密度。@@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间的随机插值是一个如下形式的随机过程 @@MI585f7b303a547d@@：

<div class="math-block">
$$
x_t=I(x_0,x_T,t)+\gamma(t)z,\qquad t\in[0,T]
\tag{4.136}
$$
</div>

其中满足：

(i) 映射 @@MI495c696e20435e322828435e32285c6d617468626220525e645c74696d65735c6d617468626220525e6429295e642c5b302c545d29@@ 具有边界条件 @@MI4928785f302c785f542c30293d785f30@@ 与 @@MI4928785f302c785f542c54293d785f54@@，且时间变化受控：

<div class="math-block">
$$
\exists C_1<\infty\quad\text{s.t.}\quad |\partial_t I(x_0,x_T,t)|\le C_1|x_T-x_0|,\qquad\forall\,(x_0,x_T,t)\in[0,T]\times\mathbb R^d\times\mathbb R^d
\tag{4.137}
$$
</div>

(ii) 标量噪声函数 @@MI5c67616d6d613a5b302c545d5c746f5c6d61746862622052@@ 满足 @@MI5c67616d6d612830293d5c67616d6d612831293d30@@，且对所有 @@MI745c696e28302c5429@@ 有 @@MI5c67616d6d612874293e30@@。此外 @@MI5c67616d6d615e325c696e20435e32285b302c545d29@@。

(iii) 端点对 @@MI28785f302c785f5429@@ 采自联合概率测度 @@MI5c70695f7b302c547d@@，其边缘为 @@MI5c70695f30@@ 与 @@MI5c70695f54@@，即：

<div class="math-block">
$$
\pi_{0,T}(dx_0,\mathbb R^d)=\pi_0(x_0)dx_0,\qquad \pi_{0,T}(\mathbb R^d,dx_T)=\pi_T(x_T)dx_T
\tag{4.138}
$$
</div>

(iv) 高斯随机变量 @@MI7a5c73696d204e28302c495f6429@@ 与 @@MI28785f302c785f5429@@ 独立。

直观上，随机插值是一种一般的方法：用一条确定性的路径 @@MI4928785f302c785f542c7429@@ 连接来自两个边缘分布的样本，并在时间区间内部用一个随时间变化的高斯扩散 @@MI5c67616d6d612874297a@@ 对其施加扰动。按定义，噪声 @@MI5c67616d6d612874297a@@ 在 @@MI743d30@@ 与 @@MI743d54@@ 处消失，从而保证过程恰好匹配端点边缘 @@MI5c70695f30@@ 与 @@MI5c70695f54@@。

**定理 4.19**（随机插值的性质（Albergo et al. (2025) 中的定理 2.6））随机插值 @@MI785f743d4928785f302c785f542c7429@@ 满足如下性质：

<div class="math-block">
$$
\partial_t p_t+\nabla\cdot(p_t v)=0
\tag{4.139}
$$
</div>

其中速度场定义为时间导数的期望：

<div class="math-block">
$$
v(x,t)=E_{p_t}[\dot x_t\mid x_t=x]=E[\partial_t I(x_0,x_T,t)+\dot\gamma(t)z\mid x_t=x]
\tag{4.140}
$$
</div>

它在密度函数 @@MI705f74287829@@ 的定义域上有界：

<div class="math-block">
$$
\forall t\in[0,T]:\qquad \int_{\mathbb R^d}\|v(x,t)\|^2p_t(x)\,dx<\infty
\tag{4.141}
$$
</div>

**证明。** 我们从随机变量 @@MI785f743d4928785f302c785f542c74292b5c67616d6d612874297a@@ 的密度 @@MI705f74287829@@ 的 Fourier 变换 @@MI46285c6f6d6567612c74295b705f745d@@ 的定义出发：

<div class="math-block">
$$
F(\omega,t)[p_t]=\int_{\mathbb R^d}e^{i\omega\cdot x_t}p_t(x)=E\big[e^{i\omega\cdot x_t}\big]=E\Big[e^{i\omega\cdot(I(x_0,x_T,t)+\gamma(t)z)}\Big]
\tag{4.142}
$$
</div>

其中 @@MI5c6f6d6567615c696e5c6d617468626220525e64@@ 是 @@MI64@@ 维 Fourier 频率变量。为证明 @@MI705f74287829@@ 满足 (4.139) 中的连续性方程，可以对其 Fourier 变换 @@MI46285c6f6d6567612c74295b705f745d@@ 取时间导数，得到：

<div class="math-block">
$$
\begin{aligned}
\partial_t F(\omega,t)[p_t]&=\partial_t E\Big[e^{i\omega\cdot(I(x_0,x_T,t)+\gamma(t)z)}\Big]=E\Big[\partial_t e^{i\omega\cdot(I(x_0,x_T,t)+\gamma(t)z)}\Big]\\
&=E\Big[e^{i\omega\cdot x_t}\partial_t\big(i\omega\cdot(I(x_0,x_T,t)+\gamma(t)z)\big)\Big]\\
&=i\omega\cdot E\Big[e^{i\omega\cdot x_t}\underbrace{(\partial_t I(x_0,x_T,t)+\dot\gamma(t)z)}_{(\star)}\Big]
\end{aligned}
\tag{4.143}
$$
</div>

现在可以应用全期望公式 @@MI455b585d3d455b455b585c6d696420595d5d@@，把 @@MI285c7374617229@@ 写成关于条件 @@MI585f743d78@@ 的条件期望：

<div class="math-block">
$$
\begin{aligned}
\partial_t F(\omega,t)[p_t]&=i\omega\cdot E\Big[e^{i\omega\cdot x_t}(\partial_t I(x_0,x_T,t)+\dot\gamma(t)z)\Big]\\
&=i\omega\cdot E\Big[e^{i\omega\cdot x}E\big[(\partial_t I(x_0,x_T,t)+\dot\gamma(t)z)\mid X_t=x\big]\Big]\\
&=i\omega\cdot\int_{\mathbb R^d}e^{i\omega\cdot x}\underbrace{E\big[(\partial_t I(x_0,x_T,t)+\dot\gamma(t)z)\mid X_t=x\big]}_{=:v(x,t)}p_t(x)\,dx\\
&=i\omega\cdot\int_{\mathbb R^d}e^{i\omega\cdot x}v(x,t)p_t(x)\,dx
\end{aligned}
\tag{4.144}
$$
</div>

接下来说明 @@MI2d5c6e61626c615c63646f742876705f7429@@ 的 Fourier 变换恰好是 @@MI695c6f6d6567612046285c6f6d6567612c74295b76705f745d@@。由于 @@MI5c6e61626c615c63646f742876705f74293d5c73756d5f7b6a3d317d5e645c7061727469616c5f7b785f6a7d2876705f74295f6a@@，有：

<div class="math-block">
$$
\begin{aligned}
F(\omega,t)[-\nabla\cdot(vp_t)]&=-\sum_{j=1}^d\int_{\mathbb R^d}\underbrace{e^{i\omega\cdot x}}_{u}\underbrace{\partial_{x_j}(vp_t)_j}_{dv/dx}\\
&=\underbrace{\Big[e^{i\omega\cdot x}(vp_t)\Big]_{-\infty}^{\infty}}_{=0}+\sum_{j=1}^d\int_{\mathbb R^d}(vp_t)_j\partial_{x_j}\big(e^{i\omega\cdot x}\big)\,dx\\
&=\sum_{j=1}^d\int_{\mathbb R^d}(vp_t)_j\partial_{x_j}\Big(e^{i\sum_{\ell=1}^d\omega_\ell x_\ell}\Big)dx=\sum_{j=1}^d\int_{\mathbb R^d}(vp_t)_j\big(i\omega_j e^{i\omega\cdot x}\big)\,dx\\
&=\sum_{j=1}^d i\omega_j\int_{\mathbb R^d}e^{i\omega\cdot x}(vp_t)_j\,dx=i\omega\cdot\int_{\mathbb R^d}e^{i\omega\cdot x}vp_t\,dx
\end{aligned}
\tag{4.145}
$$
</div>

这证明了 @@MI76@@ 与 @@MI705f74@@ 在实空间中满足连续性方程：

<div class="math-block">
$$
\partial_t F(\omega,t)[p_t]=F(\omega,t)[-\nabla\cdot(vp_t)]\ \Longrightarrow\ \partial_t p_t=-\nabla\cdot(vp_t)
\tag{4.146}
$$
</div>

证毕。@@MI5c737175617265@@

在确立了随机插值的基本性质之后，我们注意到它们诱导出一族随时间演化的密度 @@MI28705f74295f7b745c696e5b302c545d7d@@，由连续性方程 (4.139) 支配。这个方程刻画了速度场 @@MI76@@ 下的确定性质量输运，构成最优传输的核心动力学约束。特别地，随机插值提供了一种构造性方式，用来定义在端点分布之间输运概率质量的容许轨迹。

然而，随机插值虽然描述了合法的输运动力学，却还没有指定哪条轨迹是最优的。SB 问题通过在所有满足同一组边缘约束的容许路径中，选出在路径空间 KL 散度意义下最接近某个参考随机过程的那一条，来消除这一歧义。下面说明，这种最优性可以通过随机控制来表达：速度场 @@MI76@@ 由一个受控漂移来参数化，该漂移在匹配给定边缘的同时最小化一个二次控制代价。

我们首先回忆（动态 SB 问题），它要求确定最优控制漂移与密度演化 @@MI28755e5c737461722c705e5c737461725f7429@@，使它们求解如下最小化问题：

<div class="math-block">
$$
\inf_{(u,p_t)}\Big[\int_0^T\int_{\mathbb R^d}\frac12\|u(x,t)\|^2p_t(x)\,dx\,dt\Big]\quad\text{s.t.}\quad
\begin{cases}
\partial_t p_t=-\nabla\cdot(p_t u)+\epsilon\Delta p_t\\
p_0=\pi_0,\quad p_T=\pi_T
\end{cases}
\tag{4.147}
$$
</div>

它可以改写为求解如下（HJB–FP 系统）：

<div class="math-block">
$$
\begin{cases}
\partial_t\psi_t+\dfrac12\|\nabla\psi_t\|^2=-\epsilon\Delta\psi_t\\[4pt]
\partial_t p^\star_t+\nabla\cdot(p^\star_t u^\star)=\epsilon\Delta p^\star_t
\end{cases}
\quad\text{s.t.}\quad
\begin{cases}
p^\star_0=\pi_0\\
p^\star_T=\pi_T
\end{cases}
\tag{4.148}
$$
</div>

这里我们简化了设定：取 @@MI665c657175697630@@，@@MI5c657073696c6f6e3d5c64667261637b5c7369676d615f745e327d7b327d@@。

在构造求解 SB 问题的随机插值之前，我们先定义一个生成 (4.147) 中 SB 最优密度 @@MI705e5c737461725f74@@ 的可逆映射。

**定义 4.20**（可逆映射）定义可逆映射 @@MI4d3a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@，其中 @@MI4d2c4d5e7b2d317d5c696e20435e31285b302c545d2c28435f64285c6d617468626220525e6429295e6429@@，满足：

<div class="math-block">
$$
p^\star_t(x)=M(\cdot,t)_\#N(0,I_d)
\tag{4.149}
$$
</div>

换言之，给定高斯随机变量 @@MI7a5c73696d204e28302c495f6429@@，有 @@MI785f743d4d287a2c74295c73696d20705e5c737461725f74@@。

在可逆映射存在的前提下，现在可以推导出求解 SB 问题的随机插值。

**引理 4.21**（SB 解的随机插值形式（Albergo et al. (2025) 中的引理 3.12））在定义 4.20 中的可逆映射 @@MI4d@@ 存在的前提下，求解动态 SB 问题的最优密度 @@MI705e5c737461725f74@@ 可以写成如下形式的随机插值：

<div class="math-block">
$$
x_t=M\big(\alpha(t)M^{-1}(x_0,0)+\beta(t)M^{-1}(x_T,T),\,t\big)+\gamma(t)z
\tag{4.150}
$$
</div>

其中 @@MI5c616c7068615e322874292b5c626574615e322874292b5c67616d6d615e322874293d31@@。这相当于把定义 4.18 中的插值函数取为 @@MI4928785f302c785f542c74293d4d5c626967285c616c7068612874294d5e7b2d317d28785f302c30292b5c626574612874294d5e7b2d317d28785f542c54295c62696729@@。

**证明。** 直观上，本引理说明：(4.148) 中 HJB–FP 系统的解，其密度 @@MI705e5c737461725f74@@ 恰好是 (4.150) 中定义的随机变量的分布。

按映射 @@MI4d285c63646f742c7429@@ 的定义，它把标准高斯输运到时刻 @@MI74@@ 的目标密度 @@MI705e5c737461725f74@@，因此逆映射 @@MI4d5e7b2d317d285c63646f742c7429@@ 必须把目标密度 @@MI705e5c737461725f74@@ 输运回标准高斯，于是有：

<div class="math-block">
$$
x_0\sim\pi_0,\qquad M^{-1}(x_0,0)\sim N(0,I_d)
\tag{4.151}
$$
</div>

<div class="math-block">
$$
x_T\sim\pi_T,\qquad M^{-1}(x_T,T)\sim N(0,I_d)
\tag{4.152}
$$
</div>

由于 @@MI7a5c73696d204e28302c495f6429@@ 同样采自标准高斯，且在随机插值构造中 @@MI785f302c785f542c7a@@ 相互独立地抽取，因此独立标准高斯的线性组合

<div class="math-block">
$$
\alpha(t)M^{-1}(x_0,0)+\beta(t)M^{-1}(x_T,T)+\gamma(t)z\sim N\big(0,\alpha^2(t)I_d+\beta^2(t)I_d+\gamma^2(t)I_d\big)=N(0,I_d)
\tag{4.153}
$$
</div>

是一个零均值、协方差为 @@MI285c616c7068615e322874292b5c626574615e322874292b5c67616d6d615e3228742929495f64@@ 的高斯。由于我们定义了 @@MI5c616c7068615e322874292b5c626574615e322874292b5c67616d6d615e322874293d31@@，它就是标准高斯 @@MI4e28302c495f6429@@。因此，可以对线性组合 (4.153) 应用映射 @@MI4d285c63646f742c7429@@ 的定义，得到服从目标分布 @@MI705e5c737461725f74@@ 的随机变量：

<div class="math-block">
$$
x_t=M\big(\alpha(t)M^{-1}(x_0,0)+\beta(t)M^{-1}(x_T,T),\,t\big)+\gamma(t)z\sim p^\star_t
\tag{4.154}
$$
</div>

证毕。@@MI5c737175617265@@

引理 4.21 表明，HJB–FP 系统的解密度 @@MI705e5c737461725f74@@ 可以取为如下随机变量的分布：在 Gaussian 空间中对来自终端边缘的样本 @@MI785f305c73696d5c70695f30@@ 与 @@MI785f545c73696d5c70695f54@@ 作插值。这确立了生成 Schrödinger 桥边缘的最优插值 @@MI495e5c73746172@@ 的形式。现在，我们可以推导出一个目标，其最小化者能恢复这个最优插值 @@MI495e5c73746172@@。

**命题 4.22**（用随机插值求解 SB 问题（Albergo et al. (2025) 中的定理 3.13））定义一个标量函数 @@MI5c67616d6d612874293a5b302c545d5c746f5b302c3129@@，它在两端时刻取零（即 @@MI5c67616d6d612830293d5c67616d6d612854293d30@@），在中间时刻非零（即 @@MI5c666f72616c6c20745c696e28302c54292c5c205c67616d6d612874293e30@@），且满足 @@MI5c67616d6d615c696e20435e322828302c542929@@ 与 @@MI5c67616d6d615e325c696e20435e31285b302c545d29@@。

那么，给定独立的 @@MI785f302c785f542c7a@@，考虑关于 @@MI5c68617420495c696e20435e31285b302c545d2c28435e31285c6d617468626220525e645c74696d65735c6d617468626220525e6429295e6429@@ 与 @@MI5c68617420755c696e20435e30285b302c545d2c28435e31285c6d617468626220525e6429295e6429@@ 的如下 max–min 问题：

<div class="math-block">
$$
\max_{\hat I}\min_{\hat u}\ \int_0^T E\Big[\frac12\|\hat u(x,t)\|^2-\Big(\partial_t\hat I(x_0,x_T,t)+\big(\dot\gamma(t)-\epsilon\gamma^{-1}(t)\big)z\Big)\cdot\hat u(x,t)\Big]dt
\tag{4.155}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad
\begin{cases}
x_t=\hat I(t,x_0,x_T)+\gamma(t)z\\
x_0\sim\pi_0,\quad x_T\sim\pi_T,\quad z\sim N(0,I_d)
\end{cases}
\tag{4.156}
$$
</div>

在可逆映射 @@MI4d@@ 存在的前提下，所有最优的 @@MI28495e5c737461722c755e5c7374617229@@ 都产生随机插值 @@MI785f743d495e5c7374617228785f302c785f542c74292b5c67616d6d612874297a@@，其边缘 @@MI705e5c737461725f74@@ 满足如下形式的连续性方程：

<div class="math-block">
$$
\partial_t p_t=-\nabla\cdot(\hat p_t\hat v)
\tag{4.157}
$$
</div>

其中 @@MI5c6861742076@@ 是计入 @@MI5c67616d6d612874297a@@ 所诱导的高斯扰动的有效速度场。

**证明。** 为证明这一点，我们首先定义随机插值的有效速度 @@MI5c6861742076@@，并把目标改写为关于 @@MI5c6861742076@@ 的优化。然后，用 Lagrange 乘子写出带约束的目标并求其最优解。首先，把 Fokker–Planck 方程改写为有效速度必须满足的连续性约束：

<div class="math-block">
$$
\partial_t p_t=-\nabla\cdot(\hat p_t v)+\epsilon\Delta\hat p_t\ \Longrightarrow\ \partial_t p_t=-\nabla\cdot(\hat p_t v)+\epsilon\nabla\cdot\nabla\hat p_t\ \Longrightarrow\ \partial_t p_t=-\nabla\cdot\big(\hat p_t\underbrace{(v-\epsilon\nabla\log\hat p_t)}_{=:\hat v}\big)
\tag{4.158}
$$
</div>

为定义计入高斯扰动贡献的有效速度，需要纳入 @@MI5c657073696c6f6e5c6e61626c615c6c6f675c68617420705f74@@。由于随机插值定义为 @@MI785f743d4928785f302c785f542c74292b5c67616d6d612874297a@@，给定 @@MI28785f302c785f5429@@ 时 @@MI785f74@@ 的条件分布是方差为 @@MI5c67616d6d615e32287429@@ 的高斯。高斯变量的一个标准恒等式表明：

<div class="math-block">
$$
E[z\mid X_t=x]=-\gamma(t)\nabla\log\hat p_t(x)
\tag{4.159}
$$
</div>

其中 @@MI5c68617420705f74@@ 是 @@MI785f74@@ 的密度。因此有：

<div class="math-block">
$$
-\epsilon\gamma^{-1}(t)E[z\mid X_t=x]=\epsilon\nabla\log\hat p_t(x)
\tag{4.160}
$$
</div>

现在，可以定义平均有效速度：

<div class="math-block">
$$
\hat v(x,t):=E\big[\partial_t\hat I(x_0,x_T,t)+(\dot\gamma(t)-\epsilon\gamma^{-1}(t))z\mid X_t=x\big]
\tag{4.161}
$$
</div>

其中 @@MI2d5c657073696c6f6e5c67616d6d615e7b2d317d287429@@ 修正高斯扰动。然后，把原目标中的期望改写为积分，有：

<div class="math-block">
$$
\begin{aligned}
&\max_{\hat I}\min_{\hat u}\int_0^T E\Big[\frac12\|\hat u(\hat x_t,t)\|^2-\Big(\partial_t\hat I(x_0,x_T,t)+\big(\dot\gamma(t)-\epsilon\gamma^{-1}(t)\big)z\Big)\cdot\hat u(\hat x_t,t)\Big]dt\\
&\quad=\max_{\hat p,v}\min_{\hat u}\int_0^T\int_{\mathbb R^d}\Big[\frac12\|\hat u(x,t)\|^2-E\Big[\partial_t\hat I(x_0,x_T,t)+\big(\dot\gamma(t)-\epsilon\gamma^{-1}(t)\big)z\Big|X_t=x\Big]\cdot\hat u(x,t)\Big]\hat p_t(x)\,dx\,dt\\
&\quad=\max_{\hat p,v}\min_{\hat u}\int_0^T\int_{\mathbb R^d}\Big[\frac12\|\hat u(x,t)\|^2\hat p_t(x)-\hat v(x,t)\cdot\hat u(x,t)\Big]\hat p_t(x)\,dx\,dt
\end{aligned}
\tag{4.162}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad \partial_t\hat p_t+\nabla\cdot(v\hat p_t)=\epsilon\Delta\hat p_t,\qquad \hat p_0=\pi_0,\quad \hat p_T=\pi_T
$$
</div>

用 Lagrange 乘子 @@MI5c7073695f74287829@@、@@MI5c6574615f30287829@@ 与 @@MI5c6574615f54287829@@ 把 (4.162) 写成无约束目标，得到：

<div class="math-block">
$$
\begin{aligned}
\max_{\hat p,\hat v}\min_{\hat u}\bigg(&\int_0^T\int_{\mathbb R^d}\Big[\frac12\|\hat u(x,t)\|^2\hat p_t(x)-\hat v(x,t)\cdot\hat u(x,t)\Big]\hat p_t(x)\,dx\,dt\\
&-\int_0^T\int_{\mathbb R^d}\psi_t(x)\big(\partial_t\hat p_t(x)+\nabla\cdot(\hat v(x,t)\hat p_t(x))\big)\,dx\,dt\\
&+\int_{\mathbb R^d}\eta_0(x)(\hat p_0(x)-\pi_0(x))\,dt+\int_{\mathbb R^d}\eta_T(x)(\hat p_T(x)-\pi_T(x))\,dt\bigg)
\end{aligned}
\tag{4.163}
$$
</div>

逐点最小化 Lagrange 量的最优 @@MI28705e5c737461725f742c755e5c7374617229@@ 满足如下最优性条件：

(i) 关于 @@MI5c7073695f74287829@@ 变分，施加：

<div class="math-block">
$$
\partial_t\hat p_t+\nabla\cdot(\hat v\hat p_t)=0
\tag{4.164}
$$
</div>

(ii) 关于 @@MI5c6861742075@@ 变分，施加：

<div class="math-block">
$$
\frac{\partial}{\partial u}\Big(\frac12\|\hat u\|^2p_t-\hat u\cdot(\hat v\hat p_t)\Big)=\hat u\hat p_t-(\hat v\hat p_t)=0\ \Longrightarrow\ u^\star=\hat v
\tag{4.165}
$$
</div>

(iii) 由于 @@MI285c68617420765c68617420705f7429@@ 出现在 @@MI2d5c68617420755c63646f74285c68617420765e5c737461725c68617420705f7429@@ 与 @@MI5c7073695f742878295c6e61626c615c63646f74285c68617420765c68617420705f7429@@ 中，可以分部积分得到：

<div class="math-block">
$$
\begin{aligned}
-\int\hat u\cdot(\hat v\hat p_t)-\int\psi_t\nabla\cdot(\hat v\hat p_t)&=-\int\hat u\cdot(\hat v\hat p_t)-\underbrace{[\psi_t(x)(\hat v\hat p_t)]_{-\infty}^{\infty}}_{=0}+\int\nabla\psi_t\cdot(\hat v\hat p_t)\\
&=-\int\hat u\cdot(\hat v\hat p_t)+\int\nabla\psi_t\cdot(\hat v\hat p_t)=\int(\nabla\psi_t-\hat u)\cdot(\hat v\hat p_t)\\
&\Longrightarrow\ \nabla\psi_t-u^\star=0
\end{aligned}
\tag{4.166}
$$
</div>

(iv) 把依赖 @@MI5c68617420705f74@@ 的项（不含先前已处理的 @@MI5c68617420765c68617420705f74@@ 项）分离出来，并分部积分以提出 @@MI5c68617420705f74@@，有：

<div class="math-block">
$$
\begin{aligned}
\int_0^T\int_{\mathbb R^d}\Big[\frac12\|\hat u\|^2\hat p_t-\psi_t\partial_t\hat p_t\Big]dx\,dt&=\int_0^T\int_{\mathbb R^d}\Big[\frac12\|\hat u\|^2\hat p_t+(\partial_t\psi_t)\hat p_t\Big]dx\,dt\\
&=\int_0^T\int_{\mathbb R^d}\underbrace{\Big[\frac12\|\hat u\|^2+(\partial_t\psi_t)\Big]}_{\text{在极小点逐点为零}}\hat p_t\,dx\,dt\\
&\Longrightarrow\ \partial_t\psi_t+\frac12\|u^\star\|^2=0
\end{aligned}
\tag{4.167}
$$
</div>

(v) 关于 @@MI5c6574615f30287829@@ 与 @@MI5c6574615f54287829@@ 变分，得到 @@MI705e5c737461725f303d5c70695f30@@ 与 @@MI705e5c737461725f543d5c70695f54@@。

综合起来，(ii) 与 (iii) 给出 @@MI755e5c737461723d5c6e61626c615c7073695f74@@，代入 (i) 便得到如下系统：

<div class="math-block">
$$
\begin{cases}
\partial_t\psi_t+\dfrac12\|\nabla\psi_t\|^2=0\\[4pt]
\partial_t p^\star_t+\nabla\cdot(p^\star_t\nabla\psi_t)=0
\end{cases}
\quad\text{s.t.}\quad
\begin{cases}
p_0=\pi_0\\
p_T=\pi_T
\end{cases}
\tag{4.168}
$$
</div>

这正是 (4.148) 中给出的、扩散趋于零时 SB 问题的解所满足的 HJB–FP 系统——因为高斯扩散通过有效速度 @@MI5c6861742076@@ 被吸收进了边缘密度 @@MI705f74@@。给定定义 4.20 中产生最优密度 @@MI705e5c737461725f74@@ 的可逆映射存在，求解 (4.155) 中原 max–min 目标的这一对 @@MI28495e5c737461722c755e5c7374617229@@ 便存在，并且我们已经证明它给出 @@MI785f743d495e5c7374617228785f302c785f542c74292b5c67616d6d612874297a@@ 的最优密度 @@MI785f745c73696d20705e5c737461725f74@@。@@MI5c737175617265@@

这一结果表明，随机插值给出了 Schrödinger 桥动力学 @@MI28755e5c737461722c705e5c737461725f7429@@ 的一种替代表示：其中最优控制场与速度场相互吻合，均由 Lagrange 乘子的梯度 @@MI5c6e61626c615c7073695f74@@ 给出，从而得到刻画 SB 解最优性条件的耦合 HJB–FP 系统。因此，从 @@MI785f743d495e5c7374617228785f302c785f542c74292b5c67616d6d612874297a@@（@@MI7a5c73696d204e28302c495f6429@@）中采样，所生成的轨迹的边缘与 SB 路径测度 @@MI505e5c73746172@@ 的边缘密度流 @@MI705e5c737461725f74@@ 一致。

## 4.7 第 4 章结语

本节从多个角度探讨了构造 Schrödinger 桥的理论基础。虽然各方法的数学出发点不同，但它们最终都归结为同一种形式：一个 Markov 控制漂移，对无控的参考动力学做最小修正，使其重建出规定的边缘分布。

本节的关键要点是：随机桥并不是任意的条件过程，而是参考扩散的最小熵修正——它在保留桥结构的同时，引入尽可能小的动力学调整。这一调整始终以某个对数势的梯度出现，从而为 Schrödinger 桥的结构提供了统一的视角。

因此，本节引入的各种构造都可以理解为识别“修正参考动力学的最优控制漂移”的不同途径：

(i) **条件桥的混合（第 4.1 节）**：本节说明，动态 SB @@MI505e5c73746172@@ 可以表示为端点条件随机桥的混合，其端点取自最优端点律 @@MI28785f302c785f54295c73696d5c70695e5c737461725f7b302c547d@@，并可用条件漂移 @@MI7528782c743b785f302c785f5429@@ 来构造。这种分解把 SB 问题分为两部分：估计最优静态耦合，以及学习条件桥动力学。

(ii) **时间反演公式（第 4.2 节）**：本节说明，时间反演公式给出一个后向修正项 @@MI5c6e61626c615c6c6f6720705f7b542d737d287829@@，它对应于基于 score 的生成建模中的 score 函数。这一提法建模的是无控前向过程的端点条件桥。

(iii) **前向–后向 SDE（第 4.3 节）**：本节分析了前向–后向理论如何把时间反演公式推广到前向过程含有非确定性控制漂移 @@MI5c6e61626c615c6c6f675c7661727068695f74287829@@ 的情形，由此得到通过前向–后向 SDE 系统演化的后向控制漂移 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f74287829@@。

(iv) **Doob h-变换（第 4.4 节）**：本节定义了一个 h-函数 @@MI6828782c7429@@，它按 @@MI743d5c746175@@ 时的势对路径转移重新加权。重加权后的路径测度 @@MI505e68@@ 由带修正项 @@MI5c6e61626c615c6c6f67206828782c7429@@ 的 SDE 定义。通过取 @@MI6828782c74293a3d455f515b5c7661727068695f5428585f54295c6d696420585f743d785d@@，我们说明倾斜后的路径测度恢复出 Schrödinger 桥 @@MI505e5c73746172@@。

(v) **Markov 投影与 reciprocal 投影（第 4.5 节）**：本节说明，最优 Schrödinger 桥 @@MI505e5c73746172@@ 可以解释为两个投影之间的平衡点：一个是到 Markov 路径测度空间的投影，另一个是到 reciprocal 类 @@MI5c6d61746863616c2052285129@@（包含参考路径 @@MI51@@ 下的桥的混合）的投影。在这一提法中，最优漂移表示为目标条件路径测度下的期望 @@MI455f7b5c50695f7b545c6d696420747d7d5b5c6e61626c615c6c6f6720515f7b545c6d696420747d28585f545c6d696420585f74295c6d696420585f745d@@。

(vi) **随机插值（第 4.6 节）**：随机插值框架把桥表示为 @@MI785f743d495e5c7374617228785f302c785f542c74292b5c67616d6d612874297a@@，其中 @@MI495e5c73746172@@ 是样本 @@MI785f305c73696d5c70695f30@@ 与 @@MI785f545c73696d5c70695f54@@ 之间的最优插值，@@MI7a5c73696d204e28302c495f6429@@ 是高斯噪声。我们说明，所诱导的速度场满足刻画 Schrödinger 桥动力学的最优性条件。

本节为在规定的端点分布之间构造随机桥（即求解（动态 SB 问题））提供了有原则的框架；而近年来生成建模的进展催生了各种专门的 Schrödinger 桥提法，以适应不同的建模假设与问题设定。这些变体在几个方向上扩展了原框架：从替代的参考过程，到 mean-field 交互、不平衡质量输运，以及多边缘与多模态约束。在下一节中，我们将分析其中的几种问题变体，讨论它们如何修改动态 SB 问题的提法，同时保留其核心原则：构造与参考过程偏离最小、并匹配规定边缘分布的随机动力学。
