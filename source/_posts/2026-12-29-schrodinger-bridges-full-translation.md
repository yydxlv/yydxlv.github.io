---
title: "薛定谔桥基础：全文翻译"
date: 2026-12-29 10:00:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)

《面向生成式建模的 Schrödinger 桥基础》（Foundations of Schrödinger Bridges for Generative Modeling）

作者：Sophia Tang，宾夕法尼亚大学计算机与信息科学系（Department of Computer and Information Science, University of Pennsylvania）；通信邮箱：sophtang@seas.upenn.edu

arXiv:2603.18992v1 [cs.LG]，19 Mar 2026

## 摘要

在现代生成式建模框架（包括扩散模型、基于分数的模型和流匹配）的核心，是通过概率空间中的随机路径把简单的先验分布变换为复杂的目标分布这一任务。Schrödinger 桥为这些方法提供了一个统一的原则，把问题表述为：在边缘分布约束之下，确定一个相对于预先给定的参考过程具有最小熵偏差的最优随机桥。本指南发展 Schrödinger 桥问题的数学基础，取材于最优传输、随机控制和路径空间优化，并聚焦其动态表述及其与现代生成式建模的直接联系。我们从第一性原理出发构建一套构造 Schrödinger 桥的完整工具箱，并展示这些构造如何导出广义的以及面向具体任务的计算方法。

## 第 1 章 静态 Schrödinger 桥问题

我们从 Schrödinger 桥在经典最优质量传输（optimal mass transport, OMT）问题中的起源出发——包括 Monge 与 Kantorovich 两种表述——开始对 Schrödinger 桥的深入探讨。这一视角自然地把静态 Schrödinger 桥问题刻画为 OMT 问题的一种概率正则化，从而将确定性传输理论与随机过程以及熵最小化联系起来¹。

> 脚注 1：由于本指南聚焦于面向生成建模的 Schrödinger 桥，我们分析最优传输与熵正则最优传输，意在将其与第 2 节中的动态问题联系起来。关于熵正则 OT 更全面的论述，请读者参阅 Nutz (2021)。

### 1.1 最优质量传输问题

Schrödinger 桥问题的起源可以追溯到最优质量传输（OMT）问题 (Villani, 2021)，它定义了一个分布中的点到另一个分布中的点的最优映射。本节介绍 OMT 问题的 Monge 表述与 Kantorovich 表述，这是理解如何在概率分布之间最优地传输质量的起点。

考虑两个概率分布 @@MI5c70695f30205c696e205c6d61746863616c7b507d285829@@ 与 @@MI5c70695f30205c696e205c6d61746863616c7b507d285929@@，以及传输代价函数 @@MI6328782c7929203a2058205c74696d65732059205c746f205c6d61746862627b527d@@，它决定把单位质量从 @@MI78205c696e2058@@ 传输到 @@MI79205c696e2059@@ 的代价。我们还将传输映射 @@MI4d203a2058205c746f2059@@（把 @@MI5c70695f54@@ 生成为 @@MI5c70695f30@@ 的推前，即 @@MI4d5f5c23205c70695f30203d205c70695f54@@）构成的空间定义为：

<div class="math-block">
$$
\mathcal{T}(\pi_0, \pi_T) = \{ M : X \to Y \mid M_\# \pi_0 = \pi_T \} \tag{1.1}
$$
</div>

在所有传输映射中，Monge 的 OMT 问题寻找使传输代价最小的最优映射 @@MI4d5e5c73746172@@。

**定义 1.1**（Monge 最优质量传输问题）给定概率分布 @@MI5c70695f30205c696e205c6d61746863616c7b507d285829@@ 与 @@MI5c70695f30205c696e205c6d61746863616c7b507d285929@@ 以及代价函数 @@MI63203a2058205c74696d65732059205c746f205c6d61746862627b527d@@，Monge 的 OMT 问题旨在寻找最优传输映射 @@MI4d5e5c73746172@@，使下式最小：

<div class="math-block">
$$
\inf_{M \in \mathcal{T}(\pi_0, \pi_T)} \left\{ \int_X c(x, M(x))\, d\pi_0(x) \;\middle|\; M : X \to Y,\; M_\# \pi_0 = \pi_T \right\} \tag{Monge's OMT Problem}
$$
</div>

关键在于，当分布 @@MI5c70695f30@@ 的质量集中在单个点（例如一个 Dirac delta）、而 @@MI5c70695f54@@ 集中在多个点（例如两个各带分数质量的 Dirac delta）时，(Monge's OMT Problem) 可能是不适定的问题、没有解：此时必须把质量分裂才能到达两个目标，而确定性传输映射构成的空间 @@MI5c6d61746863616c7b547d285c70695f302c205c70695f5429@@ 是空的。为避免这种不适定的可能，Kantorovich 把 OMT 问题定义为在最优耦合空间 @@MI5c70695f7b302c547d205c696e205c5069285c70695f302c205c70695f5429@@ 上的优化问题，该空间定义为：

<div class="math-block">
$$
\Pi(\pi_0, \pi_T) = \left\{ \pi_{0,T} \in \mathcal{P}(X \times Y) \;\middle|\; (\mathrm{proj}_X)_\# \pi_{0,T} = \pi_0,\; (\mathrm{proj}_Y)_\# \pi_{0,T} = \pi_T \right\} \tag{1.2}
$$
</div>

其中 @@MI285c6d617468726d7b70726f6a7d5f58295f5c23205c70695f7b302c547d@@ 是 @@MI5c70695f7b302c547d@@ 的 @@MI58@@-边缘分布，@@MI59@@ 方向同理。@@MI5c5069285c70695f302c205c70695f5429@@ 永不为空，因为它总是包含乘积测度 @@MI5c70695f30205c6f74696d6573205c70695f54@@。

**定义 1.2**（Kantorovich 最优质量传输问题）给定概率分布 @@MI5c70695f30205c696e205c6d61746863616c7b507d285829@@ 与 @@MI5c70695f30205c696e205c6d61746863616c7b507d285929@@ 以及代价函数 @@MI63203a2058205c74696d65732059205c746f205c6d61746862627b527d@@，Kantorovich 的 OMT 问题旨在寻找最优耦合 @@MI5c70695e5c737461725f7b302c547d@@，使下式最小：

<div class="math-block">
$$
\inf_{\pi_{0,T}} \left\{ \int_{X \times Y} c(x,y)\, d\pi_{0,T}(x,y) \;\middle|\; \pi_{0,T} \in \Pi(\pi_0, \pi_T) \right\} \tag{Kantorovich's OMT Problem}
$$
</div>

虽然 Kantorovich 对 OMT 问题的表述保证了最优耦合的存在性，但由此得到的问题仍是一个关于 @@MI5c70695f7b302c547d205c696e2058205c74696d65732059@@ 的线性优化问题，容易出现非唯一且确定性的映射：对每个状态 @@MI78205c73696d205c70695f30@@，分布 @@MI5c70695f7b302c547d28782c205c63646f7429205c696e205c6d61746863616c7b507d285929@@ 是稀疏的、集中在少数几个点上。为得到更平滑、在统计意义上更有意义的耦合，我们将考虑熵正则化作为一种优化随机耦合的策略：其中每个状态 @@MI78205c73696d205c70695f30@@ 在可能映射之上给出一个平滑的分布 @@MI5c70695f7b302c547d28782c205c63646f7429@@。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_1.webp" alt="图 1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 1</span>相对熵（Kullback-Leibler (KL) 散度）示意图。状态空间 @@MI58205c7375627365746571205c6d61746862627b527d@@ 上两个一维概率分布 @@MI702c2071205c696e205c6d61746863616c7b507d285829@@ 之间的 KL 散度 @@MI5c6d617468726d7b4b4c7d2870205c706172616c6c656c207129@@。左图显示相互独立的分布，右图显示 @@MI70205c6c6f67205c667261637b64707d7b64717d@@ 的带符号贡献，对其积分即得到 KL 散度，用以刻画 @@MI71@@ 对 @@MI70@@ 的近似程度。</figcaption>
</figure>

### 1.2 概率空间上的熵

在引入熵正则最优传输（它引出静态 Schrödinger 桥问题）之前，我们需要先确立熵的概念。从概念上说，熵度量的是一个概率测度相对于另一个概率测度的不确定性。我们在下面的定义中将其形式化²。

> 脚注 2：本节用 @@MI702c205c74696c64657b707d205c696e205c6d61746863616c7b507d285829@@ 表示 @@MI58@@ 上任意概率测度，用 @@MI712c205c74696c64657b717d205c696e205c6d61746863616c7b507d285929@@ 表示 @@MI59@@ 上任意概率测度，而非沿用前言中的定义。

**定义 1.3**（概率测度之间的熵）考虑可测状态空间 @@MI58205c7375627365746571205c6d61746862627b527d5e64@@ 上的两个概率测度 @@MI702c2071205c696e205c6d61746863616c7b507d285829@@。@@MI70@@ 相对于测度 @@MI71@@ 的熵定义为：

<div class="math-block">
$$
\mathrm{KL}(p \parallel q) := \begin{cases} \mathbb{E}_p\!\left[\log \dfrac{dp}{dq}\right] & q \ll p \\[6pt] \infty & q \not\ll p \end{cases} \tag{1.3}
$$
</div>

其中 @@MI71205c6c6c2070@@ 表示 @@MI71@@ 关于 @@MI70@@ 绝对连续，即对一切可测集 @@MI41205c73756273657465712058@@，有 @@MI70284129203d2030205c52696768746172726f772071284129203d2030@@。@@MI5c6d617468726d7b4b4c7d285c63646f74205c706172616c6c656c205c63646f7429@@ 也称为 Kullback-Leibler（KL）散度。

直观上，Kullback-Leibler（KL）散度 @@MI5c6d617468726d7b4b4c7d2870205c706172616c6c656c207129@@ 度量的是 @@MI70@@ 下对数似然比的期望，它表明当在 @@MI71@@ 下对由 @@MI70@@ 产生的数据进行建模时所额外付出的分布失配（图 1）。与通常的距离度量不同，KL 散度是不对称的：@@MI5c6d617468726d7b4b4c7d2870205c706172616c6c656c207129@@ 度量的是 @@MI71@@ 近似 @@MI70@@ 的好坏，而这并不等价于 @@MI70@@ 近似 @@MI71@@ 的好坏。因此，我们在熵正则最优传输与 Schrödinger 桥中使用 KL 散度来惩罚相对参考耦合或参考路径测度的偏离。

现在我们建立 KL 散度的链式法则：它把联合测度的 KL 散度分解为其边缘分布之间的散度与条件散度的期望。这一性质使我们能够把边缘约束下的 KL 散度分解为一个常数项和一个变量项。

**引理 1.4**（KL 散度的链式法则）给定两个联合概率测度 @@MI5c70695f7b582c597d2c205c7069275f7b582c597d205c696e205c6d61746863616c7b507d2858205c74696d6573205929@@，它们绝对连续，满足 @@MI5c70695f7b302c547d205c6c6c205c7069275f7b302c547d@@。记 @@MI58@@-边缘分布为 @@MI5c70695f58203a3d205c696e745f59205c70695f7b302c547d5c2c206479@@ 与 @@MI5c7069275f58203a3d205c696e745f59205c7069275f7b302c547d5c2c206479@@，给定 @@MI78205c696e2058@@ 时 @@MI59@@ 上的条件分布为 @@MI5c70695f7b595c6d696420587d@@ 与 @@MI5c7069275f7b595c6d696420587d@@。则 KL 散度分解为：

<div class="math-block">
$$
\mathrm{KL}(\pi_{X,Y} \parallel \pi'_{X,Y}) = \mathrm{KL}(\pi_X \parallel \pi_Y) + \mathbb{E}_{x \sim \pi_X}\!\left[\mathrm{KL}\!\left(\pi_{Y\mid X}(\cdot \mid x) \parallel \pi'_{Y\mid X}(\cdot \mid x)\right)\right] \tag{KL Divergence Chain Rule}
$$
</div>

证：这一证明可直接由 KL 散度的定义得到：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi_{X,Y} \parallel \pi'_{X,Y}) &= \int_{X \times Y} \log \frac{d\pi_{X,Y}}{d\pi'_{X,Y}} \, d\pi_{X,Y} = \int_{X \times Y} \log\!\left(\frac{d\pi_X}{d\pi'_X} \frac{d\pi_{Y\mid X}}{d\pi'_{Y\mid X}}\right) d\pi_{X,Y} \\
&= \underbrace{\int_{X \times Y} \log \frac{d\pi_X}{d\pi'_X} \, d\pi_{X,Y}}_{\text{只依赖 } x} \;+\; \int_X \underbrace{\int_Y \log \frac{d\pi_{Y\mid X}}{d\pi'_{Y\mid X}} \, d\pi_{Y\mid X}}_{=\,\mathrm{KL}(\pi_{Y\mid X} \parallel \pi'_{Y\mid X})} d\pi_X \\
&= \int_X \log \frac{d\pi_X}{d\pi'_X} \, d\pi_X + \int_X \mathrm{KL}(\pi_{Y\mid X} \parallel \pi'_{Y\mid X}) \, d\pi_X \\
&= \mathrm{KL}(\pi_X \parallel \pi'_X) + \mathbb{E}_{\pi_X}\!\left[\mathrm{KL}(\pi_{Y\mid X} \parallel \pi'_{Y\mid X})\right]
\end{aligned} \tag{1.4}
$$
</div>

至此完成了 KL 链式法则的证明。□

KL 链式法则揭示了相对熵如何在联合分布与条件分布之间分解。这一分解的直接推论是数据处理不等式，它形式化了这样一个想法：对两个概率测度施加相同的随机变换不会增大它们的散度。换句话说，当两个分布通过同一个 Markov 核时，所得分布至少和原来一样难以区分。

**引理 1.5**（数据处理不等式）给定两个概率测度 @@MI702c2071205c696e205c6d61746863616c7b507d285829@@ 以及把状态 @@MI78205c696e2058@@ 映射为 @@MI59@@ 上概率测度的 Markov 核 @@MI4b203a2058205c746f205c6d61746863616c7b507d285929@@，定义 @@MI5c74696c64657b717d2c205c74696c64657b707d205c696e205c6d61746863616c7b507d285929@@ 为：

<div class="math-block">
$$
\tilde{q}(y) := \int_X q(x) K(x,y)\, dx, \qquad \tilde{p}(y) := \int_X p(x) K(x,y)\, dx \tag{1.5}
$$
</div>

则它们满足 @@MI5c6d617468726d7b4b4c7d285c74696c64657b707d205c706172616c6c656c205c74696c64657b717d29205c6c65205c6d617468726d7b4b4c7d2870205c706172616c6c656c207129@@。

证：我们通过应用引理 1.4 的 KL 链式法则来证明。记经 Markov 核 @@MI4b@@ 变换后的联合概率测度为：

<div class="math-block">
$$
P(dx, dy) := p(dx) K(x, dy), \qquad Q(dx, dy) := p(dx) K(x, dy) \tag{1.6}
$$
</div>

其中 @@MI5c74696c64657b707d@@ 与 @@MI5c74696c64657b717d@@ 分别是 @@MI50@@ 与 @@MI51@@ 的 @@MI59@@-边缘分布：

<div class="math-block">
$$
\tilde{p}(y) = \int_X P(dx, dy)\, dx, \qquad \tilde{q}(y) = \int_X Q(dx, dy)\, dx \tag{1.7}
$$
</div>

对联合测度应用引理 1.4 的 KL 链式法则，得到：

<div class="math-block">
$$
\mathrm{KL}(P \parallel Q) = \mathrm{KL}(\tilde{p} \parallel \tilde{q}) + \underbrace{\mathbb{E}_{\tilde{p}}\!\left[\mathrm{KL}(P_{X\mid Y} \parallel Q_{X\mid Y})\right]}_{\ge 0} \ge \mathrm{KL}(\tilde{p} \parallel \tilde{q}) \tag{1.8}
$$
</div>

由于 KL 散度总是非负的，可得 @@MI5c6d617468726d7b4b4c7d285c74696c64657b707d205c706172616c6c656c205c74696c64657b717d29205c6c65205c6d617468726d7b4b4c7d2850205c706172616c6c656c205129@@。又因为 @@MI50@@ 与 @@MI51@@ 是把同一个核 @@MI4b@@ 分别作用于 @@MI70@@ 与 @@MI71@@ 得到的，条件分布 @@MI4b28782c20647929@@ 在 KL 散度中相消：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(P \parallel Q) &= \int_{X \times Y} \log\!\left(\frac{dP}{dQ}(x,y)\right) P(dx, dy) = \int_{X \times Y} \log\!\left(\frac{p(dx)}{q(dx)} \underbrace{\frac{K(x, dy)}{K(x, dy)}}_{=1}\right) P(dx, dy) \\
&= \int_{X \times Y} \log\!\left(\frac{dp}{dq}(x)\right) p(dx) K(x, dy) = \int_{X \times Y} \log\!\left(\frac{dp}{dq}(x)\right) p(dx) \underbrace{\int_Y K(x, dy)}_{=1} = \mathrm{KL}(p \parallel q)
\end{aligned} \tag{1.9}
$$
</div>

结合 (1.8) 与 (1.9)，我们有：

<div class="math-block">
$$
\mathrm{KL}(\tilde{p} \parallel \tilde{q}) \le \mathrm{KL}(p \parallel q) \tag{1.10}
$$
</div>

至此证明了数据处理不等式。□

现在，我们已经在概率空间上建立了作为不确定性度量的熵的概念，以及作为分布间可区分性度量的相对熵的概念，可以引入熵正则最优传输（EOT）问题了。在这一表述中，熵被用来正则化经典的最优质量传输问题：通过惩罚对参考耦合的偏离，得到一个稳定且具有唯一解的传输目标，同时使解在相对熵意义下保持接近某个预设的基准分布。

### 1.3 熵正则最优传输问题

在把最优质量传输（OMT）问题定义为寻找边缘分布之间使某个代价函数最小的传输方案之后，我们现在扩展这些思想，定义熵正则最优传输（EOT）问题 (Léonard, 2013; Nutz, 2021)，它向 Schrödinger 桥问题的表述又靠近了一步。

与 OMT 问题一样，EOT 问题在边缘分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间寻找一个最优传输方案 @@MI5c70695e5c737461725f7b302c547d205c696e205c5069285c70695f302c205c70695f5429@@。然而，与 OMT 问题不同的是，最优性不再仅仅由传输代价 @@MI6328782c7929@@ 决定，还由一个熵正则项 @@MI5c6d617468726d7b4b4c7d285c70695f7b302c547d205c706172616c6c656c207129@@ 决定，其中 @@MI71205c696e205c6d61746863616c7b507d2858205c74696d6573205929@@ 是定义在乘积空间上的参考耦合测度。

**定义 1.6**（熵正则最优传输（EOT）问题）考虑两个概率分布 @@MI5c70695f30205c696e205c6d61746863616c7b507d285829@@ 与 @@MI5c70695f54205c696e205c6d61746863616c7b507d285929@@ 以及代价函数 @@MI6328782c207929203a2058205c74696d65732059205c746f205b302c205c696e66747929@@，它定义把单位质量从状态 @@MI78205c696e2058@@ 传输到状态 @@MI79205c696e2059@@ 的代价。熵正则最优传输（EOT）问题旨在寻找最优传输方案 @@MI5c70695e5c737461725f7b302c547d@@，使下式最小：

<div class="math-block">
$$
\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \left\{ \int_{X \times Y} c(x, y)\, d\pi_{0,T}(x, y) + \alpha\,\mathrm{KL}(\pi_{0,T} \parallel q) \right\} \tag{Entropic OT Problem}
$$
</div>

其中 @@MI5c6d617468726d7b4b4c7d285c63646f74205c706172616c6c656c205c63646f7429@@ 是传输方案与一个固定概率测度 @@MI71205c696e205c6d61746863616c7b507d2858205c74696d6573205929@@ 之间的 KL 散度（定义 1.3）。

从 (Entropic OT Problem) 开始，我们就能看到 Schrödinger 问题的特征开始浮现。具体而言，我们强调 KL 散度是一种衡量与预先给定的参考耦合之间距离的度量，它防止最优传输耦合偏离该参考过远。这一惩罚由常数 @@MI5c616c706861205c696e205c6d61746862627b527d@@ 缩放：较小的取值会产生允许解偏离更多的耦合，较大的取值则连对参考动力学的微小偏离都会惩罚。首先，我们可以把 (Entropic OT Problem) 中最小化的代价泛函（参考测度取为 @@MI6471203a3d2064285c70695f30205c6f74696d6573205c70695f5429@@）定义为：

<div class="math-block">
$$
F(\pi_{0,T}) := \int_{X \times Y} c(x,y)\, d\pi_{0,T}(x,y) + \mathrm{KL}(\pi_{0,T} \parallel \pi_0 \otimes \pi_T) \tag{EOT Functional}
$$
</div>

现在，我们希望定义一个新的参考测度，把 (Entropic OT Problem) 化归为一个简单的 KL 最小化问题。为此，我们需要一种把代价积分吸收进 KL 最小化目标的方法。由于 KL 散度中的参考测度处在对数项的分母位置，我们把乘积参考测度乘以负代价函数与某个未知常数 @@MI5c616c706861@@ 的指数形式，这样在取 KL 时它就转化为加性的代价。具体地，我们定义倾斜的参考测度：

<div class="math-block">
$$
d\tilde{q} := \frac{e^{-c}}{\alpha}\, d(\pi_0 \otimes \pi_T), \qquad \alpha := \int_{X \times Y} d\tilde{q} = \int_{X \times Y} e^{-c}\, d(\pi_0 \otimes \pi_T) \tag{1.11}
$$
</div>

其中 @@MI5c616c706861@@ 的定义使 @@MI6471@@ 的积分为一。然后，我们可以展开 @@MI5c6d617468726d7b4b4c7d285c70695f7b302c547d205c706172616c6c656c205c74696c64657b717d29@@ 为：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi_{0,T} \parallel \tilde{q}) &= \int_{X \times Y} \log\!\left(\frac{d\pi_{0,T}}{d\tilde{q}}\right) d\pi_{0,T} = \int_{X \times Y} \log\!\left(\frac{d\pi_{0,T}}{\frac{e^{-c}}{\alpha}\, d(\pi_0 \otimes \pi_T)}\right) d\pi_{0,T} \\
&= \int_{X \times Y} \left[ \log\!\left(\frac{d\pi_{0,T}}{d(\pi_0 \otimes \pi_T)}\right) + \log(\alpha e^{c}) \right] d\pi_{0,T} \\
&= \underbrace{\int_{X \times Y} \log\!\left(\frac{d\pi_{0,T}}{d(\pi_0 \otimes \pi_T)}\right) d\pi_{0,T}}_{\mathrm{KL}(\pi_{0,T} \parallel (\pi_0 \otimes \pi_T))} + \int_{X \times Y} c(x,y)\, d\pi_{0,T} + \underbrace{\int_{X \times Y} \log \alpha\, d\pi_{0,T}}_{=\,\log \alpha} \\
&= \mathrm{KL}(\pi_{0,T} \parallel (\pi_0 \otimes \pi_T)) + \int_{X \times Y} c(x,y)\, d\pi_{0,T} + \log \alpha
\end{aligned} \tag{1.12}
$$
</div>

其中我们分离了各被积函数，并利用了这样一个事实：常数 @@MI5c6c6f67205c616c706861@@ 在对密度积分后仍是该常数。现在，我们可以重排上式，得到 (EOT Functional) 中 @@MI46285c70695f7b302c547d29@@ 的等价表达式：

<div class="math-block">
$$
\underbrace{\mathrm{KL}(\pi_{0,T} \parallel \tilde{q}) - \log \alpha}_{\text{常数}} = \mathrm{KL}(\pi_{0,T} \parallel (\pi_0 \otimes \pi_T)) + \int_{X \times Y} c(x,y)\, d\pi_{0,T} =: F(\pi_{0,T}) \tag{1.13}
$$
</div>

这正是我们在 (EOT Functional) 中的定义。由于 @@MI5c6c6f67205c616c706861@@ 是与 @@MI5c70695f7b302c547d@@ 无关的常数，它不影响最小化问题，于是 (Entropic OT Problem) 化归为一个 KL 最小化问题：

<div class="math-block">
$$
\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \left\{ \int_{X \times Y} c(x,y)\, d\pi_{0,T}(x,y) + \mathrm{KL}(\pi_{0,T} \parallel q) \right\} = \inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi_{0,T} \parallel \tilde{q}) \tag{1.14}
$$
</div>

由这一结果，我们可以把熵正则 OT 问题解释为：把参考测度 @@MI645c74696c64657b717d@@ 做 KL 投影，投影到具有给定边缘分布的耦合集合 @@MI5c5069285c70695f302c205c70695f5429@@ 上。这正是静态 Schrödinger 桥（SB）问题背后的变分结构。

在进入 SB 问题的定义之前，我们先考虑一个更基本的问题：与像最优质量传输问题那样仅仅最小化一个代价泛函相比，我们究竟为什么需要熵正则化？

**熵正则化的动机** 虽然我们已经确立了熵的定义，以及如何用它把最优质量传输问题推广为熵正则化的最优传输问题，但还有一个问题：我们为什么需要熵正则化？答案可以概括为以下几点：

(i) **随机耦合。** 熵项惩罚耦合 @@MI5c70695f7b302c547d@@ 下的大概率，因为这些概率会使 @@MI5c70695f7b302c547d205c6c6f67205c70695f7b302c547d@@ 取很大的值。OMT 容易收敛到一个集中在低维集合上的奇异方案：对每个初始点 @@MI785f30205c73696d205c70695f30@@，全部质量都被传输到单个或少数几个终点 @@MI79@@，而不是在 @@MI5c70695f54@@ 上形成平滑的密度。熵正则化保证解是一个随机耦合，质量平滑地铺展在联合概率空间 @@MI58205c74696d65732059@@ 上，而不是一个确定性映射。

(ii) **严格凸性与唯一性。** (Monge's OMT Problem) 关于 @@MI5c70695f7b302c547d@@ 是线性的，因此可能存在多个具有相同总代价的最小点。这使得问题对初始化极其敏感，因为不同的初始条件可能给出截然不同的解。然而，由于定义为 @@MI5c70695f7b302c547d205c6d617073746f205c696e74205c70695f7b302c547d205c6c6f67205c70695f7b302c547d@@ 的熵函数关于 @@MI5c70695f7b302c547d@@ 是凸的，熵正则 OT 问题有唯一的最小点 @@MI5c70695e5c737461725f7b302c547d@@，与初始化无关。

(iii) **最优质量传输的推广。** 当正则化常数 @@MI5c766172657073696c6f6e205c746f2030@@ 时，问题退化为最优质量传输问题。因此，熵正则 OT 问题可以看作带可调熵正则的 OMT 问题的推广：当 @@MI5c766172657073696c6f6e205c746f205c696e667479@@ 时，代价函数变得可以忽略，解等于参考耦合 @@MI71@@。

既然我们已经打下了分布的最优传输与熵正则化的基础，现在终于可以开始讨论 Schrödinger 桥，从静态 Schrödinger 桥问题讲起。

### 1.4 静态 Schrödinger 桥问题

本节将正式定义静态 Schrödinger 桥（SB）问题，它与第 1.3 节讨论的熵正则 OT 问题密切相关。我们引入 Schrödinger 势 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@³ 的概念：它们唯一地解出一对方程（称为 Schrödinger 方程组），并同时定义唯一的静态 Schrödinger 桥解。这些思想将构成我们在第 1.5 节讨论 Sinkhorn 算法的基础。

> 脚注 3：注意在本节与第 1.5 节中，当我们讨论对 @@MI5c766172706869@@ 与 @@MI5c6861747b5c7661727068697d@@ 的优化时，用记号 @@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@ 表示 Schrödinger 势。在本指南的其余部分，@@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@ 专指唯一的最优 Schrödinger 势。

**定义 1.7**（静态 Schrödinger 桥问题）给定两个边缘分布约束 @@MI5c70695f30205c696e205c6d61746863616c7b507d285829@@ 与 @@MI5c70695f54205c696e205c6d61746863616c7b507d285929@@，定义所有以 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 分别为其 @@MI58@@- 与 @@MI59@@-边缘分布的耦合所成的集合 @@MI5c5069285c70695f302c205c70695f5429205c737562736574205c6d61746863616c7b507d2858205c74696d6573205929@@。给定参考测度 @@MI71205c73696d205c70695f30205c6f74696d6573205c70695f54@@ᵃ。则静态 Schrödinger 桥（SB）问题定义为：

<div class="math-block">
$$
\pi^\star_{0,T} = \arg\min_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi_{0,T} \parallel q) \tag{Static SB Problem}
$$
</div>

其中最小点 @@MI5c70695e5c737461725f7b302c547d@@ 唯一，称为 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间的静态 Schrödinger 桥。进一步，当参考耦合取如下形式时，静态 SB 问题与熵正则最优传输（EOT）问题重合：

<div class="math-block">
$$
q(x, y) := e^{-\frac{c(x,y)}{\alpha}}\, (\pi_0 \otimes \pi_T)(x, y) \tag{1.15}
$$
</div>

<div class="math-block">
$$
\pi^\star_{0,T} = \arg\min_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \left\{ \int_{X \times Y} c(x,y)\, d\pi_{0,T}(x,y) + \alpha\,\mathrm{KL}(\pi_{0,T} \parallel q) \right\} \tag{1.16}
$$
</div>

> 脚注 a：符号 @@MI5c73696d@@ 表示相互绝对连续，即对一切可测集 @@MI53205c73756273657465712058205c74696d65732059@@，@@MI71285329203d2030205c4c65667472696768746172726f7720285c70695f30205c6f74696d6573205c70695f5429285329203d2030@@。

因此，静态 Schrödinger 桥问题可以看作把参考耦合做熵投影、投影到具有固定边缘分布的耦合集合上，并等价于 (1.14) 中导出的熵正则 OT 的形式。

虽然静态 Schrödinger 桥问题是作为对耦合的优化来表述的，它的解却具有简单的乘性结构。特别地，最优耦合可以写成参考测度的一种重加权形式，所用的是两个函数——Schrödinger 势 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@——它们共同解出 Schrödinger 方程组。接下来，我们将定义 Schrödinger 势 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@，并证明解出 Schrödinger 方程组的那一对势是唯一的，且满足边缘约束。

**命题 1.8**（Schrödinger 势）考虑参考测度 @@MI71205c6c6c205c70695f30205c6f74696d6573205c70695f54@@，这意味着 Radon-Nikodym 导数 @@MI5c667261637b64717d7b64285c70695f30205c6f74696d6573205c70695f54297d@@ 是良定义的，并且在给定代价函数 @@MI63203a2058205c74696d65732059205c746f205c6d61746862627b527d@@ 下满足：

<div class="math-block">
$$
\frac{dq}{d(\pi_0 \otimes \pi_T)} = e^{-c(x,y)} \tag{1.17}
$$
</div>

则给定两个函数 @@MI5c766172706869203a2058205c746f205c6d61746862627b527d@@ 与 @@MI5c6861747b5c7661727068697d203a2059205c746f205c6d61746862627b527d@@（称为 Schrödinger 势），我们定义 Schrödinger 方程组为下面一对等式：

<div class="math-block">
$$
\begin{cases}
\varphi(x) = -\log \displaystyle\int_Y e^{\hat{\varphi}(y) - c(x,y)}\, \pi_T(dy) \\[8pt]
\hat{\varphi}(y) = -\log \displaystyle\int_X e^{\varphi(x) - c(x,y)}\, \pi_0(dx)
\end{cases} \tag{Schrödinger System}
$$
</div>

其解 @@MI5c6861747b5c70697d5f7b302c547d@@ 满足静态 Schrödinger 桥问题（定义 1.7），并满足：

<div class="math-block">
$$
d\hat{\pi}_{0,T}(dx, dy) = e^{\varphi(x) + \hat{\varphi}(y) - c(x,y)}\, d(\pi_0 \otimes \pi_T) \tag{1.18}
$$
</div>

<div class="math-block">
$$
\hat{\pi}_0(dx) = \pi_0(dx), \qquad \hat{\pi}_T(dy) = \pi_T(dy) \tag{1.19}
$$
</div>

其中 @@MI5c6861747b5c70697d5f30287829203a3d205c696e745f59205c6861747b5c70697d5f7b302c547d2864782c20647929@@ 是 @@MI5c6861747b5c70697d5f7b302c547d@@ 的第一边缘分布，@@MI5c6861747b5c70697d5f54287929203a3d205c696e745f58205c6861747b5c70697d5f7b302c547d2864782c20647929@@ 是第二边缘分布。此外，势 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 在相差一个加性常数的意义下唯一。

证：我们不给出直接证明，而是分两步展开：第 1 步从静态 SB 问题的定义及其 Lagrange 形式出发，给出 Schrödinger 方程的直观推导；第 2 步证明 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 的唯一性。

第 1 步：从静态 SB 问题导出 Schrödinger 方程组。首先回顾定义 1.7 中静态 SB 问题的形式：

<div class="math-block">
$$
\min_{\hat{\pi}_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\hat{\pi}_{0,T} \parallel q) = \min_{\hat{\pi}_{0,T} \in \Pi(\pi_0, \pi_T)} \int_{X \times Y} \log \frac{d\hat{\pi}_{0,T}}{dq}\, d\hat{\pi}_{0,T}(dx, dy), \qquad dq := e^{-c(x,y)}\, d(\pi_0 \otimes \pi_T) \tag{1.20}
$$
</div>

我们可以用 Lagrange 乘子 @@MI5c766172706869287829@@ 与 @@MI5c6861747b5c7661727068697d287929@@ 来强制边缘约束，把这个目标改写为：

<div class="math-block">
$$
L(\hat{\pi}_{0,T}) := \int_{X \times Y} \log\!\left(\frac{d\hat{\pi}_{0,T}}{dq}\right) d\hat{\pi}_{0,T} + \int_X \varphi(x)(\pi_0 - \hat{\pi}_0)(dx) + \int_Y \varphi(y)(\pi_T - \hat{\pi}_T)(dy) \tag{1.21}
$$
</div>

其中我们定义 @@MI5c6861747b5c70697d5f30287829203a3d205c696e745f59205c6861747b5c70697d5f7b302c547d2864782c20647929@@ 为第一边缘分布，@@MI5c6861747b5c70697d5f54287929203a3d205c696e745f58205c6861747b5c70697d5f7b302c547d2864782c20647929@@ 为第二边缘分布。为得到最优性条件，我们对 @@MI4c285c6861747b5c70697d5f7b302c547d29@@ 关于 @@MI5c6861747b5c70697d5f7b302c547d@@ 取泛函导数，并令一阶变分为零，得到：

<div class="math-block">
$$
\begin{aligned}
\frac{\delta}{\delta \hat{\pi}_{0,T}} L(\hat{\pi}_{0,T}) &= \log\!\left(\frac{d\hat{\pi}_{0,T}}{dq}\right) + 1 - \varphi(x) - \hat{\varphi}(y) = 0 \;\Longrightarrow\; \log\!\left(\frac{d\hat{\pi}_{0,T}}{dq}\right) = -1 + \varphi(x) + \hat{\varphi}(y) \\
&\Longrightarrow\; \frac{d\hat{\pi}_{0,T}}{dq} = e^{-1} e^{\varphi(x) + \hat{\varphi}(y)} \\
&\Longrightarrow\; d\hat{\pi}_{0,T}(dx, dy) = e^{\varphi(x) + \hat{\varphi}(y) - c(x,y)}\, d(\pi_0 \otimes \pi_T) = e^{\varphi(x) + \hat{\varphi}(y) - c(x,y)}\, \pi_0(dx)\, \pi_T(dy)
\end{aligned} \tag{1.22}
$$
</div>

其中常数 @@MI655e7b2d317d@@ 可以被吸收进 Lagrange 乘子。现在，我们可以通过积分计算 @@MI5c6861747b5c70697d5f7b302c547d@@ 的每个边缘分布的表达式：

<div class="math-block">
$$
\begin{aligned}
\hat{\pi}_0(dx) &= \int_Y d\hat{\pi}_{0,T}(dx, dy) = \int_Y e^{\varphi(x) + \hat{\varphi}(y) - c(x,y)}\, \pi_0(dx)\, \pi_T(dy) = e^{\varphi(x)}\, \pi_0(dx) \int_Y e^{\hat{\varphi}(y) - c(x,y)}\, \pi_T(dy) \\
&\Longrightarrow\; e^{\varphi(x)}\, \pi_0(dx) \int_Y e^{\hat{\varphi}(y) - c(x,y)}\, \pi_T(dy) = \pi_0(dx) \;\Longrightarrow\; \log\!\left(e^{\varphi(x)} \int_Y e^{\hat{\varphi}(y) - c(x,y)}\, \pi_T(dy)\right) = \log(1) \\
&\Longrightarrow\; \varphi(x) = -\log \int_Y e^{\hat{\varphi}(y) - c(x,y)}\, \pi_T(dy)
\end{aligned} \tag{1.23}
$$
</div>

类似地，对第二边缘分布，我们有：

<div class="math-block">
$$
\begin{aligned}
\hat{\pi}_T(dy) &= \int_X d\hat{\pi}_{0,T}(x, y) = \int_X e^{\varphi(x) + \hat{\varphi}(y) - c(x,y)}\, \pi_0(dx)\, \pi_T(dy) = e^{\hat{\varphi}(y)}\, \pi_T(dy) \int_X e^{\varphi(x) - c(x,y)}\, \pi_0(dx) \\
&\Longrightarrow\; e^{\hat{\varphi}(y)}\, \pi_T(dy) \int_X e^{\varphi(y) - c(x,y)}\, \pi_0(dx) = \pi_T(dy) \;\Longrightarrow\; \log\!\left(e^{\hat{\varphi}(x)} \int_X e^{\varphi(x) - c(x,y)}\, \pi_0(dx)\right) = \log(1) \\
&\Longrightarrow\; \hat{\varphi}(y) = -\log \int_Y e^{\varphi(x) - c(x,y)}\, \pi_0(dx)
\end{aligned} \tag{1.24}
$$
</div>

(1.23) 与 (1.24) 合在一起重新得到了 (Schrödinger System)，并证明了：关于 @@MI5c766172706869287829@@ 的 Schrödinger 方程强制第一边缘约束 @@MI5c6861747b5c70697d5f30203d205c70695f30@@，关于 @@MI5c6861747b5c7661727068697d287829@@ 的 Schrödinger 方程强制第二边缘约束 @@MI5c6861747b5c70697d5f54203d205c70695f54@@。

第 2 步：证明 Schrödinger 势的唯一性。由第 1 步的推导，我们说明静态 SB 问题的 Lagrange 形式的解可以写为：

<div class="math-block">
$$
\forall (x, y) \in X \times Y, \qquad \frac{d\hat{\pi}_{0,T}}{dq} = e^{\varphi(x) + \hat{\varphi}(y)} \;\Longrightarrow\; \log\!\left(\frac{d\hat{\pi}_{0,T}}{dq}\right) = \varphi(x) + \hat{\varphi}(y) \tag{1.25}
$$
</div>

为证明对解 @@MI5c6861747b5c70697d5f7b302c547d@@ 而言 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 是唯一的，考虑两个新函数 @@MI5c76617270686927203a2058205c746f205c6d61746862627b527d@@ 与 @@MI5c6861747b5c7661727068697d27203a2059205c746f205c6d61746862627b527d@@，它们同样满足：

<div class="math-block">
$$
\log\!\left(\frac{d\hat{\pi}_{0,T}}{dq}\right) = \varphi(x) + \hat{\varphi}(y) = \varphi'(x) + \hat{\varphi}'(y) \;\Longrightarrow\; \varphi(x) - \varphi'(x) = \hat{\varphi}'(y) - \hat{\varphi}(y), \quad q\text{-a.s.} \tag{1.26}
$$
</div>

由于该恒等式在 @@MI58205c74696d65732059@@ 上 @@MI71@@-a.s.⁴ 成立，由 Fubini 定理⁵，存在 @@MI785e5c73746172205c696e2058@@ 与 @@MI795e5c73746172205c696e2059@@，使得恒等式 (1.26) 在固定 @@MI79203d20795e5c73746172@@ 时对 @@MI5c70695f30@@-a.e.（几乎处处）的 @@MI78@@ 成立，并在固定 @@MI78203d20785e5c73746172@@ 时对 @@MI5c70695f54@@-a.e. 的 @@MI79@@ 成立。由于左端只依赖 @@MI78@@、右端只依赖 @@MI79@@，固定 @@MI79203d20795e5c73746172@@ 并定义 @@MI61203a3d205c6861747b5c7661727068697d2728795e5c7374617229202d205c6861747b5c7661727068697d28795e5c7374617229@@，得到：

<div class="math-block">
$$
\varphi(x) - \varphi'(x) = \hat{\varphi}'(y^\star) - \hat{\varphi}(y^\star) =: a, \quad \pi_0\text{-a.s.} \tag{1.27}
$$
</div>

<div class="math-block">
$$
\Longrightarrow \begin{cases} \varphi(x) = \varphi'(x) + a & \pi_0\text{-a.s.} \\[4pt] \hat{\varphi}(y) = \hat{\varphi}'(y) - a & \pi_T\text{-a.s.} \end{cases} \tag{1.28}
$$
</div>

这就证明了 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 在相差一个常数 @@MI61205c696e205c6d61746862627b527d@@ 的意义下唯一。□

> 脚注 4：即除去满足 @@MI71284e29203d2030@@ 的零测集 @@MI4e@@ 之外，对一切 @@MI28782c207929205c696e2058205c74696d65732059@@ 成立。
>
> 脚注 5：该定理指出，在乘积空间上的积分等于在各个空间上依次积分。

利用这些结果，我们可以证明 Schrödinger 势 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 也定义了求解 (Static SB Problem) 的唯一最优耦合 @@MI5c70695e5c737461725f7b302c547d@@。

**命题 1.9**（静态 SB 问题的解）给定两个边缘分布 @@MI5c70695f30205c696e205c6d61746863616c7b507d285829@@ 与 @@MI5c70695f54205c696e205c6d61746863616c7b507d285929@@ 以及参考耦合 @@MI71205c73696d205c70695f30205c6f74696d6573205c70695f54@@，假设有限熵耦合所成的集合 @@MI5c5069285c70695f302c205c70695f5429205c6e6571205c656d707479736574@@。设耦合 @@MI5c6861747b5c70697d5f7b302c547d@@ 满足：对可测函数 @@MI5c766172706869203a2058205c746f205c6d61746862627b527d@@ 与 @@MI5c6861747b5c7661727068697d203a2059205c746f205c6d61746862627b527d@@ 有

<div class="math-block">
$$
\log\!\left(\frac{d\hat{\pi}_{0,T}}{dq}\right) = \varphi \oplus \hat{\varphi}, \quad q\text{-a.s.} \tag{1.29}
$$
</div>

则 @@MI5c6861747b5c70697d5f7b302c547d203d205c70695e5c737461725f7b302c547d@@ 是 (Static SB Problem) 的解，并使映射

<div class="math-block">
$$
\pi_{0,T} \mapsto \mathbb{E}_{\pi_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{dq}\right], \qquad \forall\, \pi_{0,T} \in \Pi(\pi_0, \pi_T) \cup \{\pi^\star_{0,T}\} \tag{1.30}
$$
</div>

为常值。

证：第 1 步：证明常值映射。设 @@MI5c766172706869205c696e204c5e31285c70695f3029@@ 与 @@MI5c6861747b5c7661727068697d205c696e204c5e31285c70695f5429@@ 可测且可积。考虑满足下式的最优耦合 @@MI5c70695e5c737461725f7b302c547d@@：

<div class="math-block">
$$
\log\!\left(\frac{d\pi^\star_{0,T}}{dq}\right) = \varphi \oplus \hat{\varphi} := \varphi(x) + \hat{\varphi}(y), \quad q\text{-a.s.} \tag{1.31}
$$
</div>

给定 (1.31) 与绝对连续性 @@MI5c70695f7b302c547d205c6c6c2071@@，我们可以写出：

<div class="math-block">
$$
\begin{aligned}
\mathbb{E}_{\pi_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{dq}\right] &= \mathbb{E}_{\pi_{0,T}}[\varphi(x) + \hat{\varphi}(y)] = \int_{X \times Y} \varphi(x)\, \pi_{0,T}(dx, dy) + \int_{X \times Y} \hat{\varphi}(y)\, \pi_{0,T}(dx, dy) \\
&= \underbrace{\int_X \varphi(x)\, \pi_0(dx) + \int_Y \hat{\varphi}(y)\, \pi_T(dy)}_{\text{与耦合 } \pi_{0,T} \text{ 无关}}
\end{aligned} \tag{1.32}
$$
</div>

其中最后一个等号成立是因为 @@MI5c70695f7b302c547d@@ 的边缘分布为 @@MI5c70695f30@@ 与 @@MI5c70695f54@@。由于最终表达式只依赖 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 而不依赖耦合 @@MI5c70695f7b302c547d@@，可知映射

<div class="math-block">
$$
\pi_{0,T} \mapsto \mathbb{E}_{\pi_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{dq}\right] \tag{1.33}
$$
</div>

在 @@MI5c5069285c70695f302c205c70695f5429@@ 上是常值的。

第 2 步：证明最优性。现在我们要证明 @@MI5c70695e5c737461725f7b302c547d@@ 是 @@MI5c6d617468726d7b4b4c7d285c70695f7b302c547d205c706172616c6c656c207129@@ 在 @@MI5c5069@@ 上的唯一最小点。对任意耦合 @@MI5c70695f7b302c547d205c696e205c5069285c70695f302c205c70695f5429@@，我们可以关于 @@MI5c70695e5c737461725f7b302c547d@@ 分解 KL 散度 @@MI5c6d617468726d7b4b4c7d285c70695f7b302c547d205c706172616c6c656c207129@@：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi_{0,T} \parallel q) &= \mathbb{E}_{\pi_{0,T}}\!\left[\log \frac{d\pi_{0,T}}{dq}\right] = \underbrace{\mathbb{E}_{\pi_{0,T}}\!\left[\log \frac{d\pi_{0,T}}{d\pi^\star_{0,T}}\right]}_{=\,\mathrm{KL}(\pi_{0,T} \parallel \pi^\star_{0,T})} + \underbrace{\mathbb{E}_{\pi_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{dq}\right]}_{=\,\text{由 (1.33)，关于 } \pi_{0,T} \text{ 为常数}} \\
&= \mathrm{KL}(\pi_{0,T} \parallel \pi^\star_{0,T}) + C
\end{aligned} \tag{1.34}
$$
</div>

其中我们用到了第 1 步得到的常值映射性质 (1.33)。由于 KL 散度非负，且 @@MI5c6d617468726d7b4b4c7d285c70695f7b302c547d205c706172616c6c656c205c70695e5c737461725f7b302c547d29203d2030@@ 当且仅当 @@MI5c70695f7b302c547d203d205c70695e5c737461725f7b302c547d@@，可知 @@MI5c70695e5c737461725f7b302c547d@@ 是 (Static SB Problem) 的唯一解。□

从这一证明中我们观察到，@@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 只依赖边缘约束，因而起到边缘约束的 Lagrange 乘子的作用。这自然引出了静态 SB 问题的另一种对偶表述：其目标是通过最大化势来强制满足边缘约束。

**定理 1.10**（静态 SB 问题的对偶表述）(Static SB Problem) 的等价对偶表述定义为：

<div class="math-block">
$$
\underbrace{\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi_{0,T} \parallel q)}_{\text{原问题}} = \underbrace{\sup_{\varphi, \hat{\varphi}} \left\{ \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq + 1 \right\}}_{\text{对偶问题}} \tag{Strong Duality}
$$
</div>

其中上确界由 Schrödinger 势 @@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@ 达到，它们定义了相应的 Schrödinger 桥耦合 @@MI5c70695e5c737461725f7b302c547d@@ 并满足：

<div class="math-block">
$$
\mathrm{KL}(\pi^\star_{0,T} \parallel q) = \inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi_{0,T} \parallel q) = \int_X \varphi^\star\, d\pi_0 + \int_Y \hat{\varphi}^\star\, d\pi_T, \qquad \frac{d\pi^\star_{0,T}}{dq} = e^{\varphi^\star \oplus \hat{\varphi}^\star} \quad q\text{-a.s.} \tag{1.35}
$$
</div>

其中 @@MI5c7661727068695e5c73746172205c696e204c5e31285c70695f3029@@，@@MI5c6861747b5c7661727068697d5e5c73746172205c696e204c5e31285c70695f5429@@，且 @@MI5c7661727068695e5c73746172205c6f706c7573205c6861747b5c7661727068697d5e5c73746172@@ 唯一。

证：我们先用 Fenchel 不等式证明弱对偶，再证明强对偶——后者建立了最优 Schrödinger 势 @@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@ 与 Schrödinger 桥耦合 @@MI5c70695e5c737461725f7b302c547d@@ 之间的关系。

第 1 步：证明弱对偶。弱对偶是说：对任意可测函数 @@MI5c766172706869205c696e204c5e31285c70695f3029@@、@@MI5c6861747b5c7661727068697d205c696e204c5e31285c70695f5429@@ 以及耦合 @@MI5c70695f7b302c547d205c696e205c5069285c70695f302c205c70695f5429@@，下式成立：

<div class="math-block">
$$
\mathrm{KL}(\pi_{0,T} \parallel q) \ge \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq + 1 \tag{Weak Duality}
$$
</div>

首先，我们定义 Fenchel 不等式：对任意凸函数 @@MI66@@ 以及任意 @@MI5c616c7068612c205c62657461@@，下式成立：

<div class="math-block">
$$
f(\alpha) \ge \alpha\beta - f^\star(\beta), \qquad \text{其中 } f^\star(\beta) := \sup_{\alpha \ge 0} \{ \alpha\beta - f(\alpha) \} \tag{1.36}
$$
</div>

其中 @@MI665e5c73746172285c6265746129@@ 是 @@MI66285c616c70686129@@ 的 Fenchel 共轭，它定义了 @@MI66285c616c70686129@@ 的所有支撑仿射函数⁶。由于 KL 散度可以写成 @@MI5c616c7068615c6c6f675c616c706861@@ 的积分形式，我们定义凸函数 @@MI66285c616c70686129203d205c616c7068615c6c6f675c616c706861202d205c616c706861@@，其共轭为 @@MI665e5c73746172285c616c70686129203d205c7375705f7b5c616c706861205c676520307d5c7b205c616c7068615c62657461202d205c616c7068615c6c6f675c616c706861202b205c616c706861205c7d203d20655e5c62657461@@，这可以通过对 @@MI5c616c7068615c62657461202d205c616c7068615c6c6f675c616c706861202b205c616c706861@@ 求导并令其为零得到⁷。于是，由 Fenchel 不等式，我们有：

<div class="math-block">
$$
\alpha\log\alpha - \alpha \ge \beta\alpha - e^\beta \;\Longrightarrow\; \alpha\log\alpha - \beta\alpha \ge \alpha - e^\beta, \qquad \forall\, \alpha \ge 0,\; \beta \in \mathbb{R} \tag{1.37}
$$
</div>

> 脚注 6：表达式 @@MI5c616c7068615c62657461202d2066285c616c70686129@@ 来源于：定义任一在所有点 @@MI5c616c706861@@ 处位于凸函数下方的仿射函数 @@MI5c616c7068615c62657461202d205c67616d6d61205c6c652066285c616c70686129@@（@@MI5c666f72616c6c5c616c706861@@），移项得 @@MI5c67616d6d61205c6765205c616c7068615c62657461202d2066285c616c70686129@@（@@MI5c666f72616c6c5c616c706861@@），再把 Fenchel 共轭定义为使不等式成立的最小常数，即 @@MI665e5c73746172285c616c70686129203a3d205c7375705f7b5c616c7068615c676520307d5c7b5c616c7068615c62657461202d2066285c616c706861295c7d@@。
>
> 脚注 7：具体地，令 @@MI67285c616c70686129203a3d205c616c7068615c62657461202d205c616c7068615c6c6f675c616c706861202b205c616c706861@@，求导得 @@MI6727285c616c70686129203d205c62657461202d205c6c6f675c616c706861202d2031202b2031@@，令其为零得 @@MI5c62657461203d205c6c6f675c616c706861205c52696768746172726f77205c616c706861203d20655e5c62657461@@；由于 @@MI66@@ 是凸的，该点即取到上确界。

令 @@MI5c616c706861203a3d205c667261637b645c70695f7b302c547d7d7b64717d@@、@@MI5c62657461203a3d205c766172706869205c6f706c7573205c6861747b5c7661727068697d@@，可见 @@MI5c616c7068615c6c6f675c616c706861@@ 恢复出 KL 散度，而 @@MI655e5c62657461@@ 成为 @@MI655e7b5c766172706869205c6f706c7573205c6861747b5c7661727068697d7d@@。于是，我们可以把 KL 散度展开为：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi_{0,T} \parallel q) &= \int_{X \times Y} \frac{d\pi_{0,T}}{dq} \log\!\left(\frac{d\pi_{0,T}}{dq}\right) dq \\
&= \int_{X \times Y} \frac{d\pi_{0,T}}{dq} \log\!\left(\frac{d\pi_{0,T}}{dq}\right) dq + \int_{X \times Y} (\varphi \oplus \hat{\varphi})\, \frac{d\pi_{0,T}}{dq}\, dq - \int_{X \times Y} (\varphi \oplus \hat{\varphi})\, \frac{d\pi_{0,T}}{dq}\, dq \\
&= \int_{X \times Y} (\varphi \oplus \hat{\varphi})\, \frac{d\pi_{0,T}}{dq}\, dq + \int_{X \times Y} \underbrace{\left[ \frac{d\pi_{0,T}}{dq} \log\!\left(\frac{d\pi_{0,T}}{dq}\right) - (\varphi \oplus \hat{\varphi}) \frac{d\pi_{0,T}}{dq} \right]}_{=:\,\alpha\log\alpha - \beta\alpha} dq \\
&\ge \int_{X \times Y} (\varphi \oplus \hat{\varphi})\, d\pi_{0,T} + \int_{X \times Y} \left[ \frac{d\pi_{0,T}}{dq} - e^{\varphi \oplus \hat{\varphi}} \right] dq \\
&\ge \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T + \underbrace{\int_{X \times Y} d\pi_{0,T}}_{=\,1} - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq \\
&\ge \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq + 1
\end{aligned} \tag{1.38}
$$
</div>

至此完成了弱对偶的证明。

第 2 步：证明强对偶。为证明强对偶，我们回顾最优 Schrödinger 势 @@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@ 以及最优 Schrödinger 桥耦合 @@MI5c70695e5c737461725f7b302c547d205c696e205c5069285c70695f302c205c70695f5429@@ 的定义，它们满足：

<div class="math-block">
$$
\frac{d\pi^\star_{0,T}}{dq} = e^{\varphi^\star \oplus \hat{\varphi}^\star} \quad q\text{-a.s.}, \qquad \text{其中 } \varphi^\star \in L^1(\pi_0),\; \hat{\varphi} \in L^1(\pi_T) \tag{1.39}
$$
</div>

给定 (Weak Duality) 中的不等式，我们对左端取下确界、对右端取上确界，不等式得以保持，从而得到：

<div class="math-block">
$$
\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi_{0,T} \parallel q) \ge \underbrace{\sup_{\varphi \in L^1(\pi_0),\, \hat{\varphi} \in L^1(\pi_T)} \left\{ \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq + 1 \right\}}_{=:\,G(\varphi, \hat{\varphi})} \tag{1.40}
$$
</div>

其中我们把 @@MI47285c7661727068692c205c6861747b5c7661727068697d29@@ 称为对偶目标。现在，我们对最优的 @@MI5c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c737461722c205c70695e5c737461725f7b302c547d@@ 展开不等式两端。对于左端，我们应用 (1.39) 导出最优耦合 @@MI5c70695e5c737461725f7b302c547d@@ 的 KL 散度：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi^\star_{0,T} \parallel q) &= \int_{X \times Y} \log\!\left(\frac{d\pi^\star_{0,T}}{dq}\right) d\pi^\star_{0,T} = \int_{X \times Y} (\varphi^\star \oplus \hat{\varphi})\, d\pi^\star_{0,T} \\
&= \int_X \varphi^\star\, d\pi^\star_{0,T} + \int_Y \hat{\varphi}^\star\, d\pi^\star_{0,T} = \int_X \varphi^\star\, d\pi_0 + \int_Y \hat{\varphi}^\star\, d\pi_T
\end{aligned} \tag{1.41}
$$
</div>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_2.webp" alt="图 2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 2</span>Sinkhorn 算法示意图。从一个初始势（例如 @@MI5c7661727068695f30203a3d2030@@）出发，Sinkhorn 算法通过涉及传输代价 @@MI6328782c7929@@ 与边缘约束 @@MI5c70695f30@@、@@MI5c70695f54@@ 的对数积分变换，交替更新对偶势 @@MI5c7661727068695f6e@@ 与 @@MI5c6861747b5c7661727068697d5f6e@@。每个交替步在保持熵结构的同时强制满足一个边缘约束，序列 @@MI285c7661727068695f6e2c205c6861747b5c7661727068697d5f6e29@@ 收敛到唯一确定静态 Schrödinger 桥耦合 @@MI5c70695e5c737461725f7b302c547d@@ 的最优对偶对 @@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@。</figcaption>
</figure>

对于右端，我们使用定义 @@MI645c70695e5c737461725f7b302c547d203d20655e7b5c7661727068695e5c73746172205c6f706c7573205c6861747b5c7661727068697d7d5c2c206471@@，得到：

<div class="math-block">
$$
G(\varphi^\star, \hat{\varphi}^\star) = \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq + 1 = \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \underbrace{\int_{X \times Y} d\pi^\star_{0,T}}_{=\,1} + 1 = \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T \tag{1.42}
$$
</div>

由于对最优的 @@MI5c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c737461722c205c70695e5c737461725f7b302c547d@@，(1.41) 与 (1.42) 相等，可知下确界为 @@MI5c6d617468726d7b4b4c7d285c70695e5c737461725f7b302c547d205c706172616c6c656c207129@@，并且在最优处等于上确界：

<div class="math-block">
$$
\inf_{\pi_{0,T} \in \Pi(\pi_0, \pi_T)} \mathrm{KL}(\pi_{0,T} \parallel q) = \mathrm{KL}(\pi^\star_{0,T} \parallel q) = G(\varphi^\star, \hat{\varphi}^\star) = \sup_{\varphi \in L^1(\pi_0),\, \hat{\varphi} \in L^1(\pi_T)} G(\varphi, \hat{\varphi}) \tag{1.43}
$$
</div>

这就证明了 (Strong Duality)，并确立了目标函数之间的相等恰好发生在 Schrödinger 桥解 @@MI5c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c737461722c205c70695e5c737461725f7b302c547d@@ 处。由于 @@MI2d655e7b5c766172706869205c6f706c7573205c6861747b5c7661727068697d7d@@ 关于 @@MI285c766172706869205c6f706c7573205c6861747b5c7661727068697d29@@ 严格凹，@@MI285c7661727068695e5c73746172205c6f706c7573205c6861747b5c7661727068697d5e5c7374617229@@ 是唯一的最大点，这也意味着 @@MI5c766172706869@@ 与 @@MI5c6861747b5c7661727068697d@@ 在相差一个常数的意义下唯一。□

在本节中，我们把静态 SB 问题从「在高维乘积空间 @@MI58205c74696d65732059@@ 上优化最优传输耦合 @@MI5c70695e5c737461725f7b302c547d@@」改写为「确定定义在边缘分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 上的两个标量 SB 势函数 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@」——它们唯一地刻画了最优桥。借助这一简化结构，我们现在可以着手建立一个可处理的算法来求解静态 SB 问题。

### 1.5 Sinkhorn 算法

我们现在介绍用于求解 (Schrödinger System) 中定义的静态 Schrödinger 方程组的经典算法：在最优传输中，它被称为 Sinkhorn 算法 (Cuturi, 2013; Knight, 2008; Nutz, 2021; Sinkhorn, 1967)；在统计学中，它被称为迭代比例拟合（Iterative Proportional Fitting, IPF）过程 (Fortet, 1940; Kullback, 1968; Rüschendorf, 1995)。

回忆 (Schrödinger System) 由关于 Schrödinger 势对 @@MI285c7661727068692c205c6861747b5c7661727068697d29@@ 的两个方程组成：

<div class="math-block">
$$
\varphi(x) = -\log \int_Y e^{\hat{\varphi}(y) - c(x,y)}\, \pi_T(dy) \tag{First Potential}
$$
</div>

<div class="math-block">
$$
\hat{\varphi}(y) = -\log \int_X e^{\varphi(x) - c(x,y)}\, \pi_0(dx) \tag{Second Potential}
$$
</div>

同时优化 @@MI5c766172706869@@ 与 @@MI5c6861747b5c7661727068697d@@ 会导致不一致，因为它们相互依赖。因此，很自然地考虑一种交替优化方案：固定其中一个势，优化另一个势。这正是 Sinkhorn 算法背后的直觉（图 2）。算法从把第一个势初始化为某个 @@MI5c766172706869203d205c7661727068695f30@@ 开始，并定义一个交替优化序列 @@MI5c7b5c7661727068695f6e2c205c6861747b5c7661727068697d5f6e5c7d5f7b6e205c676520307d@@。我们也可以把这个交替序列看作在最大化 (Strong Duality) 中定义的对偶问题，其目标为：

<div class="math-block">
$$
G(\varphi, \hat{\varphi}) := \int_X \varphi\, d\pi_0 + \int_Y \hat{\varphi}\, d\pi_T - \int_{X \times Y} e^{\varphi \oplus \hat{\varphi}}\, dq + 1 \tag{Dual Objective}
$$
</div>

结合 Schrödinger 方程组的两个方程与对偶问题，我们定义 @@MI5c7661727068695f30203a3d2030@@ 的交替优化序列 @@MI5c7b5c7661727068695f6e2c205c6861747b5c7661727068697d5f6e5c7d5f7b6e205c676520307d@@ 如下：

(i) 取 @@MI5c766172706869203a3d205c7661727068695f6e@@，用 (Second Potential) 解出 @@MI5c6861747b5c7661727068697d5f6e@@。等价地，用 (Dual Objective) 求解 @@MI5c6861747b5c7661727068697d5f6e203a3d205c6172675c6d61782047285c7661727068695f6e2c205c63646f7429@@。

(ii) 取 @@MI5c6861747b5c7661727068697d203a3d205c6861747b5c7661727068697d5f6e@@，用 (First Potential) 解出 @@MI5c7661727068695f7b6e2b317d@@。等价地，用 (Dual Objective) 求解 @@MI5c7661727068695f7b6e2b317d203a3d205c6172675c6d61782047285c63646f742c205c6861747b5c7661727068697d5f6e29@@。

由于 (Dual Objective) 关于 @@MI5c766172706869@@ 与 @@MI5c6861747b5c7661727068697d@@ 都是严格凹的，每次迭代都严格增大目标：@@MI47285c7661727068695f6e2c205c6861747b5c7661727068697d5f6e29203c2047285c7661727068695f7b6e2b317d2c205c6861747b5c7661727068697d5f6e29203c2047285c7661727068695f7b6e2b317d2c205c6861747b5c7661727068697d5f7b6e2b317d29@@，除非已经到达最优对 @@MI285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@，此时 @@MI47285c7661727068695f6e2c205c6861747b5c7661727068697d5f6e29203d2047285c7661727068695f7b6e2b317d2c205c6861747b5c7661727068697d5f6e29203d2047285c7661727068695f7b6e2b317d2c205c6861747b5c7661727068697d5f7b6e2b317d29@@。此外，每次迭代的耦合定义为 @@MI645c70695f7b302c547d285c7661727068692c205c6861747b5c7661727068697d29203a3d20655e7b5c766172706869205c6f706c7573205c6861747b5c7661727068697d7d5c2c206471203d20655e7b5c766172706869205c6f706c7573205c6861747b5c7661727068697d202d20637d5c2c2064285c70695f30205c6f74696d6573205c70695f5429@@，并令：

<div class="math-block">
$$
\begin{cases}
\pi^{2n}_{0,T} := \pi_{0,T}(\varphi_n, \hat{\varphi}_n) \\[4pt]
\pi^{2n-1}_{0,T} := \pi_{0,T}(\varphi_n, \hat{\varphi}_{n-1}) \\[4pt]
\pi^{-1}_{0,T} = \pi_{0,T}(0, 0) = e^{-c}\, d(\pi_0 \otimes \pi_T) =: dq
\end{cases} \tag{1.44}
$$
</div>

基于上述定义，我们现在给出 Sinkhorn 算法的一些性质，它们将帮助我们证明其收敛性。

**引理 1.11**（Sinkhorn 算法的性质）势序列 @@MI5c7b5c7661727068695f6e2c205c6861747b5c7661727068697d5f6e5c7d5f7b6e205c676520307d@@（其中 @@MI5c7661727068695f6e205c696e204c5e31285c70695f3029@@ 与 @@MI5c6861747b5c7661727068697d5f6e205c696e204c5e31285c70695f5429@@ 可积）与由 Sinkhorn 迭代定义的耦合密度 @@MI5c7b5c70695e7b326e7d5f7b302c547d2c205c70695e7b326e2d317d5f7b302c547d5c7d5f7b6e205c676520307d@@ 满足以下性质：

(i) 每个 KL 步等于势之差：

<div class="math-block">
$$
\mathrm{KL}\!\left(\pi^{2n}_{0,T} \parallel \pi^{2n-1}_{0,T}\right) = \int_Y (\hat{\varphi}_n - \hat{\varphi}_{n-1})\, \pi_T(dy), \qquad \mathrm{KL}\!\left(\pi^{2n+1}_{0,T} \parallel \pi^{2n}_{0,T}\right) = \int_X (\varphi_{n+1} - \varphi_n)\, \pi_0(dx)
$$
</div>

(ii) 对偶势的总量等于累积的 KL 代价：

<div class="math-block">
$$
\pi_T(\hat{\varphi}_n) = \sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(2k)}_{0,T} \parallel \pi^{(2k-1)}_{0,T}\right), \qquad \pi_0(\varphi_n) = \sum_{k=0}^{n-1} \mathrm{KL}\!\left(\pi^{(2k+1)}_{0,T} \parallel \pi^{(2k)}_{0,T}\right)
$$
</div>

其中 @@MI5c70695f30285c7661727068695f6e29@@ 与 @@MI5c70695f54285c6861747b5c7661727068697d5f6e29@@ 非负且递增。

证：我们将分步证明引理的各个部分。

第 1 步：证明性质 (i)。为此，我们从 KL 散度的定义出发：

<div class="math-block">
$$
\mathrm{KL}\!\left(\pi^{2n}_{0,T} \parallel \pi^{2n-1}_{0,T}\right) = \int_{X \times Y} \log\!\left(\frac{d\pi^{2n}_{0,T}}{d\pi^{2n-1}_{0,T}}\right) d\pi^{2n}_{0,T}, \qquad \mathrm{KL}\!\left(\pi^{2n+1}_{0,T} \parallel \pi^{2n}_{0,T}\right) = \int_{X \times Y} \log\!\left(\frac{d\pi^{2n+1}_{0,T}}{d\pi^{2n}_{0,T}}\right) d\pi^{2n+1}_{0,T} \tag{1.45}
$$
</div>

由 (1.44)，我们可以把密度更新的对数比分解为：

<div class="math-block">
$$
\frac{d\pi^{2n}_{0,T}}{d\pi^{2n-1}_{0,T}} = \frac{e^{\varphi_n(x) + \hat{\varphi}_n(y) - c(x,y)}\, d(\pi_0 \otimes \pi_T)}{e^{\varphi_n(x) + \hat{\varphi}_{n-1}(y) - c(x,y)}\, d(\pi_0 \otimes \pi_T)} = \frac{e^{\hat{\varphi}_n(y)}}{e^{\hat{\varphi}_{n-1}(y)}} = e^{\hat{\varphi}_n(y) - \hat{\varphi}_{n-1}(y)} \tag{1.46}
$$
</div>

<div class="math-block">
$$
\frac{d\pi^{2n+1}_{0,T}}{d\pi^{2n}_{0,T}} = \frac{e^{\varphi_{n+1}(x) + \hat{\varphi}_n(y) - c(x,y)}\, d(\pi_0 \otimes \pi_T)}{e^{\varphi_n(x) + \hat{\varphi}_n(y) - c(x,y)}\, d(\pi_0 \otimes \pi_T)} = \frac{e^{\varphi_{n+1}(x)}}{e^{\varphi_n(x)}} = e^{\varphi_{n+1}(x) - \varphi_n(x)} \tag{1.47}
$$
</div>

把 (1.46) 的结果代入 (1.45)，得到：

<div class="math-block">
$$
\mathrm{KL}\!\left(\pi^{2n}_{0,T} \parallel \pi^{2n-1}_{0,T}\right) = \int_{X \times Y} \log\!\left(e^{\hat{\varphi}_n(y) - \hat{\varphi}_{n-1}(y)}\right) d\pi^{2n}_{0,T} = \int_{X \times Y} (\hat{\varphi}_n(y) - \hat{\varphi}_{n-1}(y))\, d\pi^{2n}_{0,T} = \int_Y (\hat{\varphi}_n(y) - \hat{\varphi}_{n-1}(y))\, \pi_T(dy) \tag{1.48}
$$
</div>

类似地，把 (1.47) 代入 (1.45)，我们有：

<div class="math-block">
$$
\mathrm{KL}\!\left(\pi^{2n+1}_{0,T} \parallel \pi^{2n}_{0,T}\right) = \int_{X \times Y} \log\!\left(e^{\varphi_{n+1}(x) - \varphi_n(x)}\right) d\pi^{2n+1}_{0,T} = \int_{X \times Y} (\varphi_{n+1}(x) - \varphi_n(x))\, d\pi^{2n+1}_{0,T} = \int_X (\varphi_{n+1}(x) - \varphi_n(x))\, \pi_0(dx) \tag{1.49}
$$
</div>

这就重新得到了 (i) 中定义的 KL 步。由于 KL 迭代值是有限的，我们可以断定势关于边缘密度可积，即 @@MI5c7661727068695f6e205c696e204c5e31285c70695f3029@@、@@MI5c6861747b5c7661727068697d5f6e205c696e204c5e31285c70695f5429@@。在下一步中，我们证明 Sinkhorn 迭代具有可加结构：对偶势的总量等于各次迭代之间 KL 散度之和。

第 2 步：证明性质 (ii)。我们可以把 (1.48) 与 (1.49) 中导出的 KL 散度表达式求和，重新得到每次迭代时累积的 KL：

<div class="math-block">
$$
\sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(2k)}_{0,T} \parallel \pi^{(2k-1)}_{0,T}\right) = \sum_{k=0}^{n} \int_Y (\hat{\varphi}_k - \hat{\varphi}_{k-1})\, \pi_T = \int_Y \underbrace{\sum_{k=0}^{n} (\hat{\varphi}_k - \hat{\varphi}_{k-1})}_{=\,(\hat{\varphi}_n - \hat{\varphi}_{-1})} \pi_T \stackrel{(\star)}{=} \int_Y \hat{\varphi}_n\, \pi_T =: \pi_T(\hat{\varphi}_n) \tag{1.50}
$$
</div>

<div class="math-block">
$$
\sum_{k=0}^{n-1} \mathrm{KL}\!\left(\pi^{(2k+1)}_{0,T} \parallel \pi^{(2k)}_{0,T}\right) = \sum_{k=0}^{n-1} \int_X (\varphi_{k+1} - \varphi_k)\, \pi_0 = \int_X \underbrace{\sum_{k=0}^{n-1} (\varphi_{k+1} - \varphi_k)}_{=\,(\varphi_n - \varphi_0)} \pi_0 \stackrel{(\star)}{=} \int_X \varphi_n\, \pi_0 =: \pi_0(\varphi_n) \tag{1.51}
$$
</div>

其中等式 (⋆) 来自望远镜相消（消去中间项）并代入初始化 @@MI5c6861747b5c7661727068697d5f7b2d317d203d2030@@ 与 @@MI5c7661727068695f30203d2030@@。这就重新得到了 Sinkhorn 算法迭代 @@MI6e@@ 次后累积 KL 的一个简洁表达式。□

为证明 Sinkhorn 迭代的收敛性，我们力求证明与最优 Schrödinger 桥耦合之间的 KL 散度收敛到零，即 @@MI5c6d617468726d7b4b4c7d285c70695e5c737461725f7b302c547d205c706172616c6c656c205c70695e7b286e297d5f7b302c547d29205c746f2030@@，并且当迭代次数 @@MI6e205c746f205c696e667479@@ 时得到正确的边缘分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@——这意味着势收敛到 Schrödinger 势 @@MI285c7661727068692c205c6861747b5c7661727068697d29205c746f20285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@。

**命题 1.12**（Sinkhorn 迭代的边缘分布收敛性）Sinkhorn 算法的每次迭代都使 KL 散度下降，因此对一切 @@MI6e205c6765202d31@@，与最优耦合 @@MI5c70695e5c737461725f7b302c547d@@ 的 KL 散度随 @@MI6e@@ 递减：

<div class="math-block">
$$
\mathrm{KL}\!\left(\pi^\star_{0,T} \parallel \pi^{(n)}_{0,T}\right) = \mathrm{KL}\!\left(\pi^\star_{0,T} \parallel q\right) - \sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) \tag{1.52}
$$
</div>

证：利用引理 1.11 中定义的 Sinkhorn 迭代的性质，我们可以展开与最优耦合 @@MI5c70695e5c737461725f7b302c547d@@ 之间的 KL 散度表达式：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi^\star_{0,T} \parallel \pi^{2n}_{0,T}) &= \mathbb{E}_{\pi^\star_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{d\pi^{2n}_{0,T}}\right] = \mathbb{E}_{\pi^\star_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{dq} \frac{dq}{d\pi^{2n}_{0,T}}\right] \\
&= \underbrace{\mathbb{E}_{\pi^\star_{0,T}}\!\left[\log \frac{d\pi^\star_{0,T}}{dq}\right]}_{\mathrm{KL}(\pi^\star_{0,T} \parallel q)} - \mathbb{E}_{\pi^\star_{0,T}}\!\left[\log \frac{d\pi^{2n}_{0,T}}{dq}\right] \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \mathbb{E}_{\pi^\star_{0,T}}\!\left[ \sum_{k=0}^{n} \log \frac{d\pi^{(2k)}_{0,T}}{d\pi^{(2k-1)}_{0,T}} + \sum_{k=0}^{n-1} \log \frac{d\pi^{(2k+1)}_{0,T}}{d\pi^{(2k)}_{0,T}} \right] \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \mathbb{E}_{\pi^\star_{0,T}}\!\left[ \sum_{k=0}^{n} (\hat{\varphi}_k - \hat{\varphi}_{k-1}) + \sum_{k=0}^{n-1} (\varphi_{k+1} - \varphi_k) \right] \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \mathbb{E}_{\pi^\star_{0,T}}[(\hat{\varphi}_n - \hat{\varphi}_{-1}) + (\varphi_n - \varphi_0)] \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \mathbb{E}_{\pi^\star_{0,T}}[\hat{\varphi}_n + \varphi_n] \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - (\pi_T(\hat{\varphi}_n) + \pi_0(\varphi_n))
\end{aligned} \tag{1.53}
$$
</div>

代入引理 1.11 (ii) 的结果，我们有：

<div class="math-block">
$$
\begin{aligned}
\mathrm{KL}(\pi^\star_{0,T} \parallel \pi^{2n}_{0,T}) &= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - (\pi_T(\hat{\varphi}_n) + \pi_0(\varphi_n)) \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \left( \sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(2k)}_{0,T} \parallel \pi^{(2k-1)}_{0,T}\right) + \sum_{k=0}^{n-1} \mathrm{KL}\!\left(\pi^{(2k+1)}_{0,T} \parallel \pi^{(2k)}_{0,T}\right) \right) \\
&= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \sum_{k=0}^{2n} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) \\
\Longrightarrow\; \mathrm{KL}(\pi^\star_{0,T} \parallel \pi^{(n)}_{0,T}) &= \mathrm{KL}(\pi^\star_{0,T} \parallel q) - \sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right)
\end{aligned} \tag{1.54}
$$
</div>

这就证明了与最优耦合的 KL 散度随迭代次数 @@MI6e@@ 的增大而递减。□

现在我们可以建立 Sinkhorn 算法的收敛性：当迭代次数趋于无穷 @@MI6e205c746f205c696e667479@@ 时，与最优耦合的 KL 散度收敛到零。

**推论 1.13**（Sinkhorn 算法的收敛性）边缘分布之间的 KL 散度满足不等式：

<div class="math-block">
$$
\mathrm{KL}(\pi^{(k)}_0 \parallel \pi_0) + \mathrm{KL}(\pi^{(k)}_T \parallel \pi_T) \le \mathrm{KL}(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}) \tag{1.55}
$$
</div>

且 @@MI6e@@ 次迭代的右端之和有上界：

<div class="math-block">
$$
\sum_{k=1}^{n} \mathrm{KL}(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}) \le \mathrm{KL}(\pi^\star_{0,T} \parallel q) \tag{1.56}
$$
</div>

<div class="math-block">
$$
\Longrightarrow\; \mathrm{KL}(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}) \to 0, \quad \mathrm{KL}(\pi^{(k)}_0 \parallel \pi_0) \to 0, \quad \mathrm{KL}(\pi^{(k)}_T \parallel \pi_T) \to 0, \qquad \text{当 } n \to \infty \tag{1.57}
$$
</div>

这也意味着当 @@MI6e205c746f205c696e667479@@ 时 @@MI5c70695e7b286b297d5f30205c746f205c70695f30@@ 且 @@MI5c70695e7b286b297d5f54205c746f205c70695f54@@。

证：首先回忆，边缘分布在奇数步 @@MI6b205c67652031@@ 时 @@MI5c70695f30@@ 是正确的，即 @@MI5c70695e7b286b297d5f30203d205c70695f30@@；在偶数步 @@MI6b205c67652032@@ 时 @@MI5c70695f54@@ 是正确的，即 @@MI5c70695e7b286b297d5f54203d205c70695f54@@。因此，我们可以把边缘 KL 散度之和改写为：

<div class="math-block">
$$
\mathrm{KL}(\pi^{(2k)}_0 \parallel \pi_0) + \underbrace{\mathrm{KL}(\pi^{(2k)}_T \parallel \pi_T)}_{=\,0} = \mathrm{KL}(\pi^{(2k)}_0 \parallel \pi_0) \le \mathrm{KL}(\pi^{(2k)}_{0,T} \parallel \pi^{(2k-1)}_{0,T}) \tag{1.58}
$$
</div>

<div class="math-block">
$$
\underbrace{\mathrm{KL}(\pi^{(2k-1)}_0 \parallel \pi_0)}_{=\,0} + \mathrm{KL}(\pi^{(2k-1)}_T \parallel \pi_T) = \mathrm{KL}(\pi^{(2k-1)}_T \parallel \pi_T) \le \mathrm{KL}(\pi^{(2k-1)}_{0,T} \parallel \pi^{(2k-2)}_{0,T}) \tag{1.59}
$$
</div>

其中不等式可由数据处理不等式（引理 1.5）得到。对 @@MI6e@@ 次迭代，我们可以重排 (1.52)，得到 @@MI6b205c67652031@@ 的 KL 散度之和的一个上界：

<div class="math-block">
$$
\sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) = \mathrm{KL}\!\left(\pi^\star_{0,T} \parallel q\right) - \underbrace{\mathrm{KL}\!\left(\pi^\star_{0,T} \parallel \pi^{(n)}_{0,T}\right)}_{\ge 0} \le \mathrm{KL}\!\left(\pi^\star_{0,T} \parallel q\right) \tag{1.60}
$$
</div>

<div class="math-block">
$$
\Longrightarrow\; \sum_{k=1}^{n} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) = \sum_{k=0}^{n} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) - \mathrm{KL}\!\left(\pi^{(0)}_{0,T} \parallel \pi^{(-1)}_{0,T}\right) \le \mathrm{KL}\!\left(\pi^\star_{0,T} \parallel q\right) - \mathrm{KL}\!\left(\pi^{(0)}_{0,T} \parallel q\right) \tag{1.61}
$$
</div>

其中 @@MI5c70695e7b282d31297d5f7b302c547d203d206471@@，如 (1.44) 所定义。因此，对 @@MI6e205c746f205c696e667479@@，我们有：

<div class="math-block">
$$
\begin{aligned}
\sum_{k=1}^{\infty} \mathrm{KL}(\pi^{(2k)}_0 \parallel \pi_0) &\le \sum_{k=1}^{\infty} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) \le \mathrm{KL}\!\left(\pi^\star_{0,T} \parallel q\right) - \mathrm{KL}\!\left(\pi^{(0)}_{0,T} \parallel q\right) \\
&\Longrightarrow\; \mathrm{KL}(\pi^{(n)}_0 \parallel \pi_0) \to 0
\end{aligned} \tag{1.62}
$$
</div>

<div class="math-block">
$$
\begin{aligned}
\sum_{k=1}^{\infty} \mathrm{KL}(\pi^{(2k-1)}_T \parallel \pi_T) &\le \sum_{k=1}^{\infty} \mathrm{KL}\!\left(\pi^{(k)}_{0,T} \parallel \pi^{(k-1)}_{0,T}\right) \le \mathrm{KL}\!\left(\pi^\star_{0,T} \parallel q\right) - \mathrm{KL}\!\left(\pi^{(0)}_{0,T} \parallel q\right) \\
&\Longrightarrow\; \mathrm{KL}(\pi^{(n)}_T \parallel \pi_T) \to 0
\end{aligned} \tag{1.63}
$$
</div>

应用 Pinsker 不等式（它指出分布 @@MI702c2071@@ 之间的总变差满足 @@MI5c7c70202d20715c7c5f7b5c6d617468726d7b54567d7d205c6c65205c737172747b325c2c5c6d617468726d7b4b4c7d2870205c706172616c6c656c2071297d@@），我们断定 @@MI5c70695e7b286e297d5f30205c746f205c70695f30@@ 且 @@MI5c70695e7b286e297d5f54205c746f205c70695f54@@ 于总变差。□

虽然命题 1.12 证明了 Sinkhorn 迭代生成的边缘分布收敛到边缘约束，但它并不能直接推出耦合强收敛到最优耦合 @@MI5c70695e5c737461725f7b302c547d@@，或势收敛 @@MI285c7661727068692c205c6861747b5c7661727068697d29205c746f20285c7661727068695e5c737461722c205c6861747b5c7661727068697d5e5c7374617229@@。然而，强收敛只有在关于 @@MI63@@ 的某些条件下才有保证，下面的定理给出了这些条件。

**定理 1.14**（Sinkhorn 算法的强收敛性）给定代价函数 @@MI63203a2058205c74696d65732059205c746f205c6d61746862627b527d@@，它有下界且满足指数可积性，即：

<div class="math-block">
$$
\exists\, r > 1, \qquad \int e^{r c(x,y)}\, d(\pi_0 \otimes \pi_T) < \infty \tag{Integrability Condition}
$$
</div>

则 Sinkhorn 迭代收敛到真正的 Schrödinger 势 @@MI5c7661727068695f6e205c746f205c7661727068695e5c73746172@@ 与 @@MI5c6861747b5c7661727068697d5f6e205c746f205c6861747b5c7661727068697d5e5c73746172@@，且诱导的耦合收敛到最优 Schrödinger 桥：@@MI5c6d617468726d7b4b4c7d285c70695e5c737461725f7b302c547d205c706172616c6c656c205c70695e7b286e297d5f7b302c547d29205c746f2030@@，并且 @@MI5c70695e7b286e297d5f7b302c547d205c746f205c70695e5c737461725f7b302c547d@@ 于总变差。

证明梗概：在代价的 (Integrability Condition) 之下，Sinkhorn 迭代保持一致可积，不会出现奇异行为。由于迭代一致可积，泛函分析表明存在一个子序列，使 @@MI655e7b5c7661727068695f6e7d@@ 在 @@MI4c5e31@@ 中弱收敛；在耦合更新条件下取极限，即可强制 @@MI5c6861747b5c7661727068697d5f6e205c746f205c6861747b5c7661727068697d5e5c73746172@@：

<div class="math-block">
$$
\int_X e^{\varphi_n(x)} e^{-c(x,y)}\, d\pi_0(x) \to \underbrace{\int_X e^{\varphi^\star(x)} e^{-c(x,y)}\, d\pi_0(x)}_{\text{在 } L^1(\pi_0) \text{ 中弱收敛}} \;\Longrightarrow\; -\log \lim_{n \to \infty} \int_X e^{\varphi_n(x)} e^{-c(x,y)}\, d\pi_0(x) = -\log \int_X e^{\varphi^\star(x)} e^{-c(x,y)}\, d\pi_0(x) =: \hat{\varphi}^\star(y) \tag{1.64}
$$
</div>

我们在定理 1.10 中已经证明了 @@MI285c766172706869205c6f706c7573205c6861747b5c7661727068697d29@@ 是唯一的，这意味着迭代的所有子序列都收敛到同一个极限。因此，Sinkhorn 迭代的整个序列收敛，诱导的耦合在 KL 与总变差意义下收敛到 Schrödinger 桥⁸。□

> 脚注 8：严格证明见 Nutz (2021) 中的定理 6.15。

至此，我们建立了在静态表述下可处理地求解 Schrödinger 桥问题的第一个方法，它等价于求解熵正则最优传输问题。由我们的分析可见，在求解 (First Potential) 与 (Second Potential) 之间交替这一直观想法，导出了一个有理论保证的算法：它把 Sinkhorn 迭代确立为向边缘约束集合的交替 KL 投影，等价地，确立为在对偶 Schrödinger 势上的坐标上升。这些思想奠定了计算最优传输与现代生成建模技术的基础。

### 1.6 第 1 节结语

在本节中，我们把 Schrödinger 桥问题的起源追溯到了 Monge 与 Kantorovich 提出的经典最优质量传输（OMT）问题：它在概率分布之间寻找使给定传输代价最小的最优耦合。受 OMT 问题解中可能出现的不唯一性与不稳定性所驱动，我们引入了熵正则最优传输（EOT）的表述：在传输目标中加入一个度量与参考耦合偏离程度的熵正则项。由此得到的熵正则化问题具有唯一且计算稳定的解。通过重新参数化参考耦合，我们证明了 EOT 问题等价于静态 Schrödinger 桥（SB）问题：后者的目标是在满足给定边缘分布的同时，找到一个在相对熵意义下与参考端点分布最接近的耦合。最后，我们介绍了经典的 Sinkhorn 算法——一种在实践中高效求解静态 SB 问题的迭代方案。

虽然静态表述为理解概率质量如何在分布之间最优传输提供了基础，但它与现代生成建模的联系要通过 Schrödinger 桥问题的动态表述才能显现出来。动态视角把静态耦合问题提升到随机路径测度的空间，描述概率在受控随机动力学下如何随时间流动。在下一节中，我们将推进这一视角：引入随机过程与路径测度的理论，在路径空间上定义 KL 散度，并以非线性与线性偏微分方程（PDE）的形式导出动态 Schrödinger 桥的最优性条件。

## 第 2 章 动态 Schrödinger 桥问题

在建立了最优传输与熵正则化耦合之间的联系之后，我们现在转向 Schrödinger 桥（SB）问题的动态表述。最优传输关注的是分布之间的静态耦合，而动态 SB 把问题提升到随机过程的层面。我们不再直接搬运质量，而是寻找一个随机系统在时间演化中把初始分布变换为目标分布的最可能演化。在本章中，我们形式化这一动态视角，并发展分析与求解动态 SB 问题所需的随机分析工具，包括路径测度、Itô 过程与测度变换技术。

### 2.1 动态最优传输问题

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

### 2.2 动态 Schrödinger 桥问题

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

### 2.3 路径测度与 Itô 过程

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

### 2.4 Fokker–Planck 方程与 Feynman–Kac 方程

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

### 2.5 Girsanov 定理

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

### 2.6 路径测度的 Radon–Nikodym 导数与 KL 散度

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

### 2.7 任意参考动力学下的 Schrödinger 桥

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

### 2.8 Hopf–Cole 变换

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

### 2.9 Schrödinger 桥作为熵正则化的动态最优传输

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

### 2.10 第 2 节结语

在本章中，我们迈出了关键的一步：把 Schrödinger 桥（SB）问题的静态表述提升到连续时间路径测度的空间。从动态最优传输（OT）问题出发，我们说明：带二次代价函数的静态 OT 问题可以写成一个等价的动态形式——它旨在寻找最优的概率流，在连续时间区间上通过速度场把质量在指定边缘分布之间光滑地搬运，从而得到分布之间的直线概率流。鉴于大多数现实系统在分布之间并不沿直线演化，我们把熵正则化 OT 问题推广到了随机过程的空间：在那里，路径测度由确定性漂移与以 Brownian 运动形式出现的随机涨落共同决定，而熵正则化则以一个参考随机过程为基准进行。

为了理解动态 SB 问题，我们先介绍了路径测度与 Itô 过程的统领性理论：从 Itô 公式（描述随机过程上取值的函数的演化），到 Fokker–Planck 方程与 Feynman–Kac 方程（通过偏微分方程（PDE）刻画概率密度与函数如何在随机过程上演化）。和静态情形一样，我们在路径测度空间中引入了相对熵的概念，并借助 Girsanov 定理把它显式地表达为两个随机微分方程漂移之差。

在这一框架之上，我们分析了动态 SB 问题：把路径测度上的 KL 最小化，表述为控制漂移的动能最小化——它对应于把参考 SDE 引导到使其边缘分布匹配指定约束所需的最小扰动。我们利用 Lagrange 乘子推导动态 SB 问题的最优性条件，得到一对非线性 PDE，它们描述最优解 @@MI285c7073695f742c705e5c737461725f7429@@ 的前向与反向动力学。最后，我们引入 Hopf–Cole 变换作为用简单变量替换来线性化这些非线性 PDE 的方法，揭示了最优 SB 动力学可以分解为一对前向与反向势的乘积 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@，而这两个势求解一对线性 PDE。

虽然我们从最小化随机路径测度之间 KL 散度的视角分析了动态 SB 问题，它还可以有另一种解释，即一个最优控制问题：其目标是确定控制漂移，使把随机系统导向期望终端分布的期望未来代价最小。这正是随机最优控制（SOC）的思想——它运用 Bellman 最优性原理，把最优控制定义为从中间状态到 SDE 之下的所有可能终端状态的期望剩余代价（expected cost-to-go）的最小化者。在下一节中，我们将详细探讨这一视角：先介绍 SOC 理论及其性质，再把动态 SB 问题显式地重新表述为 SOC 问题。

## 第 3 章 作为最优控制的 Schrödinger 桥问题

本章我们从随机最优控制（SOC）理论的视角重新表述 Schrödinger 桥（SB）问题，为熵正则化输运提供一个动力学的、决策论式的视角。这一视角不直接对路径测度做优化，而是把 SB 问题解释为：学习一个最优控制，该控制将参考随机过程在给定的边缘分布之间进行引导，同时最小化控制代价。

我们首先在第 3.1 节引入一般的 SOC 框架，包括 Bellman 最优性原理，以及刻画终端约束下最优策略的价值函数。在第 3.2 节中，我们通过说明最优桥对应于施加在参考动力学上的一个最优控制漂移，来建立 SB 与 SOC 之间的联系。最后，在第 3.3 节中，我们给出若干实用的训练目标，使得能够在高维设定下求解由此得到的控制问题。由于我们在带有不同控制的多个路径测度之间工作，我们用带上标的记号 @@MI585e7b757d5f7b303a547d3d28585e7b757d5f74295f7b745c696e5b302c545d7d@@ 来表示由特定控制 @@MI75@@ 生成的随机过程，以清楚地标明该过程生成所依据的路径测度 @@MI505e7b757d@@。

### 3.1 随机最优控制

Schrödinger 桥问题旨在优化固定端点之间的中间桥，而另一种自然的变分视角是：给定从初始分布采样出的一个粒子 @@MI585f305c73696d5c70695f30@@，我们希望优化它的路径，使其到达目标分布中的一个状态，同时尽可能小地偏离参考 SDE。这正是随机最优控制（SOC）理论（Nüsken et al., 2021）背后的核心思想——该理论寻找一个最优控制漂移 @@MI755e7b5c737461727d28782c7429@@，用来修正粒子的轨迹，使其沿代价最小的路径走向目标分布 @@MI5c70695f54@@。

**定义 3.1**（随机最优控制（SOC）目标）给定运行代价 @@MI6328782c74293a5c6d61746862627b527d5e645c74696d65735b302c545d5c746f5c6d61746862627b527d@@ 和终端代价 @@MI5c5068692878293a5c6d61746862627b527d5e645c746f5c6d61746862627b527d@@，我们考虑如下随机最优控制（SOC）目标：

<div class="math-block">
$$
\inf_{u}\ \mathbb{E}_{X^{u}_{0:T}\sim P^{u}}\left[\int_0^T\left(\frac{1}{2}\|u(X^{u}_t,t)\|^2+c(X^{u}_t,t)\right)dt+\Phi(X^{u}_T)\right]
\tag{SOC Objective}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad dX^{u}_t=\left(f(X^{u}_t,t)+\sigma_t u(X^{u}_t,t)\right)dt+\sigma_t\,dB_t,\qquad X^{u}_0\sim\pi_0
$$
</div>

其中 @@MI7528782c7429@@ 是产生路径测度 @@MI505e7b757d@@ 的控制漂移，@@MI6628782c7429@@ 是参考过程 @@MI51@@ 的漂移，@@MI5c7369676d615f74@@ 是扩散系数，@@MI425f74@@ 是 @@MI64@@ 维 Brownian 运动。

在这一目标之下，我们可以把被优化的代价泛函 @@MI4a28782c743b7529@@ 定义为：在控制 @@MI75@@ 下，从任意固定点 @@MI28782c74295c696e5c6d61746862627b527d5e645c74696d65735b302c545d@@ 出发、在时间 @@MI74@@ 的 cost-to-go，即把受控 SDE 从 @@MI585e7b757d5f743d78@@ 起在 @@MI735c696e5b742c545d@@ 上积分所得到的期望运行代价与终端代价。

<div class="math-block">
$$
J(x,t;u):=\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\int_t^T\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds+\Phi(X^{u}_T)\ \middle|\ X^{u}_t=x\right]
\tag{Cost Functional}
$$
</div>

给定任意控制 @@MI75@@ 下的 cost-to-go，我们定义价值函数 @@MI565f742878293a5c6d61746862627b527d5e645c746f5c6d61746862627b527d@@ 为在最优控制 @@MI755e7b5c737461727d@@ 下取得的最优 cost-to-go：

<div class="math-block">
$$
V_t(x):=J^{\star}(x,t;u^{\star}):=\inf_{u}J(x,t;u)
\tag{Value Function}
$$
</div>

它求解 Hamilton–Jacobi–Bellman（HJB）方程，这与第 2.7 节中的 Lagrange 乘子 @@MI5c7073695f74287829@@ 类似。在为价值函数给出 HJB 方程之前，我们先给出 Bellman 最优性原理（亦称动态规划原理），它为随机最优控制理论提供了直观而严格的基础。

**定义 3.2**（Bellman 最优性原理）设 @@MI565f74287829@@ 表示从时刻 @@MI74@@、状态 @@MI78@@ 出发的随机控制问题的价值函数（即最优 cost-to-go）。则最优控制满足 Bellman 最优性原理：对任意中间时刻 @@MI745c6c655c7461755c6c652054@@，最优 cost-to-go 等于区间 @@MI5b742c5c7461755d@@ 上产生的代价，加上从 @@MI585f5c746175@@ 出发、在时间 @@MI5b5c7461752c545d@@ 上的未来 cost-to-go @@MI565f5c74617528585f5c74617529@@。由此得到价值函数的如下展开形式：

<div class="math-block">
$$
\begin{aligned}
V_t(x)&=\inf_{u}\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\left(\int_t^{\tau}+\int_{\tau}^{T}\right)\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds+\Phi(X^{u}_T)\ \middle|\ X^{u}_t=x\right]\\
&=\inf_{u}\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\int_t^{\tau}\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds+V_{\tau}(X^{u}_{\tau})\ \middle|\ X^{u}_t=x\right]
\end{aligned}
\tag{Bellman's Principle of Optimality}
$$
</div>

直观地说，这意味着在一个受最优控制的过程中，无论初始状态 @@MI78@@ 如何、区间 @@MI5b742c5c7461755d@@ 上发生了怎样的变化，从 @@MI585f5c746175@@ 起的剩余受控过程都将遵循为「第一步决策所产生的那个状态」而设的最优控制律。当 @@MI5c7461755c746f2074@@ 且 @@MI5c7461752d745c746f2030@@ 时取无穷小极限，这一性质就导出 Hamilton–Jacobi–Bellman（HJB）方程（Bardi et al., 1997），它刻画了价值函数的演化。

**引理 3.3**（Hamilton–Jacobi–Bellman（HJB）方程）给定不受控 SDE @@MI64585f743d6628585f742c742964742b5c7369676d615f742064425f74@@ 的无穷小生成元 @@MI415f74@@，它作用在价值函数 @@MI565f74287829@@ 上为：

<div class="math-block">
$$
(A_tV_t)(x):=\langle f(x,t),\nabla V_t(x)\rangle+\frac{\sigma_t^2}{2}\Delta V_t(x)
\tag{3.1}
$$
</div>

则 @@MI565f74287829@@ 求解如下定义的 Hamilton–Jacobi–Bellman 方程：

<div class="math-block">
$$
\begin{aligned}
\partial_tV_t(x)&=-(A_tV_t)(x)+\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2-c(x,t),\\
V_T(x)&=\Phi(x)
\end{aligned}
\tag{Value HJB Equation}
$$
</div>

**证明。** 证明从（Bellman's Principle of Optimality）出发：令 @@MI5c7461753a3d742b5c44656c74612074@@，其中 @@MI5c44656c74612074@@ 为一个小时间步，于是得到价值函数的如下展开式：

<div class="math-block">
$$
\begin{aligned}
V_t(x)&=\inf_{u}\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\left(\int_t^{t+\Delta t}+\int_{t+\Delta t}^{T}\right)\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds+\Phi(X^{u}_T)\ \middle|\ X^{u}_t=x\right]\\
&=\inf_{u}\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\Bigg[\int_t^{t+\Delta t}\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds\\
&\qquad+\underbrace{\int_{t+\Delta t}^{T}\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds+\Phi(X_T)}_{=:V_{t+\Delta t}(X^{u}_{t+\Delta t})}\ \Bigg|\ X^{u}_t=x\Bigg]\\
&=\inf_{u}\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\int_t^{t+\Delta t}\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2+c(X^{u}_s,s)\right)ds+V_{t+\Delta t}(X^{u}_{t+\Delta t})\ \middle|\ X^{u}_t=x\right]\\
&=\inf_{u}\left[\left(\frac{1}{2}\|u(X^{u}_t,t)\|^2+c(X^{u}_t,t)\right)\Delta t\right]+O(\Delta t^2)+\inf_{u}\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[V_{t+\Delta t}(X^{u}_{t+\Delta t})\ \middle|\ X^{u}_t=x\right]
\end{aligned}
\tag{3.2}
$$
</div>

应用（Controlled Itô Formula with @@MI415e7b757d5f74@@），价值函数在区间 @@MI5b742c742b5c44656c746120745d@@ 上的变化展开为：

<div class="math-block">
$$
\begin{aligned}
V_{t+\Delta t}(X^{u}_{t+\Delta t})-V_t(X^{u}_t)&=\underbrace{\int_t^{t+\Delta t}dV_s(X^{u}_s)}_{\text{Itô's formula}}\\
&\overset{(2.7)}{=}\int_t^{t+\Delta t}(\partial_s+A^{u}_s)V_s(X^{u}_s)ds+\underbrace{\int_t^{t+\Delta t}\sigma_s\nabla V_s(X^{u}_s)^{\top}dB_s}_{\text{Itô integral vanishes under expectation}}
\end{aligned}
\tag{3.3}
$$
</div>

把 @@MI565f7428585e7b757d5f7429@@ 移到右边，并对两边取条件期望 @@MI5c6d61746862627b457d5b5c63646f747c585e7b757d5f743d785d@@，得到：

<div class="math-block">
$$
\begin{aligned}
\mathbb{E}[V_{t+\Delta t}(X^{u}_{t+\Delta t})|X^{u}_t=x]&=\mathbb{E}\left[V_t(X^{u}_t)+\int_t^{t+\Delta t}(\partial_s+A^{u}_s)V_s(X^{u}_s)ds\ \middle|\ X_t=x\right]\\
&=V_t(x)+(\partial_t+A^{u}_t)V_t(x)\Delta t+o(\Delta t)
\end{aligned}
\tag{3.4}
$$
</div>

把这一表达式 (3.4) 代入 (3.2)，得到方程：

<div class="math-block">
$$
V_t(x)=\inf_{u}\left[\left(\frac{1}{2}\|u(X^{u}_t,t)\|^2+c(X^{u}_t,t)\right)\Delta t+V_t(x)+(\partial_t+A^{u}_t)V_t(x)\Delta t\right]+O(\Delta t^2)
\tag{3.5}
$$
</div>

现在，从两边减去 @@MI565f74287829@@，除以 @@MI5c44656c74612074@@ 并取连续时间极限 @@MI5c44656c746120745c746f2030@@，得到：

<div class="math-block">
$$
0=\inf_{u}\left[\frac{1}{2}\|u(x,t)\|^2+c(x,t)+(\partial_t+A^{u}_t)V_t(x)\right]
\tag{3.6}
$$
</div>

对含 @@MI75@@ 的项配方，得到极小点的形式：

<div class="math-block">
$$
\begin{aligned}
\inf_{u}\left[\frac{1}{2}\|u(x,t)\|^2+\langle\nabla V_t(x),\sigma_tu(x,t)\rangle\right]&=\inf_{u}\left[\frac{1}{2}\|u(x,t)\|^2+\langle\nabla V_t(x),\sigma_tu(x,t)\rangle+\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2-\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2\right]\\
&=\inf_{u}\left[\frac{1}{2}\|u(x,t)+\sigma_t\nabla V_t(x)\|^2-\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2\right]\\
\Longrightarrow\quad u^{\star}(x,t)&=-\sigma_t\nabla V_t(x)
\end{aligned}
\tag{3.7}
$$
</div>

把最优 @@MI755e7b5c737461727d@@ 的表达式代入 (3.6)，并利用 (2.17) 把受控生成元用不受控生成元改写，即恢复出 HJB 方程：

<div class="math-block">
$$
\begin{aligned}
0&=\frac{1}{2}\|u^{\star}(x,t)\|^2+c(x,t)+(\partial_t+A^{u^{\star}}_t)V_t(x)\\
0&=\frac{1}{2}\|u^{\star}(x,t)\|^2+c(x,t)+\partial_tV_t(x)+(A_tV_t)(x)+\langle\nabla V_t(x),\sigma_tu^{\star}(x,t)\rangle\\
0&=\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2+c(x,t)+\partial_tV_t(x)+(A_tV_t)(x)-\sigma_t^2\|\nabla V_t(x)\|^2\\
\partial_tV_t(x)&=-(A_tV_t)(x)+\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2-c(x,t)
\end{aligned}
\tag{Hamilton-Jacobi-Bellman Equation}
$$
</div>

它就是（Value HJB Equation）中所陈述的 HJB 方程。直观地说，它表明价值函数的时间演化 @@MI5c7061727469616c5f74565f74287829@@ 等于：由不受控动力学引起的瞬时价值变化 @@MI2d28415f74565f7429287829@@、用最优控制倾斜动力学所产生的代价 @@MI5c667261637b5c7369676d615f745e327d7b327d5c7c565f742878295c7c5e32@@，以及即时运行代价 @@MI2d6328782c7429@@ 之和。□

回顾第 2.7 节，对于具有任意参考动力学的（Dynamic SB Problem），其最优性条件由一对 @@MI285c7073695f742c705e7b5c737461727d5f7429@@ 定义，其中 @@MI5c7073695f74@@ 是约束优化问题的 Lagrange 乘子，@@MI705e7b5c737461727d5f74@@ 是 @@MI745c696e5b302c545d@@ 上的最优边缘密度演化。接着我们证明了，刻画动态 SB 问题的 @@MI285c7073695f742c705e7b5c737461727d5f7429@@ 满足一组称为（HJB-FP System）的非线性 PDE，而这组方程可以通过（Hopf-Cole Transform）变成线性 PDE 系统（Hopf-Cole PDEs）。借助这一思想，我们同样可以把由（Value HJB Equation）描述的 SOC 问题通过 Hopf-Cole 变换写成一个线性 PDE。

**推论 3.4**（价值函数的 Hopf–Cole 变换）设 @@MI565f74287829@@ 是定义 (SOC Objective) 的解并满足（Value HJB Equation）的价值函数。则我们定义变量替换：

<div class="math-block">
$$
V_t(x)=-\log\varphi_t(x)\quad\Longleftrightarrow\quad\varphi_t(x)=e^{-V_t(x)}
\tag{3.8}
$$
</div>

其中 @@MI5c7661727068695f74287829@@ 满足如下定义的线性 PDE：

<div class="math-block">
$$
\begin{aligned}
&\partial_t\varphi_t(x)+\langle f(x,t),\nabla\varphi_t(x)\rangle+\frac{\sigma_t^2}{2}\Delta\varphi_t(x)-c(x,t)\varphi_t(x)=0,\\
&\varphi_T(x)=e^{-\Phi(x)}
\end{aligned}
\tag{Hopf-Cole Value PDE}
$$
</div>

**证明。** 首先回顾（Value HJB Equation）给出：

<div class="math-block">
$$
\begin{aligned}
&\partial_tV_t(x)+(A_tV_t)(x)-\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2+c(x,t)=0,\\
&V_T(x)=\Phi(x)
\end{aligned}
\tag{3.9}
$$
</div>

其中

<div class="math-block">
$$
(A_tV_t)(x)=\langle f(x,t),\nabla V_t(x)\rangle+\frac{\sigma_t^2}{2}\Delta V_t(x)
\tag{3.10}
$$
</div>

沿用第 2.8 节的类似步骤，我们把每个含 @@MI565f74@@ 的项用 @@MI5c766172706869@@ 表示：

(i) 时间导数项：@@MI5c7061727469616c5f74565f743d2d5c7061727469616c5f745c6c6f675c7661727068695f743d2d5c64667261637b5c7061727469616c5f745c7661727068695f747d7b5c7661727068695f747d@@。

(ii) 梯度项：@@MI5c6e61626c6120565f743d2d5c6e61626c615c6c6f675c7661727068695f743d2d5c64667261637b5c6e61626c615c7661727068695f747d7b5c7661727068695f747d5c205c4c6f6e6772696768746172726f775c205c64667261637b5c7369676d615f745e327d7b327d5c7c5c6e61626c6120565f745c7c5e323d5c64667261637b5c7369676d615f745e327d7b327d5c64667261637b5c7c5c6e61626c615c7661727068695f745c7c5e327d7b5c7661727068695f745e327d@@。

(iii) 生成元项：首先将 @@MI28415f74565f7429@@ 中的 Laplacian 项展开为：

<div class="math-block">
$$
\begin{aligned}
\Delta V_t&=\nabla\cdot\nabla(-\log\varphi_t)=-\nabla\cdot\left(\frac{\nabla\varphi_t}{\varphi_t}\right)=-\nabla\cdot(\varphi_t^{-1}\nabla\varphi_t)\\
&=-\underbrace{\nabla\cdot(\varphi^{-1})\cdot\nabla\varphi_t+\varphi_t^{-1}(\nabla\cdot\nabla\varphi_t)}_{\text{product rule of divergences}}\\
&=-\frac{\Delta\varphi_t}{\varphi_t}+\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}
\end{aligned}
\tag{3.11}
$$
</div>

于是生成元变为：

<div class="math-block">
$$
\begin{aligned}
(A_tV_t)&=\left\langle f,-\frac{\nabla\varphi_t}{\varphi_t}\right\rangle+\frac{\sigma_t^2}{2}\left(-\frac{\Delta\varphi_t}{\varphi_t}+\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}\right)\\
&=-\frac{\langle f,\nabla\varphi_t\rangle}{\varphi_t}-\frac{\sigma_t^2}{2}\frac{\Delta\varphi_t}{\varphi_t}+\frac{\sigma_t^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}
\end{aligned}
\tag{3.12}
$$
</div>

把各项代回 HJB 方程 (3.9) 并消去各项，得到：

<div class="math-block">
$$
\begin{aligned}
&\underbrace{-\frac{\partial_t\varphi_t}{\varphi_t}}_{\partial_tV_t(x)}\underbrace{-\frac{\langle f,\nabla\varphi_t\rangle}{\varphi_t}-\frac{\sigma_t^2}{2}\frac{\Delta\varphi_t}{\varphi_t}+\frac{\sigma_t^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}}_{(A_tV_t)(x)}\underbrace{-\frac{\sigma_t^2}{2}\frac{\|\nabla\varphi_t\|^2}{\varphi_t^2}}_{\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2}+c(x,t)=0\\
&-\frac{\partial_t\varphi_t}{\varphi_t}-\frac{\langle f,\nabla\varphi_t\rangle}{\varphi_t}-\frac{\sigma_t^2}{2}\frac{\Delta\varphi_t}{\varphi_t}+c(x,t)=0\\
&\partial_t\varphi_t+\langle f,\nabla\varphi_t\rangle+\frac{\sigma_t^2}{2}\Delta\varphi_t-c(x,t)\varphi_t=0
\end{aligned}
\tag{3.13}
$$
</div>

其中最后一行由两边乘以 @@MI2d5c7661727068695f74@@ 得到。给定 (3.9) 中定义的终端条件 @@MI565f542878293d5c506869287829@@，我们应用变量替换得到 @@MI5c7661727068695f542878293d655e7b2d565f542878297d3d655e7b2d5c5068692878297d@@。结合 (3.13)，便知 @@MI5c7661727068695f74@@ 满足变换所得的线性 PDE：

<div class="math-block">
$$
\begin{aligned}
&\partial_t\varphi_t(x)+\langle f(x,t),\nabla\varphi_t(x)\rangle+\frac{\sigma_t^2}{2}\Delta\varphi_t(x)-c(x,t)\varphi_t(x)=0,\\
&\varphi_T(x)=e^{-\Phi(x)}
\end{aligned}
\tag{Hopf-Cole Value PDE}
$$
</div>

这便完成了对求解 (SOC Objective) 的价值函数的 Hopf-Cole 变换的推导。□

值得注意的是，我们在第 2.8 节所做的 Hopf-Cole 变换得到了描述前向与后向 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 演化的两条线性 PDE，而这里只为 SOC 问题推导出一条线性 PDE。这是因为（Dynamic SB Problem）在两个边缘处都有终端约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@，而（SOC Objective）对价值函数只有一个终端约束 @@MI565f542878293d5c506869287829@@，于是只产生单个势的变量替换 @@MI5c7661727068695f742878293d655e7b2d565f742878297d@@，满足带终端约束 @@MI5c7661727068695f542878293d655e7b2d5c5068692878297d@@ 的后向（Hopf-Cole Value PDE）。尽管两个表述之间存在这一差异，我们仍给出如下注记，并在第 3.2 节中进一步探讨。

**注记 3.5** 尽管 Schrödinger 桥问题对初始分布和终端分布都施加了约束，它仍然可以被改写成一个 SOC 问题。关键的观察是：初始分布可以当作受控过程的起始分布，而终端约束则可以通过一个恰当的终端代价来施加，该终端代价惩罚与期望终端边缘分布的偏离。

我们已经说明，价值函数 @@MI565f74@@ 可以以线性 PDE 的形式来分析。现在我们给出另一种视角：沿不受控参考测度 @@MI51@@ 下生成的随机轨迹来分析 @@MI565f74@@ 的演化。特别地，我们证明随机过程 @@MI585f7b303a547d@@ 连同沿轨迹取值的价值函数满足一组前向-后向随机微分方程（FBSDE）。在这种表述下，前向方程描述不受控扩散过程的演化，而后向方程支配价值函数沿随机路径的动力学。

**命题 3.6**（前向-后向随机微分方程）最优受控过程可以用一对前向与后向 SDE（FBSDE）来定义，它们给出不受控过程 @@MI585f7b303a547d@@ 与价值函数 @@MI565f7428585f7429@@ 的演化：

<div class="math-block">
$$
\begin{cases}
dX_t=f(X_t,t)\,dt+\sigma_t\,dB_t\\[4pt]
dV_t(X_t)=\left(\dfrac{\sigma_t^2}{2}\|\nabla V_t(X_t)\|^2-c(X_t,t)\right)dt+\nabla V_t(X^{u}_t)^{\top}\sigma_t\,dB_t\\[6pt]
V_T(X_T)=\Phi(X_T)
\end{cases}
\tag{3.14}
$$
</div>

此外，对于受控过程 @@MI28585e7b757d5f74295f7b745c696e5b302c545d7d@@，FBSDE 为：

<div class="math-block">
$$
\begin{cases}
dX^{u}_t=\left(f(X^{u}_t,t)+\sigma_tu(X^{u}_t,t)\right)dt+\sigma_t\,dB_t\\[4pt]
dV_t(X^{u}_t)=\left(\dfrac{\sigma_t^2}{2}\|\nabla V_t(X^{u}_t)\|^2-c(X^{u}_t,t)+\langle\sigma_tu(X^{u}_t,t),\nabla V_t(X^{u}_t)\rangle\right)dt+\nabla V_t(X^{u}_t)^{\top}\sigma_t\,dB_t\\[6pt]
V_T(X^{u}_T)=\Phi(X^{u}_T)
\end{cases}
\tag{3.15}
$$
</div>

其中 @@MI673a5c6d61746862627b527d5e645c746f5c6d61746862627b527d@@ 是终端代价，@@MI5c7369676d615f74@@ 是扩散系数。

**证明。** 对价值函数应用（Uncontrolled Itô Formula with @@MI415f74@@），得到：

<div class="math-block">
$$
dV_t(X_t)=\partial_tV_t(X_t)dt+(A_tV_t)(X_t)dt+\nabla V_t(X_t)^{\top}\sigma_s\,dB_t
\tag{3.16}
$$
</div>

由（Value HJB Equation），我们可以代入 @@MI5c7061727469616c5f74565f7428585f74292b28415f74565f742928585f74293d5c667261637b5c7369676d615f745e327d7b327d5c7c5c6e61626c6120565f7428585f74295c7c5e322d6328585f742c7429@@，得到价值函数沿不受控过程的后向演化：

<div class="math-block">
$$
\begin{aligned}
dV_t(X_t)&=\left(\frac{\sigma_t^2}{2}\|\nabla V_t(X_t)\|^2-c(X_t,t)\right)dt+\nabla V_t(X_t)^{\top}\sigma_t\,dB_t\\
V_T(X_T)&=\Phi(X_T)
\end{aligned}
\tag{3.17}
$$
</div>

对沿受控过程 @@MI585e7b757d5f7b303a547d@@ 取值的价值函数应用（Controlled Itô Formula with @@MI415e7b757d5f74@@）以及与上面相同的步骤，得到：

<div class="math-block">
$$
\begin{aligned}
dV_t(X^{u}_t)&=\left(\partial_tV_t(X^{u}_t)+(A^{u}_tV_t)(X^{u}_t)\right)dt+\sigma_t\nabla V_t(X^{u}_t)^{\top}\sigma_t\,dB_t\\
&\overset{(2.17)}{=}\left(\partial_tV_t(X^{u}_t)+(A_tV_t)(X^{u}_t)+\langle\sigma_tu(X^{u}_t,t),\nabla V_t(X^{u}_t)\rangle\right)dt+\nabla V_t(X^{u}_t)^{\top}\sigma_t\,dB_t
\end{aligned}
\tag{3.18}
$$
</div>

把（Value HJB Equation）中 @@MI5c7061727469616c5f74565f7428585f74292b28415f74565f742928585f7429@@ 的表达式代入，得到：

<div class="math-block">
$$
dV_t(X^{u}_t)=\left(\frac{\sigma_t^2}{2}\|\nabla V_t(X^{u}_s)\|^2-c(X^{u}_t,t)+\langle\sigma_su(X^{u}_t,t),\nabla V_t(X^{u}_t)\rangle\right)ds+\nabla V_t(X^{u}_t)^{\top}\sigma_t\,dB_t
\tag{3.19}
$$
</div>

<div class="math-block">
$$
V_T(X^{u}_T)=\Phi(X^{u}_T)
\tag{3.20}
$$
</div>

这便从终端约束 @@MI565f5428585e7b757d5f54293d5c50686928585e7b757d5f5429@@ 出发，恢复了价值函数沿受控过程的后向演化。□

价值函数的 FBSDE 表示以后向 SDE 的形式确立了价值函数在随机过程下的演化。沿轨迹积分这条后向 SDE 并取期望，我们可以导出任意控制 @@MI75@@ 的代价泛函 @@MI4a28782c743b7529@@ 与由最优控制 @@MI755e7b5c737461727d@@ 定义的价值函数 @@MI565f742878293a3d4a5e7b5c737461727d28782c743b755e7b5c737461727d29@@ 之间的显式关系，该关系可以用价值函数写成如下命题。

**命题 3.7**（最优控制与价值函数）给定参考路径测度 @@MI51@@，代价泛函（即 cost-to-go）@@MI4a28782c743b7529@@ 与价值函数 @@MI565f74287829@@ 之间的关系定义为：

<div class="math-block">
$$
J(x,t;u)=V_t(x)+\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\int_t^T\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2\ \middle|\ X^{u}_t=x\right]
\tag{Cost Functional}
$$
</div>

其中 @@MI51@@ 由不受控 SDE @@MI64585f743d6628585f742c742964742b5c7369676d615f742064425f74@@ 定义。此外，最优控制满足：

<div class="math-block">
$$
u^{\star}(x,t)=-\sigma_t\nabla V_t(x)
\tag{Optimal Control}
$$
</div>

**证明。** 首先，对受控随机过程 @@MI28585e7b757d5f74295f7b745c696e5b302c545d7d@@ 与价值函数 @@MI565f742878295c696e20435e7b322c317d285c6d61746862627b527d5e645c74696d65735b302c545d29@@，可以利用定理 2.7 的 Itô 引理写出时间导数：

<div class="math-block">
$$
dV_s(X^{u}_s)=\left[\partial_sV_s(X^{u}_s)+\langle f(X^{u}_s,s)+\sigma_su(X^{u}_s,s),\nabla V_s(X^{u}_s)\rangle+\frac{1}{2}\sigma_s^2\Delta V_s(X^{u}_s)\right]ds+\nabla V_s(X^{u}_s)^{\top}\sigma_s\,dB_s
\tag{3.21}
$$
</div>

然后，我们可以导出区间 @@MI735c696e5b742c545d@@ 上的价值差：

<div class="math-block">
$$
\begin{aligned}
V_T(X^{u}_T)-V_t(X^{u}_t)&=\int_t^T dV_s(X^{u}_s)\\
&=\int_t^T\left(\partial_sV_s(X^{u}_s)+A_sV_s(X^{u}_s)+\langle\sigma_su(X^{u}_s,s),\nabla V_s(X^{u}_s)\rangle\right)ds+\int_t^T\nabla V_s(X^{u}_s)^{\top}\sigma_s\,dB_s
\end{aligned}
\tag{3.22}
$$
</div>

我们可以代入（Value HJB Equation）中 @@MI5c7061727469616c5f73565f7328585f73292b28415f73565f732928585f7429@@ 的表达式并配方，得到：

<div class="math-block">
$$
\begin{aligned}
&\partial_sV_s(X^{u}_s)+A_sV_s(X^{u}_s)+\langle\sigma_su(X^{u}_s,s),\nabla V_s(X^{u}_s)\rangle\\
&\quad=\frac{\sigma_t^2}{2}\|\nabla V_s(X^{u}_s)\|^2-c(X^{u}_s,s)+\langle\sigma_su(X^{u}_s,s),\nabla V_s(X^{u}_s)\rangle\\
&\quad=\frac{\sigma_t^2}{2}\|\nabla V_s(X^{u}_s)\|^2+\langle\sigma_su(X^{u}_s,s),\nabla V_s(X^{u}_s)\rangle+\frac{1}{2}\|u(X^{u}_s,s)\|^2-\frac{1}{2}\|u(X^{u}_s,s)\|^2-c(X^{u}_s,s)\\
&\quad=\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2-\frac{1}{2}\|u(X^{u}_s,s)\|^2-c(X^{u}_s,s)
\end{aligned}
\tag{3.23}
$$
</div>

把 (3.23) 代回 (3.22)，并令 @@MI565f5428585e7b757d5f54293d5c50686928585e7b757d5f5429@@，重新整理并取条件期望 @@MI5c6d61746862627b457d5b5c63646f747c585e7b757d5f743d785d@@，得到：

<div class="math-block">
$$
\begin{aligned}
\Phi(X^{u}_T)-V_t(X^{u}_t)&=\int_t^T\left[\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2-\frac{1}{2}\|u(X^{u}_s,s)\|^2-c(X^{u}_s,s)\right]ds+\int_t^T\nabla V_s(X^{u}_s)^{\top}\sigma_s\,dB_s\\
&=\int_t^T\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2ds-\underbrace{\int_t^T\left(\frac{1}{2}\|u(X^{u}_s,s)\|^2-c(X^{u}_s,s)\right)ds}_{(\star)}+\int_t^T\nabla V_s(X^{u}_s)^{\top}\sigma_s\,dB_s
\end{aligned}
\tag{3.24}
$$
</div>

注意到 @@MI5c50686928585f5429@@ 与 @@MI285c7374617229@@ 都出现在代价泛函 @@MI4a28782c743b7529@@ 的条件期望中，我们重新整理并取期望 @@MI5c6d61746862627b457d5b5c63646f747c585f743d785d@@，得到：

<div class="math-block">
$$
\begin{aligned}
(\star)+\Phi(X^{u}_T)&=V_t(X^{u}_t)+\int_t^T\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2+\int_t^T\nabla V_s(X^{u}_s)^{\top}\sigma_s\,dB_s\\
\underbrace{\mathbb{E}[(\star)+\Phi(X^{u}_T)|X^{u}_t=x]}_{=:J(x,t;u)}&=\mathbb{E}\left[V_t(X^{u}_t)+\int_t^T\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2+\underbrace{\int_t^T\nabla V_s(X^{u}_s)^{\top}\sigma_s\,dB_s}_{\text{vanishes under expectation}}\ \middle|\ X^{u}_t=x\right]
\end{aligned}
$$
</div>

识别出左端正是 cost-to-go 函数 @@MI4a28782c743b7529@@ 的定义，并且 Itô 积分的期望为零，我们得出结论：

<div class="math-block">
$$
J(x,t;u)=V_t(x)+\mathbb{E}\left[\int_t^T\frac{1}{2}\|\sigma_s\nabla V_s(X^{u}_s)+u(X^{u}_s,s)\|^2\ \middle|\ X^{u}_t=x\right]
\tag{Cost Functional}
$$
</div>

这建立了由最优控制 @@MI755e7b5c737461727d@@ 定义的价值函数与任意控制 @@MI75@@ 下的 cost-to-go 之间的关系。由于按定义价值函数等于最优 cost-to-go，即 @@MI565f742878293a3d4a5e7b5c737461727d28782c743b755e7b5c737461727d29@@，因此在最优时该期望必须为零。于是，我们可以从条件

<div class="math-block">
$$
\forall(x,s)\in\mathbb{R}^d\times[0,T],\qquad \|\sigma_s\nabla V_s(x)+u^{\star}(x,s)\|^2=0\ \Longrightarrow\ u^{\star}(x,s)=-\sigma_s\nabla V_s(x)
\tag{3.25}
$$
</div>

导出最优控制 @@MI755e7b5c737461727d28782c7429@@ 的表达式，这恢复了（Optimal Control）中的表达式。□

价值函数也可以利用不受控参考测度 @@MI51@@ 下的期望来表达（Domingo i Enrich et al., 2024; Kappen et al., 2012）。这一表示由（Feynman-Kac Formula）导出，它将在后文使我们能够把随机最优控制与基于路径测度的 Schrödinger 桥表述联系起来。

**命题 3.8**（价值函数的闭式表达（Domingo i Enrich et al. (2024) 中的 Equation 8））给定参考路径测度 @@MI51@@，价值函数 @@MI565f74287829@@ 可以不依赖最优控制 @@MI755e7b5c737461727d@@ 地导出为：

<div class="math-block">
$$
V_t(x)=-\log\mathbb{E}_{X_{0:T}\sim Q}\left[\exp\left(-\left(\int_t^T c(X_s,s)ds+\Phi(X_T)\right)\right)\ \middle|\ X_t=x\right]
\tag{3.26}
$$
</div>

其中 @@MI51@@ 由不受控 SDE @@MI64585f743d6628585f742c742964742b5c7369676d615f742064425f74@@ 定义。

**证明。** 该证明结合了（Value HJB Equation）、（Hopf-Cole Value PDE）与（Feynman-Kac Formula）。首先回顾价值函数求解（Value HJB Equation），其定义为：

<div class="math-block">
$$
\partial_tV_t+A_tV_t-\frac{1}{2}\|\sigma_t^{\top}\nabla V_t\|^2+c=0
\tag{3.27}
$$
</div>

我们在推论 3.4 中证明，它可以通过变量替换 @@MI5c7661727068695f742878293d655e7b2d565f742878297d@@ 变换为（Hopf-Cole Value PDE）：

<div class="math-block">
$$
\begin{aligned}
&\partial_t\varphi_t(x)+\langle f(x,t),\nabla\varphi_t(x)\rangle+\frac{\sigma_t^2}{2}\Delta\varphi_t(x)-c(x,t)\varphi_t(x)=0,\\
&\varphi_T(x)=e^{-\Phi(x)}
\end{aligned}
\tag{3.28}
$$
</div>

应用（Feynman-Kac Formula），我们可以把 @@MI5c7661727068695f74287829@@ 写成在不受控随机过程上的期望：

<div class="math-block">
$$
\begin{aligned}
\varphi_t(x)=e^{-V_t(x)}&=\mathbb{E}_{X_{0:T}\sim Q}\left[\exp\left(-\int_t^T c(X_s,s)ds\right)e^{-\Phi(X_T)}\ \middle|\ X_t=x\right]\\
&=\mathbb{E}_{X_{0:T}\sim Q}\left[\exp\left(-\int_t^T c(X_s,s)ds-\Phi(X_T)\right)\ \middle|\ X_t=x\right]
\end{aligned}
\tag{3.29}
$$
</div>

两边取对数并反号，得到：

<div class="math-block">
$$
V_t(x)=-\log\mathbb{E}_{X_{0:T}\sim Q}\left[\exp\left(-\int_t^T c(X_s,s)ds-\Phi(X_T)\right)\ \middle|\ X_t=x\right]
\tag{3.30}
$$
</div>

它给出了价值函数作为不受控随机过程上期望的闭式表达。□

上面的 Feynman-Kac 表示把价值函数写成关于参考路径测度 @@MI51@@ 的对数期望。这一表述给出了最优 cost-to-go 的闭式刻画，但尚未显式描述最优受控过程与参考动力学之间的差异。为了使这一关系具体化，我们把 SOC 解释为路径空间上的测度变换：最优路径 @@MI505e7b5c737461727d@@ 是通过用价值函数的变化对参考过程 @@MI51@@ 重新加权得到的。

**命题 3.9**（最优路径测度与参考路径测度之间的 Radon–Nikodym 导数）最优受控路径测度 @@MI505e7b5c737461727d@@ 与参考路径测度 @@MI51@@ 之间的 Radon–Nikodym 导数（RND）定义为：

<div class="math-block">
$$
\frac{dP^{\star}}{dQ}(X_{0:T})=e^{-\Phi(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}
\tag{Optimal Path RND}
$$
</div>

由此直接得到最优路径测度：

<div class="math-block">
$$
P^{\star}(X_{0:T})=\frac{1}{Z}Q(X_{0:T})e^{-\Phi(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}
\tag{Optimal Path Measure}
$$
</div>

<div class="math-block">
$$
Z:=\mathbb{E}_Q\left[e^{-\Phi(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}\right]
\tag{Normalization Constant}
$$
</div>

其中 @@MI5a@@ 是归一化常数。此外，由于指数因子只依赖于端点 @@MI28585f302c585f5429@@，最优路径测度 @@MI505e7b5c737461727d28585f302c585f5429@@ 的联合端点分布为：

<div class="math-block">
$$
P^{\star}(X_0,X_T)=\frac{1}{Z}Q(X_0,X_T)e^{-\Phi(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}
\tag{3.31}
$$
</div>

**证明。** 为证明这一点，我们利用定理 2.20 中 RND 的形式，其中两个路径测度由如下 SDE 生成：

<div class="math-block">
$$
P^{\star}:\quad dX_t=\left(f(X_t,t)+\sigma_tu^{\star}(X_t,t)\right)dt+\sigma_t\,dB_t
\tag{3.32}
$$
</div>

<div class="math-block">
$$
Q:\quad dX_t=f(X_t,t)dt+\sigma_t\,dB_t
\tag{3.33}
$$
</div>

由此得到 RND：

<div class="math-block">
$$
\frac{dP^{\star}}{dQ}(X_{0:T})=\exp\left(-\frac{1}{2}\int_0^T\|u^{\star}(X_t,t)\|^2dt+\int_0^T u^{\star}(X_t,t)^{\top}dB_t\right)
\tag{3.34}
$$
</div>

代入用价值函数表示的最优控制的定义 @@MI755e7b5c737461727d28585f742c74293d2d5c7369676d615f745c6e61626c6120565f7428585f7429@@，得到：

<div class="math-block">
$$
\begin{aligned}
\frac{dP^{\star}}{dQ}(X_{0:T})&=\exp\left(-\frac{1}{2}\int_0^T\|-\sigma_t\nabla V_t(X_t)\|^2dt+\int_0^T-\sigma_t\nabla V_t(X_t)^{\top}dB_t\right)\\
&=\exp\left(-\int_0^T\frac{\sigma_t^2}{2}\|\nabla V_t(X_t)\|^2dt-\int_0^T\nabla V_t(X_t)^{\top}\sigma_t\,dB_t\right)
\end{aligned}
\tag{3.35}
$$
</div>

回顾（Value HJB Equation）也包含表达式 @@MI5c667261637b5c7369676d615f745e327d7b327d5c7c5c6e61626c6120565f7428585f74295c7c5e32@@，可将其单独解出为：

<div class="math-block">
$$
\partial_tV_t(x)=-(A_tV_t)(x)+\frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2-c(x,t)\ \Longrightarrow\ \frac{\sigma_t^2}{2}\|\nabla V_t(x)\|^2=\partial_tV_t(x)+(A_tV_t)(x)+c(x,t)
\tag{3.36}
$$
</div>

把它代入积分，得到：

<div class="math-block">
$$
\begin{aligned}
\frac{dP^{\star}}{dQ}(X_{0:T})&=\exp\left(-\int_0^T\left(\partial_tV_t(X_t)+(A_tV_t)(X_t)+c(X_t,t)\right)dt-\int_0^T\nabla V_t(X_t)^{\top}\sigma_t\,dB_t\right)\\
&=\exp\left(-\underbrace{\int_0^T\left(\left(\partial_tV_t(X_t)+(A_tV_t)(X_t)\right)dt+\nabla V_t(X_t)^{\top}\sigma_t\,dB_t\right)}_{dV_t(X_t)}-\int_0^T c(X_t,t)dt\right)
\end{aligned}
\tag{3.37}
$$
</div>

由于对价值过程的 Itô 积分再积分即得价值差，可以写成：

<div class="math-block">
$$
\begin{aligned}
\frac{dP^{\star}}{dQ}(X_{0:T})&=\exp\left(-\underbrace{\int_0^T dV_t(X_t)}_{(V_T(X_T)-V_0(X_0))}-\int_0^T c(x,t)dt\right)\\
&=\exp\left(-V_T(X_T)+V_0(X_0)-\int_0^T c(x,t)dt\right)
\end{aligned}
\tag{3.38}
$$
</div>

两边乘以参考路径测度并按归一化因子缩放，得到最优路径测度的表达式：

<div class="math-block">
$$
P^{\star}(X_{0:T})=\frac{1}{Z}e^{-V_T(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}Q(X_{0:T})
\tag{3.39}
$$
</div>

其中 @@MI5a@@ 定义为使该分布积分为一：

<div class="math-block">
$$
\begin{aligned}
&\int\frac{1}{Z}e^{-V_T(X_T)+V_0(X_0)-\int_0^T c(x,t)dt}Q(X_{0:T})\,dX_{0:T}=1\\
&\quad\Longrightarrow\quad \frac{1}{Z}\mathbb{E}_Q\left[e^{-V_T(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}\right]=1\\
&\quad\Longrightarrow\quad Z:=\mathbb{E}_Q\left[e^{-V_T(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}\right]
\end{aligned}
\tag{3.40}
$$
</div>

这便完成了最优 RND 与最优路径测度表达式的推导。由于指数缩放因子只依赖于端点 @@MI28585f302c585f5429@@，我们可以导出端点分布的表达式：

<div class="math-block">
$$
P^{\star}(X_0,X_T)=\frac{1}{Z}Q(X_0,X_T)e^{-V_T(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt}
\tag{3.41}
$$
</div>

这意味着最优路径测度的端点分布是参考路径测度被初始与终端价值函数做指数倾斜（exponential tilting）的结果。代入终端约束 @@MI565f5428585f54293d5c50686928585f5429@@，即得命题 3.9 中的最终表达式。□

（Optimal Path Measure）的表达式揭示了求解 SOC 问题的关键难点。也就是说，最优路径测度不仅是参考路径测度被终端代价 @@MI2d565f5428585f5429@@ 倾斜，还被初始价值函数 @@MI565f3028585f3029@@ 倾斜；而 @@MI565f3028585f3029@@ 如命题 3.8 所定义，是随机路径上的期望，是难以处理（intractable）的。这促使我们定义无记忆参考过程（memoryless reference processes），以消除最优路径对初始价值函数的依赖。

**Box 3.1**（无记忆参考过程消除初始价值函数偏差）考虑一个参考过程 @@MI51@@，其初始状态与终端状态的联合分布相互独立，从而端点分布可分解为：

<div class="math-block">
$$
Q(X_0,X_T)=q_0(X_0)q_T(X_T)
\tag{3.42}
$$
</div>

由命题 3.9，我们指出最优路径测度 @@MI505e7b5c737461727d@@ 的端点分布是参考分布的指数倾斜：

<div class="math-block">
$$
P^{\star}(X_0,X_T)=\frac{1}{Z}Q(X_0,X_T)e^{-\Phi(X_T)+V_0(X_0)}
\tag{3.43}
$$
</div>

其中我们考虑没有运行代价函数的常见情形 @@MI635c65717569762030@@。于是，最优过程 @@MI505e7b5c737461727d@@ 下的终端分布满足：

<div class="math-block">
$$
\begin{aligned}
p^{\star}_T(X_T)&=\int_{\mathbb{R}^d}P^{\star}(X_0,X_T)dX_0=\int_{\mathbb{R}^d}Q(X_0,X_T)e^{-\Phi(X_T)+V_0(X_0)}dX_0\\
&=\int_{\mathbb{R}^d}q_0(X_0)q_T(X_T)e^{-\Phi(X_T)}e^{V_0(X_0)}dX_0=q_T(X_T)e^{-\Phi(X_T)}\underbrace{\int_{\mathbb{R}^d}q_0(X_0)e^{V_0(X_0)}dX_0}_{\text{constant normalization}}\\
&=\frac{1}{Z}q_T(X_T)e^{-\Phi(X_T)}
\end{aligned}
\tag{3.44}
$$
</div>

其中初始价值函数积成了一个常数归一化因子，从而无需显式计算 @@MI565f3028585f3029@@。此外，我们可以定义 @@MI5c50686928585f5429@@，使终端边缘恰为目标分布 @@MI5c70695f5428585f5429@@：

<div class="math-block">
$$
\frac{1}{Z}q_T(X_T)e^{-\Phi(X_T)}=\pi_T(X_T)\ \Longrightarrow\ \frac{q_T(X_T)}{Z\pi_T(X_T)}=e^{\Phi(X_T)}\ \Longrightarrow\ \Phi(X_T)=\log\frac{q_T(X_T)}{\pi_T(X_T)}-\log Z
\tag{3.45}
$$
</div>

这给出了一个不需要计算 @@MI565f3028585f3029@@ 的可处理目标。无记忆参考过程的例子包括：

(i) 线性参考漂移 @@MI663a3d415f74585f742b625f74@@，其中 @@MI415f745c696e5c6d61746862627b527d5e7b645c74696d657320647d@@、@@MI625f745c696e5c6d61746862627b527d5e64@@，且噪声随时间增长，使初始分布为标准零均值 Gaussian 分布 @@MI585f305c73696d5c6d61746863616c7b4e7d28302c495f6429@@。这包括 Song et al. (2020b) 中使用的方差保持 SDE。

<div class="math-block">
$$
Q:\quad dX_t=-\frac{1}{2}\beta_tX_tdt+\sqrt{\beta_t}\,dB_t,\qquad X_0\sim\mathcal{N}(0,I_d)\ \Longrightarrow\ Q(X_0,X_T)\approx q_0(X_0)q_T(X_T)
$$
</div>

(ii) Brownian 运动参考漂移 @@MI663a3d30@@，初始分布为 Dirac delta @@MI5c70695f303a3d5c64656c74615f30@@。

<div class="math-block">
$$
Q:\quad dX_t=\sigma_t\,dB_t,\qquad X_0=0\ \Longrightarrow\ Q(X_0,X_T)\approx\delta_0(X_0)q_T(X_T)
$$
</div>

虽然这说明我们可以通过把参考过程显式设计为无记忆的、从而不必计算初始价值函数 @@MI565f3028585f3029@@ 来求解 SOC 问题，但这种构造把我们限制在一个有限的、相对缺乏信息量的参考动力学类别中，对给定系统未必能提供有意义的先验。为了克服这一限制，我们将通过把初始价值函数吸收进终端代价来重新表述 SOC 目标，从而允许更广泛的参考过程类别，以及更具表达力的先验动力学。

### 3.2 带随机最优控制的 Schrödinger 桥

在本节中，我们将改造随机最优控制（SOC）理论，用来求解具有任意先验动力学与初始分布的（Dynamic SB Problem）。首先回顾，定理 2.24 的 Hopf-Cole 变换用一对前向-后向 SB 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 表示最优控制 @@MI755e7b5c737461727d@@ 与概率密度 @@MI705e7b5c737461727d5f74@@：

<div class="math-block">
$$
u^{\star}(x,t)=\sigma_t\nabla\log\varphi_t(x),\qquad p^{\star}_t(x)=\varphi_t(x)\hat\varphi_t(x)
\tag{3.46}
$$
</div>

其中 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 在（Schrödinger Potentials）中定义为：

<div class="math-block">
$$
\begin{cases}
\displaystyle \varphi_t(x)=\int_{\mathbb{R}^d}Q_{T|t}(y|x)\varphi_T(y)dy\\[8pt]
\displaystyle \hat\varphi_t(x)=\int_{\mathbb{R}^d}Q_{t|0}(x|y)\hat\varphi_0(y)dy
\end{cases}
\qquad\text{s.t.}\qquad
\begin{cases}
\pi_0(x)=\varphi_0(x)\hat\varphi_0(x)\\[6pt]
\pi_T(x)=\varphi_T(x)\hat\varphi_T(x)
\end{cases}
\tag{Schrödinger Potentials}
$$
</div>

现在，我们观察到最优控制可以有两种等价写法——用价值函数 @@MI565f74287829@@（命题 3.7）或用 Schrödinger 势 @@MI5c7661727068695f74287829@@（式 (3.46)）——据此改写 (3.1) 中的原始 SOC 问题。这使我们能够导出价值函数与 SB 势之间的关系：

<div class="math-block">
$$
u^{\star}(x,t)=-\sigma_t\nabla V_t(x)=\sigma_t\nabla\log\varphi_t(x)\ \Longrightarrow\ V_t(x)=-\log\varphi_t(x)
\tag{SB Value Function}
$$
</div>

由于终端代价由终端价值函数给出，即 @@MI5c5068692878293d565f54287829@@，我们也可以把终端代价用 SB 势写成：

<div class="math-block">
$$
\Phi(x)=V_T(x)=-\log\varphi_T(x)=-\log\frac{\pi_T(x)}{\hat\varphi_T(x)}=\log\frac{\hat\varphi_T(x)}{\pi_T(x)}
\tag{SB Terminal Cost}
$$
</div>

其中我们代入了（Schrödinger Potentials）中的 @@MI5c70695f542878293d5c7661727068695f542878295c6861745c7661727068692878295c205c52696768746172726f775c205c7661727068695f542878293d5c64667261637b5c70695f542878297d7b5c6861745c7661727068695f742878297d@@。

把（SB Value Function）与（SB Terminal Cost）代入命题 3.9 的结果，可以把求解动态 SB 问题的最优路径 RND 与路径测度 @@MI505e7b5c737461727d@@ 写为：

<div class="math-block">
$$
\frac{dP^{\star}}{dQ}(X_{0:T})=\exp\left(-\Phi(X_T)+V_0(X_0)\right)=\exp\left(-\log\frac{\hat\varphi_T(X_T)}{\pi_T(X_T)}-\log\varphi_0(X_0)\right)
\tag{Optimal SB Path RND}
$$
</div>

<div class="math-block">
$$
P^{\star}(X_{0:T})=\frac{1}{Z}Q(X_{0:T})\exp\left(-\log\frac{\hat\varphi_T(X_T)}{\pi_T(X_T)}-\log\varphi_0(X_0)\right)
\tag{Optimal SB Path Measure}
$$
</div>

利用（SB Value Function）与（SB Terminal Cost），我们还定义了 SOC 问题的另一种 Schrödinger 桥形式，它给出最优的 SB 解。

**定义 3.10**（带随机最优控制的 Schrödinger 桥（SB-SOC））给定满足（Hopf-Cole PDEs）中线性 PDE 的 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@，(SOC Objective) 可以用 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 表述为：

<div class="math-block">
$$
\inf_{u}\ \mathbb{E}_{X^{u}_{0:T}\sim P^{u}}\left[\int_0^T\frac{1}{2}\|u(X^{u}_t,t)\|^2dt+\log\frac{\hat\varphi_T(X^{u}_T)}{\pi_T(X^{u}_T)}\right]
\tag{SB-SOC Objective}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad dX^{u}_t=\left(f(X^{u}_t,t)+\sigma_tu(X^{u}_t,t)\right)dt+\sigma_t\,dB_t,\qquad X^{u}_0\sim\pi_0
$$
</div>

其中 @@MI7528782c7429@@ 是产生路径测度 @@MI505e7b757d@@ 的控制漂移，@@MI6628782c7429@@ 是参考过程 @@MI51@@ 的漂移，@@MI5c7369676d615f74@@ 是扩散系数，@@MI64425f74@@ 是 @@MI64@@ 维 Brownian 运动。

给定（SB-SOC Objective），我们可以类比（Cost Functional），定义从任意固定点 @@MI28782c74295c696e5c6d61746862627b527d5e645c74696d65735b302c545d@@ 出发、在时刻 @@MI74@@ 与控制 @@MI75@@ 下的 cost-to-go：

<div class="math-block">
$$
J(x,t;u):=\mathbb{E}_{X^{u}_{t:T}\sim P^{u}}\left[\int_t^T\frac{1}{2}\|u(X^{u}_s,s)\|^2ds+\log\frac{\hat\varphi_T(X^{u}_T)}{\pi_T(X^{u}_T)}\ \middle|\ X^{u}_t=x\right]
\tag{3.47}
$$
</div>

我们还可以证明（SB-SOC Objective）消除了初始值偏差，并且不需要像 Box 3.1 中讨论的那样定义无记忆参考过程。

**命题 3.11**（Schrödinger 势消除初始值偏差）（SB-SOC Objective）不需要计算初始价值函数 @@MI565f30287829@@。特别地，在最优控制 @@MI755e7b5c737461727d@@ 下，所诱导的路径测度 @@MI505e7b5c737461727d@@ 自动满足终端边缘约束 @@MI705e7b5c737461727d5f5428785f54293d5c70695f5428785f5429@@，且与初始价值函数 @@MI565f30287829@@ 无关。

**证明。** 从 (Optimal SB Path Measure) 的 SB-SOC 表示出发，我们可以把最优端点分布写为：

<div class="math-block">
$$
P^{\star}(X_0,X_T)=\frac{1}{Z}Q(X_0,X_T)\exp\left(-\log\frac{\hat\varphi_T(X_T)}{\pi_T(X_T)}-\log\varphi_0(X_0)\right)
\tag{3.48}
$$
</div>

对 @@MI585f30@@ 积分，得到最优受控路径的终端边缘 @@MI705e7b5c737461727d5f54@@ 等于：

<div class="math-block">
$$
p^{\star}_T(X_T)=\int_{\mathbb{R}^d}Q(X_0,X_T)\exp\left(-\log\frac{\hat\varphi_T(X_T)}{\pi_T(X_T)}-\log\varphi_0(X_0)\right)dX_0
\tag{3.49}
$$
</div>

重新整理指数项，我们有：

<div class="math-block">
$$
p^{\star}_T(X_T)=\frac{\pi_T(X_T)}{\hat\varphi_T(X_T)}\int_{\mathbb{R}^d}Q(X_0,X_T)\frac{1}{\varphi_0(X_0)}dX_0
\tag{3.50}
$$
</div>

利用分解 @@MI5128585f302c585f54293d5128585f547c585f30295c70695f3028585f3029@@ 以及边界条件 @@MI5c70695f302878293d5c7661727068695f302878295c6861745c7661727068695f30287829@@，得到：

<div class="math-block">
$$
\begin{aligned}
p^{\star}_T(X_T)&=\frac{\pi_T(X_T)}{\hat\varphi_T(X_T)}\int_{\mathbb{R}^d}Q(X_T|X_0)\pi_0(X_0)\frac{\hat\varphi_0(X_0)}{\pi_0(X_0)}dX_0\\
&=\frac{\pi_T(X_T)}{\hat\varphi_T(X_T)}\underbrace{\int_{\mathbb{R}^d}Q(X_T|X_0)\hat\varphi_0(X_0)dX_0}_{=\hat\varphi_T(X_T)}=\pi_T(X_T)
\end{aligned}
\tag{3.51}
$$
</div>

这表明，求解（SB-SOC Objective）的最优控制 @@MI755e7b5c737461727d@@ 所诱导的最优路径测度 @@MI505e7b5c737461727d@@，其终端分布恰好匹配 @@MI705e7b5c737461727d5f543d5c70695f54@@，而不依赖于初始值 @@MI565f3028585f3029@@。□

现在我们可以刻画由最优控制 @@MI755e7b5c737461727d@@ 诱导的完整最优路径测度。特别地，我们将证明 Schrödinger 势 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 给出了最优桥测度关于参考过程 @@MI51@@ 的清晰分解，这揭示了端点势如何对参考动力学的轨线重新加权，从而产生 Schrödinger 桥。此外，最优路径密度 @@MI505e7b5c737461727d28585f7b303a547d29@@ 及其相关的边缘密度 @@MI705e7b5c737461727d5f74@@ 与联合密度 @@MI705e7b5c737461727d5f7b732c747d28792c7829@@，都可以显式地用势写出。

**命题 3.12**（SB-SOC 的最优路径密度）求解（SB-SOC Objective）的 Schrödinger 桥路径测度可以用 SB 势写成：

<div class="math-block">
$$
P^{\star}(X_{0:T})=\frac{1}{Z}Q(X_{0:T})\frac{\varphi_T(X_T)\hat\varphi_0(X_0)}{\pi_0(X_0)}=\frac{1}{Z}Q(X_{0:T}|X_0)\varphi_T(X_T)\hat\varphi_0(X_0)
\tag{SB-SOC Path}
$$
</div>

并且时刻 @@MI74@@ 的边缘密度可分解为：

<div class="math-block">
$$
p^{\star}_t(x)=\hat\varphi_t(x)\varphi_t(x)
\tag{SB-SOC Density}
$$
</div>

此外，对任意 @@MI735c6c652074@@，@@MI585f733d79@@ 与 @@MI585f743d78@@ 的联合密度满足：

<div class="math-block">
$$
p^{\star}_{s,t}(y,x)=Q(X_t=x|X_s=y)\hat\varphi_s(y)\varphi_t(x),\qquad s\le t
\tag{SB-SOC Joint Density}
$$
</div>

**证明。** 利用价值函数的另一种定义，我们同样可以借助 Schrödinger 势导出最优 SB 路径测度 @@MI505e7b5c737461727d@@。由命题 3.9，我们已经证明最优路径测度可写为：

<div class="math-block">
$$
P^{\star}(X_{0:T})=\frac{1}{Z}Q(X_{0:T})\exp\left(-V_T(X_T)+V_0(X_0)-\int_0^T c(X_t,t)dt\right)
\tag{3.52}
$$
</div>

由于动态 SB 问题被定义为一个 KL 最小化问题，它只产生二次型控制代价，因此我们有 @@MI635c65717569762030@@。于是，代入（SB Terminal Cost）与（SB Value Function），得到：

<div class="math-block">
$$
\begin{aligned}
P^{\star}(X_{0:T})&=\frac{1}{Z}Q(X_{0:T})\exp\left(-V_T(X_T)+V_0(X_0)\right)=\frac{1}{Z}Q(X_{0:T})\exp\left(\log\varphi_T(X_T)-\log\varphi_0(X_0)\right)\\
&=\frac{1}{Z}Q(X_{0:T})\varphi_T(X_T)\frac{1}{\varphi_0(X_0)}=\frac{1}{Z}Q(X_{0:T})\frac{\varphi_T(X_T)\hat\varphi_0(X_0)}{\pi_0(X_0)}\\
&=\frac{1}{Z}\underbrace{\frac{Q(X_{0:T})}{\pi_0(X_0)}}_{=Q(X_{0:T}|X_0)}\varphi_T(X_T)\hat\varphi_0(X_0)=\frac{1}{Z}Q(X_{0:T}|X_0)\varphi_T(X_T)\hat\varphi_0(X_0)
\end{aligned}
\tag{3.53}
$$
</div>

其中我们使用了恒等式 @@MI5128585f7b303a547d293d5128585f7b303a547d7c585f30295c70695f3028585f3029@@。为得到时刻 @@MI74@@ 的边缘密度 @@MI705e7b5c737461727d5f74@@，我们可以定义对满足 @@MI585f743d78@@ 的路径 @@MI585f7b303a547d@@ 的分布，并对所有路径 @@MI585f7b303a547d@@ 积分：

<div class="math-block">
$$
p^{\star}_t(x)=\int\delta(X_t-x)\varphi_T(X_T)\hat\varphi_0(X_0)Q(dX_{0:T}|X_0)
\tag{3.54}
$$
</div>

由于被积函数只乘以在 @@MI585f30@@ 与 @@MI585f54@@ 处取值的势，我们可以积掉路径坐标，只留下 @@MI585f30@@ 与 @@MI585f54@@，并应用参考路径测度的 Markov 性质，得到边缘密度的简化表达式：

<div class="math-block">
$$
\begin{aligned}
p^{\star}_t(x)&=\int Q(X_T,X_t=x|X_0)\varphi_T(X_T)\hat\varphi_0(X_0)dX_0dX_T\\
&=\iint Q(X_T|X_t=x)Q(X_t=x|X_0)\varphi_T(X_T)\hat\varphi_0(X_0)dX_0dX_T\\
&=\underbrace{\left(\int Q(X_T|X_t=x)\varphi_T(X_T)dX_T\right)}_{=\hat\varphi_t(x)}\underbrace{\left(\int Q(X_t=x|X_0)\hat\varphi_0(X_0)dX_0\right)}_{=\varphi_t(x)}\\
&=\hat\varphi_t(x)\varphi_t(x)
\end{aligned}
\tag{3.55}
$$
</div>

为导出任意 @@MI735c6c652074@@ 的联合分布，我们可以类似（SB-SOC Density）地加入对 @@MI585f733d79@@ 的额外条件，并应用 @@MI51@@ 的 Markov 性质，得到：

<div class="math-block">
$$
\begin{aligned}
p^{\star}_{s,t}(y,x)&=\int Q(X_T,X_t=x,X_s=y|X_0)\varphi_T(X_T)\hat\varphi_0(X_0)dX_0dX_T\\
&=\iint Q(X_T|X_t=x)Q(X_t=x|X_s=y)Q(X_s=y|X_0)\varphi_T(X_T)\hat\varphi_0(X_0)dX_0dX_T\\
&=Q(X_t=x|X_s=y)\underbrace{\left(\int Q(X_T|X_t=x)\varphi_T(X_T)dX_T\right)}_{=\hat\varphi_t(x)}\underbrace{\left(\int Q(X_t=x|X_0)\hat\varphi_0(X_0)dX_0\right)}_{=\varphi_t(x)}\\
&=Q(X_t=x|X_s=y)\hat\varphi_t(x)\varphi_t(x)
\end{aligned}
\tag{3.56}
$$
</div>

这就是最优 SB-SOC 路径测度下，时刻 @@MI73@@ 的 @@MI585f733d79@@ 与时刻 @@MI74@@ 的 @@MI585f743d78@@ 的联合概率密度。□

综合起来，这些结果表明，Schrödinger 桥的 SOC 表述完全可以由参考动力学 @@MI51@@ 与终端 Schrödinger 势 @@MI5c7661727068695f30@@ 和 @@MI5c6861745c7661727068695f54@@ 刻画，中间势由（Schrödinger Potentials）定义，无需显式计算价值函数。基于这一改写，我们现在可以导出可处理的训练目标：从提议 SDE 中采样随机路径，并最小化控制漂移相对于参考漂移的散度，以此估计最优控制。

### 3.3 求解 SOC 问题的目标函数

在本节中，我们引入三种可用于求解（SOC Objective）中定义的 SOC 问题的目标函数：相对熵损失 @@MI5c6d61746863616c7b4c7d5f7b52457d@@、对数方差损失 @@MI5c6d61746863616c7b4c7d5f7b4c567d@@ 与交叉熵损失 @@MI5c6d61746863616c7b4c7d5f7b43457d@@（Nüsken et al., 2021）。

由于 SOC 目标本质上是控制 @@MI75@@ 生成的受控路径测度 @@MI505e7b757d@@ 与最优控制 @@MI755e7b5c737461727d@@ 生成的最优路径测度 @@MI505e7b5c737461727d3a3d505e7b755e7b5c737461727d7d@@ 之间的 KL 散度，自然可以考虑一个最小化 @@MI505e7b757d@@ 与 @@MI505e7b5c737461727d@@ 之间 KL 散度或反向 KL 散度的损失函数，其定义为：

<div class="math-block">
$$
KL(P^{u}\|P^{\star})=\mathbb{E}_{P^{u}}\left[\log\frac{dP^{u}}{dP^{\star}}\right],\qquad KL(P^{\star}\|P^{u})=\mathbb{E}_{P^{\star}}\left[\log\frac{dP^{\star}}{dP^{u}}\right]
\tag{3.57}
$$
</div>

二者在 @@MI4b4c28505e7b757d5c7c505e7b5c737461727d293d4b4c28505e7b5c737461727d5c7c505e7b757d293d30@@ 时都在 @@MI505e7b757d3d505e7b5c737461727d@@ 处给出唯一极小点。这两个散度正定义了相对熵（RE）损失与交叉熵（CE）损失（Nüsken et al., 2021）。在下面的定义中，我们将给出它们的路径测度形式，并导出其关于控制漂移 @@MI75@@ 的路径积分形式。

**定义 3.13**（相对熵（RE）损失）受控路径测度 @@MI505e7b757d@@ 与最优路径测度 @@MI505e7b5c737461727d@@ 之间的相对熵（RE）损失定义为 KL 散度：

<div class="math-block">
$$
\mathcal{L}_{RE}(P^{u},P^{\star}):=KL(P^{u}\|P^{\star})=\mathbb{E}_{P^{u}}\left[\log\frac{dP^{u}}{dP^{\star}}\right]
\tag{Relative Entropy Objective}
$$
</div>

令 @@MI7528782c7429@@ 表示生成 @@MI505e7b757d@@ 的控制，@@MI585e7b757d5f7b303a547d3d28585e7b757d5f74295f7b745c696e5b302c545d7d@@ 表示（Controlled SDE）下的随机过程。则 RE 损失具有路径积分形式：

<div class="math-block">
$$
\mathcal{L}_{RE}(u):=\mathbb{E}_{X^{u}_{0:T}\sim P^{u}}\left[\frac{1}{2}\int_0^T\|u(X^{u}_t,t)\|^2dt+\Phi(X^{u}_T)+\int_0^T c(X^{u}_t,t)dt\right]
\tag{RE Loss}
$$
</div>

**推导。** 为导出这一损失，我们利用（Girsanov's Theorem）以及命题 3.12 中关于最优路径测度与参考路径测度之间 Radon–Nikodym 导数的推导。由于 @@MI505e7b757d@@ 是参考过程 @@MI51@@ 的受控版本，我们写：

<div class="math-block">
$$
\mathbb{E}_{P^{u}}\left[\log\frac{dP^{u}}{dP^{\star}}\right]=\mathbb{E}_{P^{u}}\left[\log\frac{dP^{u}}{dQ}+\log\frac{dQ}{dP^{\star}}\right]=\mathbb{E}_{P^{u}}\left[\underbrace{\log\frac{dP^{u}}{dQ}}_{\text{Girsanov}}-\log\frac{dP^{\star}}{dQ}\right]
\tag{3.58}
$$
</div>

由于 @@MI505e7b757d@@ 与 @@MI51@@ 仅相差控制漂移 @@MI5c7369676d61207528782c7429@@，可以应用（Path RND）写出第一项 @@MI5c667261637b64505e7b757d7d7b64517d@@：

<div class="math-block">
$$
\frac{dP^{u}}{dQ}(X_{0:T})=\exp\left(-\frac{1}{2}\int_0^T\|u(X_t,t)\|^2dt+\int_0^T u(X_t,t)^{\top}dB_t\right)
\tag{3.59}
$$
</div>

代入它以及（Optimal Path RND），得到相对熵目标 @@MI5c6d61746863616c7b4c7d5f7b52457d@@ 的积分形式：

<div class="math-block">
$$
\begin{aligned}
\mathcal{L}_{RE}(u)&=\mathbb{E}_{X^{u}_{0:T}\sim P^{u}}\left[\log\frac{dP^{u}}{dQ}(X^{u}_{0:T})-\log\frac{dP^{\star}}{dQ}(X^{u}_{0:T})\right]\\
&=\mathbb{E}_{X^{u}_{0:T}\sim P^{u}}\left[-\frac{1}{2}\int_0^T\|u(X^{u}_t,t)\|^2dt+\int_0^T u(X^{u}_t,t)^{\top}dB_t+V_T(X^{u}_T)-V_0(X^{u}_0)+\int_0^T c(X^{u}_t,t)dt\right]
\end{aligned}
\tag{3.60}
$$
</div>

按定义，有 @@MI565f5428585e7b757d5f54293d5c50686928585e7b757d5f5429@@，且初始分布固定为 @@MI585f305c73696d5c70695f30@@，所以 @@MI565f3028585f3029@@ 是常数。于是得到 @@MI5c6d61746863616c7b4c7d5f7b52457d287529@@ 的最终形式：

<div class="math-block">
$$
\mathcal{L}_{RE}(u):=\mathbb{E}_{X^{u}_{0:T}\sim P^{u}}\left[\frac{1}{2}\int_0^T\|u(X^{u}_t,t)\|^2dt+\Phi(X^{u}_T)+\int_0^T c(X^{u}_t,t)dt\right]
\tag{3.61}
$$
</div>

这正是我们定义中的（RE Loss）。□

尽管相对熵损失在 @@MI505e7b757d3d505e7b5c737461727d@@ 时具有唯一极小点，但用梯度 @@MI5c6e61626c615f755c6d61746863616c7b4c7d5f7b52457d287529@@（关于 @@MI75@@）或其参数梯度 @@MI5c6e61626c615f7b5c74686574617d5c6d61746863616c7b4c7d5f7b52457d28755f7b5c74686574617d29@@ 优化 @@MI75@@ 时，由于期望是在 @@MI505e7b757d@@ 下取的，需要对完整的 SDE 轨迹 @@MI28585e7b757d5f74295f7b745c696e5b302c545d7d@@ 求微分。实践中，若 @@MI28585e7b757d5f74295f7b745c696e5b302c545d7d@@ 由 SDE 求解器（如 Euler-Maruyama 方法）生成，则需要在每个模拟步保存完整的计算图，这是内存密集的。

为得到实用的估计器，REINFORCE 技巧使我们能够把（Relative Entropy Objective）改写成在 stop-gradient 采样测度 @@MI505e7b5c62617220757d@@ 下的期望，其中 @@MI515e7b5c62617220757d3a3d5c6f70657261746f726e616d657b73746f70677261647d28515e7b757d29@@ 是不跟踪梯度的受控生成元（Mnih et al., 2014; Ranganath et al., 2014; Williams, 1992）。

**定义 3.14**（REINFORCE 相对熵（RERF）损失）REINFORCE 相对熵（RERF）损失定义为在 @@MI505e7b5c62617220757d@@ 下的期望，其中 @@MI515e7b5c62617220757d3a3d5c6f70657261746f726e616d657b73746f70677261647d28515e7b757d29@@ 是不跟踪梯度的受控生成元：

<div class="math-block">
$$
\mathcal{L}_{RERF}(P^{u},P^{\star}):=\mathbb{E}_{P^{\bar u}}\left[\log\frac{dP^{u}}{dP^{\bar u}}\left(\log\frac{dP^{\star}}{dP^{\bar u}}+C\right)\right]
\tag{RERF Loss}
$$
</div>

其中 @@MI435c696e5c6d61746862627b527d@@ 是任意常数。关键之处在于其梯度与相对熵损失的梯度对齐，即 @@MI5c6e61626c615f75204b4c28505e7b757d5c7c505e7b757d293d5c6e61626c615f755c6d61746863616c7b4c7d5f7b524552467d28505e7b757d2c505e7b5c737461727d29@@。

虽然（RERF Loss）给出了相对熵梯度的无偏估计器，满足 @@MI5c6e61626c615f75204b4c28505e7b757d5c7c505e7b757d293d5c6e61626c615f755c6d61746863616c7b4c7d5f7b524552467d28505e7b757d2c505e7b5c737461727d29@@，但要注意的是，它应被理解为一种计算上的替代（computational surrogate），而不是真正的损失函数——因为其数值的下降并不必然对应 KL 散度本身的单调减小。相反，它的作用是为学习诱导目标路径测度的最优控制提供可处理的梯度估计器。

另一种目标是真正的损失函数，且不需要在 @@MI505e7b757d@@ 下取期望的，是交叉熵（CE）损失，它就是反向 KL 散度，只不过期望是在固定的最优路径测度 @@MI505e7b5c737461727d@@ 而非 @@MI505e7b757d@@ 上取的。

**定义 3.15**（交叉熵（CE）损失）受控路径测度 @@MI505e7b757d@@ 与最优路径测度 @@MI505e7b5c737461727d@@ 之间的交叉熵（CE）损失定义为 KL 散度：

<div class="math-block">
$$
\mathcal{L}_{CE}(P^{u},P^{\star}):=KL(P^{\star}\|P^{u})=\mathbb{E}_{P^{\star}}\left[\log\frac{dP^{\star}}{dP^{u}}\right]
\tag{Cross Entropy Objective}
$$
</div>

令 @@MI7628782c7429@@ 表示生成 @@MI505e7b767d@@ 的任意固定控制漂移，@@MI585e7b767d5f7b303a547d3d28585e7b767d5f74295f7b745c696e5b302c545d7d@@ 表示 @@MI505e7b767d@@ 下的随机过程。则 CE 损失具有路径积分形式：

<div class="math-block">
$$
\begin{aligned}
\mathcal{L}_{CE}(u)=\frac{1}{Z}\mathbb{E}_{X^{v}_{0:T}\sim P^{v}}\Bigg[&\underbrace{\exp\left(-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt-\frac{1}{2}\int_0^T\|v(X^{v}_t,t)\|^2dt-\int_0^T v(X^{v}_t,t)^{\top}dB^{v}_t\right)}_{(\star)}\\
&\times\Bigg(\underbrace{\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T(u\cdot v)(X^{v}_t,t)dt-\int_0^T u(X^{v}_t,t)^{\top}dB^{v}_t-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt}_{(\diamond)}\Bigg)\Bigg]+C
\end{aligned}
\tag{CE Loss}
$$
</div>

**推导。** 该证明遵循与相对熵类似的步骤：

<div class="math-block">
$$
\mathbb{E}_{P^{\star}}\left[\log\frac{dP^{\star}}{dP^{u}}\right]=\mathbb{E}_{P^{v}}\left[\frac{dP^{\star}}{dP^{v}}\log\frac{dP^{\star}}{dP^{u}}\right]=\mathbb{E}_{P^{v}}\left[\frac{dP^{\star}}{dP^{v}}\log\frac{dP^{\star}}{dQ}\frac{dQ}{dP^{u}}\right]=\mathbb{E}_{P^{v}}\left[\underbrace{\frac{dP^{\star}}{dQ}\frac{dQ}{dP^{v}}}_{(\star)}\underbrace{\left(\log\frac{dP^{\star}}{dQ}-\log\frac{dP^{u}}{dQ}\right)}_{(\diamond)}\right]
\tag{3.62}
$$
</div>

应用 Girsanov 定理并把（Optimal Path RND）代入 @@MI285c6469616d6f6e6429@@，我们得到相对熵目标 @@MI5c6d61746863616c7b4c7d5f7b52457d@@ 的积分形式：

<div class="math-block">
$$
\begin{aligned}
&\log\frac{dP^{\star}}{dQ}(X^{v}_{0:T})-\log\frac{dP^{u}}{dQ}(X^{v}_{0:T})\\
&=-V_T(X^{v}_T)+V_0(X^{v}_0)-\int_0^T c(X^{v}_t,t)dt+\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T u(X^{u}_t,t)^{\top}dB^{Q}_t\\
&=\underbrace{\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T u(X^{v}_t,t)^{\top}dB_t-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt+C}_{(\diamond)}
\end{aligned}
\tag{3.63}
$$
</div>

由于分母中 RND 的 Brownian 运动是在参考路径测度 @@MI51@@ 下取的，我们需要将其变换为与生成 @@MI585e7b767d5f7b303a547d@@ 的路径测度相匹配。由（Girsanov's Theorem），代入 @@MI64425e7b517d5f743d64425e7b767d5f742b7628585f742c74296474@@，我们得到：

<div class="math-block">
$$
\begin{aligned}
&-V_T(X^{v}_T)+V_0(X^{v}_0)-\int_0^T c(X^{v}_t,t)dt+\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T u(X^{v}_t,t)^{\top}\left(dB^{v}_t+v(X^{v}_t,t)dt\right)\\
&=\underbrace{\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T(u\cdot v)(X^{v}_t,t)dt-\int_0^T u(X^{v}_t,t)^{\top}dB^{v}_t-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt+C}_{(\diamond)}
\end{aligned}
\tag{3.64}
$$
</div>

其中我们令 @@MI565f5428585e7b767d5f54293d6728585e7b767d5f5429@@，并把 @@MI565f3028585e7b767d5f3029@@ 记为一个常数。对于 @@MI285c7374617229@@，我们可以导出 @@MI51@@ 关于 @@MI505e7b767d@@ 的（Path RND），其中控制漂移之差为 @@MI2d7628585e7b767d5f742c7429@@，再代入（Optimal Path RND）得到：

<div class="math-block">
$$
\begin{aligned}
\frac{dP^{\star}}{dQ}(X^{v}_{0:T})\frac{dQ}{dP^{v}}(X^{v}_{0:T})&=\frac{1}{Z}\exp\left(-V_T(X^{v}_T)+V_0(X^{v}_0)-\int_0^T c(X^{v}_t,t)dt\right)\exp\left(-\frac{1}{2}\int_0^T\|v(X^{v}_t,t)\|^2dt-\int_0^T v(X^{v}_t,t)^{\top}dB^{v}_t\right)\\
&=\underbrace{\frac{1}{Z}\exp\left(-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt-\frac{1}{2}\int_0^T\|v(X^{v}_t,t)\|^2dt-\int_0^T v(X^{v}_t,t)^{\top}dB^{v}_t\right)}_{(\star)}
\end{aligned}
\tag{3.65}
$$
</div>

代入 @@MI285c7374617229@@ 与 @@MI285c6469616d6f6e6429@@ 的展开形式，我们得到：

<div class="math-block">
$$
\mathcal{L}_{CE}(u)=\frac{1}{Z}\mathbb{E}_{X^{v}_{0:T}\sim P^{v}}\left[\underbrace{\exp\left(-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt-\frac{1}{2}\int_0^T\|v(X^{v}_t,t)\|^2dt-\int_0^T v(X^{v}_t,t)^{\top}dB^{v}_t\right)}_{(\star)}\underbrace{\left(\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T(u\cdot v)(X^{v}_t,t)dt-\int_0^T u(X^{v}_t,t)^{\top}dB^{v}_t-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt\right)}_{(\diamond)}\right]+C
\tag{3.66}
$$
</div>

这恢复了我们定义中的（CE Loss）。□

由于路径 @@MI585e7b767d5f7b303a547d@@ 是在固定的受控过程 @@MI505e7b767d@@ 下生成的，而不是在正在被优化的路径测度 @@MI505e7b757d@@ 下生成的，因此它被视为一个 off-policy 目标。这使得目标的计算上可处理性大大提高：梯度 @@MI5c6e61626c615f755c6d61746863616c7b4c7d5f7b43457d287529@@ 不再依赖于 SDE 轨迹，计算目标时也不需要穿越 SDE 求解器求微分，或维护其计算图。通常，off-policy 控制 @@MI76@@ 被定义为被优化控制的不跟踪梯度版本，即 @@MI763a3d5c6f70657261746f726e616d657b73746f70677261647d287529@@，它从受控 SDE 生成路径而不维护生成所用的计算图。我们还注意到，虽然 @@MI5c6d61746863616c7b4c7d5f7b52457d@@ 与 @@MI5c6d61746863616c7b4c7d5f7b43457d@@ 都在 @@MI505e7b757d3d505e7b5c737461727d@@ 处唯一取极小，但 @@MI5c6d61746863616c7b4c7d5f7b43457d@@ 关于 @@MI505e7b757d@@ 是凸的，这带来更有利的优化地形。

**注记 3.16**（交叉熵目标的凸性）交叉熵损失 @@MI5c6d61746863616c7b4c7d5f7b43457d28505e7b757d2c505e7b5c737461727d293d4b4c28505e7b5c737461727d5c7c505e7b757d29@@ 关于受控路径测度 @@MI505e7b757d@@ 是凸的。这源于如下事实：当参考分布 @@MI505e7b5c737461727d@@ 固定时，映射 @@MI505e7b757d5c6d617073746f5c6c6f6720505e7b757d@@ 是凸的。因此，最小化 CE 目标对应于路径测度空间中的一个凸优化问题，其全局极小值在 @@MI505e7b757d3d505e7b5c737461727d@@ 时取得。

既然我们已经定义了对应于路径测度之间 KL 散度的两种目标，接下来我们考虑另一类目标函数，其目标是极小化受控路径测度与最优路径测度之间的方差。为建立基于方差的损失背后的直觉，我们回顾：在受控过程下生成的随机过程 @@MI585e7b757d5f7b303a547d5c73696d20505e7b757d@@ 可以通过 Radon-Nikodym 导数重新加权，使其分布与最优路径测度 @@MI505e7b5c737461727d@@ 相匹配：

<div class="math-block">
$$
\underbrace{P^{\star}(X^{u}_{0:T})}_{\text{optimal measure}}=\underbrace{\frac{dP^{\star}}{dP^{u}}(X^{u}_{0:T})}_{\text{importance weight}}\underbrace{P^{u}(X^{u}_{0:T})}_{\text{paths under }u}
\tag{3.67}
$$
</div>

然而，当 @@MI505e7b757d@@ 远离最优测度 @@MI505e7b5c737461727d@@ 时，重要性权重对不同的路径 @@MI585e7b757d5f7b303a547d@@ 会有显著差异：有些权重极大，另一些则很小。这意味着重要性权重的方差可以作为 @@MI505e7b757d@@ 与 @@MI505e7b5c737461727d@@ 之间相似度的度量。关键在于，方差只有在重要性权重是不依赖于路径 @@MI585e7b757d5f7b303a547d@@ 的常数时才为零。由于 RND 只有在两个测度（在归一化意义下）相等 @@MI505e7b757d3d505e7b5c737461727d@@ 时才是常数，我们有：

<div class="math-block">
$$
\operatorname{Var}_{X^{u}_{0:T}\sim P^{u}}\left(\frac{dP^{\star}}{dP^{u}}(X^{u}_{0:T})\right)=0\ \Longleftrightarrow\ \frac{dP^{\star}}{dP^{u}}(X^{u}_{0:T})=\text{const.}\ \Longleftrightarrow\ P^{u}=P^{\star}
\tag{3.68}
$$
</div>

与交叉熵目标类似，我们希望避免在直接从正在被优化的受控路径测度 @@MI505e7b757d@@ 所生成的路径上取梯度，因此我们定义任意固定的控制 @@MI76@@，并采样路径 @@MI585e7b767d5f7b303a547d5c73696d20505e7b767d@@。利用这些 off-policy 路径，重要性权重仍在 RND 为常数时取得极小。利用这一思想，我们定义方差损失与对数方差损失。

**定义 3.17**（方差与对数方差损失）受控路径测度 @@MI505e7b757d@@ 与最优路径测度 @@MI505e7b5c737461727d@@ 之间的方差损失与对数方差（LV）损失定义为如下 KL 散度：

<div class="math-block">
$$
\mathcal{L}^{P^{v}}_{Var}(P^{u},P^{\star}):=\operatorname{Var}_{P^{v}}\left(\frac{dP^{\star}}{dP^{u}}\right),\qquad \mathcal{L}^{log}_{Var}(P^{u},P^{\star}):=\operatorname{Var}_{P^{v}}\left(\log\frac{dP^{\star}}{dP^{u}}\right)
\tag{3.69}
$$
</div>

令 @@MI7528782c7429@@ 表示待优化的控制，@@MI7628782c7429@@ 表示生成随机路径 @@MI28585e7b767d5f74295f7b745c696e5b302c545d7d@@ 的任意固定控制。则方差损失与对数方差损失具有路径积分形式：

<div class="math-block">
$$
\mathcal{L}^{P^{v}}_{Var}(u):=\frac{1}{Z^{2}}\operatorname{Var}_{P^{v}}\left(e^{F_{u,v}-\Phi(X^{v}_T)}\right),\qquad \mathcal{L}^{log}_{Var}(u):=\operatorname{Var}_{P^{v}}\left(F_{u,v}-\Phi(X^{v}_T)\right)
\tag{Variance Losses}
$$
</div>

其中 @@MI465f7b752c767d@@ 由下式给出：

<div class="math-block">
$$
F_{u,v}=\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T(u\cdot v)(X^{v}_t,t)dt-\int_0^T u(X^{v}_t,t)^{\top}dB_t-\int_0^T c(X^{v}_t,t)dt
\tag{3.70}
$$
</div>

**推导。** 我们可以把方差损失分解如下：

<div class="math-block">
$$
\operatorname{Var}_{P^{v}}\left(\frac{dP^{\star}}{dP^{u}}\right)=\operatorname{Var}_{P^{v}}\left(\frac{dP^{\star}}{dQ}\frac{dQ}{dP^{u}}\right),\qquad \operatorname{Var}_{P^{v}}\left(\log\frac{dP^{\star}}{dP^{u}}\right)=\operatorname{Var}_{P^{v}}\left(\log\frac{dP^{\star}}{dQ}-\log\frac{dP^{u}}{dQ}\right)
\tag{3.71}
$$
</div>

把各项以与 (3.63) 类似的形式展开，其中 @@MI64425e7b517d5f743d64425e7b767d5f742b7628585e7b767d5f742c74296474@@，得到：

<div class="math-block">
$$
\begin{aligned}
\operatorname{Var}_{X^{v}_{0:T}\sim P^{v}}\left(\frac{dP^{\star}}{dP^{u}}(X^{v}_{0:T})\right)&=\operatorname{Var}_{X^{v}_{0:T}\sim P^{v}}\left(\frac{dP^{\star}}{dQ}\frac{dQ}{dP^{u}}(X^{v}_{0:T})\right)\\
&=\frac{1}{Z^{2}}\operatorname{Var}_{X^{v}_{0:T}\sim P^{v}}\Bigg(\exp\Bigg(\underbrace{\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T(u\cdot v)(X^{v}_t,t)dt-\int_0^T u(X^{v}_t,t)^{\top}dB^{v}_t}_{=:F_{u,v}}\\
&\qquad-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt\Bigg)\Bigg)\\
\operatorname{Var}_{X^{v}_{0:T}\sim P^{v}}\left(\log\frac{dP^{\star}}{dP^{u}}(X^{v}_{0:T})\right)&=\operatorname{Var}_{X^{v}_{0:T}\sim P^{v}}\left(\log\frac{dP^{\star}}{dQ}(X^{v}_{0:T})-\log\frac{dP^{u}}{dQ}(X^{v}_{0:T})\right)\\
&=\operatorname{Var}_{X^{v}_{0:T}\sim P^{v}}\Bigg(\underbrace{\frac{1}{2}\int_0^T\|u(X^{v}_t,t)\|^2dt-\int_0^T(u\cdot v)(X^{v}_t,t)dt-\int_0^T u(X^{v}_t,t)^{\top}dB^{v}_t}_{=:F_{u,v}}\\
&\qquad-g(X^{v}_T)-\int_0^T c(X^{v}_t,t)dt+C\Bigg)
\end{aligned}
$$
</div>

于是我们可以定义 @@MI465f7b752c767d3a3d5c667261637b317d7b327d5c696e745f305e545c7c7528585e7b767d5f742c74295c7c5e3264742d5c696e745f305e5428755c63646f7420762928585e7b767d5f742c742964742d5c696e745f305e54207528585e7b767d5f742c74295e7b5c746f707d64425e7b767d5f74@@，并把方差损失改写为：

<div class="math-block">
$$
\mathcal{L}^{P^{v}}_{Var}(u):=\frac{1}{Z^{2}}\operatorname{Var}_{P^{v}}\left(e^{F_{u,v}-\Phi(X^{v}_T)}\right),\qquad \mathcal{L}^{log}_{Var}(u):=\operatorname{Var}_{P^{v}}\left(F_{u,v}-\Phi(X^{v}_T)\right)
\tag{3.72}
$$
</div>

这恢复了我们定义中的（Variance Losses）。□

把（CE Loss）与（Variance Losses）作对比，可以观察到二者都从任意固定路径测度 @@MI505e7b767d@@（控制为 @@MI76@@）采样路径。然而，（CE Loss）不随 @@MI76@@ 的不同选择而改变，因为以 RND @@MI64505e7b5c737461727d2f64505e7b767d@@ 缩放时，对 @@MI505e7b767d@@ 的依赖被抵消掉了。相比之下，基于方差的目标会随 @@MI76@@ 的不同定义而变化，因为计算方差所依据的分布 @@MI505e7b767d@@ 随 @@MI76@@ 而变。

**注记 3.18**（方差损失依赖采样分布）（Variance Losses）中基于方差的目标依赖于采样 @@MI585e7b767d5f7b303a547d5c73696d20505e7b767d@@ 所用的 @@MI76@@ 的定义。然而，下式成立：方差恰好在受控测度 @@MI505e7b757d@@ 与最优测度 @@MI505e7b5c737461727d@@ 一致时取得极小：

<div class="math-block">
$$
\forall u\in\mathcal{U},\qquad \mathcal{L}^{P^{v}}_{Var}(u)=0\iff u=u^{\star}\qquad\text{and}\qquad \mathcal{L}^{log}_{Var}(u)=0\iff u=u^{\star}
\tag{3.73}
$$
</div>

这一点很容易理解：最优路径测度与它自身之间的 RND 必然等于 1，即 @@MI64505e7b5c737461727d2f64505e7b5c737461727d5c65717569762031@@，无论在哪条路径上计算都是如此，而常数的方差为零。

我们已经引入了 SOC 目标的三种变体，它们都从路径测度之间的 RND 导出。关键洞见在于，这三种目标都可以从由可处理的 SDE 生成的路径中估计出来，从而使最优桥动力学的实际学习成为可能。尽管这些目标在采样分布、训练稳定性与收敛保证上各不相同，但它们在受控动力学恢复出最优桥 @@MI505e7b757d3d505e7b5c737461727d@@ 时都取得极小。

### 3.4 第 3 章结束语

在本节中，我们引入了随机最优控制（SOC）问题：它定义了一个路径空间上的变分目标，最小化由受控 SDE 产生的运行代价与终端代价函数。借助动态规划理论，我们引入了价值函数 @@MI565f74@@，它求解 Hamilton-Jacobi-Bellman 方程（与第 2.7 节定义的 Lagrangian @@MI5c7073695f74@@ 类似），并把价值函数与最优控制漂移 @@MI755e7b5c737461727d@@、以及最优路径测度的 Radon-Nikodym 导数联系起来。

一个关键观察是：SOC 目标中的二次型控制代价等价于推论 2.21 中受控 Itô 过程与参考 Itô 过程之间的 KL 散度。这一联系使我们能够把动态 Schrödinger 桥问题改写为一个 SOC 目标，其中终端代价写成包含后向 Schrödinger 势 @@MI5c6861745c7661727068695f54@@ 与终端边缘约束 @@MI5c70695f54@@ 的对数比。这一改写避免了对 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间显式耦合的需要；并且我们证明了，后向势 @@MI5c6861745c7661727068695f54@@ 有效地吸收了经典 SOC 表述中出现的对初始值 @@MI565f3028585f3029@@ 的依赖，从而使该框架适用于任意的初始分布与参考动力学。

基于这一表述，我们引入了若干可处理的训练目标，它们都只在最优控制漂移 @@MI755e7b5c737461727d@@ 及其对应的路径测度 @@MI505e7b5c737461727d@@ 处唯一取得极小。推导这些目标的一个关键步骤是利用 Girsanov 定理，把受控路径测度与参考路径测度之间的 Radon–Nikodym 导数直接用控制漂移表达出来，从而得到闭式表达式，并提供一种利用受控 SDE 模拟的轨迹来评估与优化路径空间散度的实用方法。

既然我们已经探讨了 SB 问题的若干互补表述——从静态表述到与 SOC 相联系的动态表述——接下来我们转向 Schrödinger 桥的实际构造。虽然第 3.3 节引入的 SOC 目标已经初步展示了这类优化可以如何进行，下一节将给出在实践中构造随机桥与 Schrödinger 桥的若干具体算法与计算策略。

## 第 4 章 构造 Schrödinger 桥

Schrödinger 桥问题给出了两个边缘分布之间最优随机输运的变分刻画，但仅凭这一提法，并不能立刻看出这类桥在实践中如何构造。本节从抽象的提法出发，探讨若干互补的机制，用于在给定的端点分布之间构造随机桥。

我们首先把 Schrödinger 桥解释为条件桥的混合（第 4.1 节），这给出一种直观的逐路径构造。接着研究时间反演（第 4.2 节）以及由此得到的前向–后向 SDE 表示（第 4.3 节），揭示漂移修正如何由演化中分布的 score 产生。然后介绍 Doob h-变换（第 4.4 节）这种用于施加端点约束的测度变换构造，并给出基于 Markov 投影与 reciprocal 投影的解释（第 4.5 节）——把它们看作路径空间中熵最小的投影。最后，把这些思想与随机插值框架（第 4.6 节）联系起来，后者为现代生成建模中使用的桥提供了实用的参数化方式。

本节从头到尾都会轻微滥用记号：把路径测度下从时刻 @@MI74@@ 的 @@MI585f74@@ 到更晚时刻 @@MI5c7461755c67652074@@ 的 @@MI585f5c746175@@ 的转移密度记为 @@MI505f7b5c7461755c6d696420747d28785f5c7461755c6d696420785f7429@@，或等价地记为 @@MI505f7b5c7461755c6d696420747d28585f5c7461753d785f5c7461755c6d696420585f743d785f7429@@。例如，参考测度 @@MI51@@ 下从时刻 @@MI74@@ 的 @@MI78@@ 到时刻 @@MI54@@ 的 @@MI785f54@@ 的转移密度记为 @@MI515f7b545c6d696420747d28785f545c6d69642078293d5128585f543d785f545c6d696420585f743d7829@@。

### 4.1 条件桥的混合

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

### 4.2 时间反演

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

### 4.3 前向–后向随机微分方程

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

### 4.4 Doob h-变换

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

### 4.5 Markov 投影与 reciprocal 投影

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

### 4.6 从随机插值到 Schrödinger 桥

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

### 4.7 第 4 章结语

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

## 第 5 章 Schrödinger 桥问题的变体

在之前的各节中，我们已经建立了经典静态与动态 Schrödinger 桥问题的基础理论和直觉，并展示了如何用各种技术从第一性原理出发推导随机桥。现在，我们可以来描述与新型生成式建模技术一同出现的各种 SB 问题变体——它们各自针对不同的设定与任务。

具体地，我们依次分析高斯 SB 问题（第 5.1 节）、广义 SB 问题（第 5.2 节）、多边缘 SB 问题（第 5.3 节）、非平衡 SB 问题（第 5.4 节）、分支 SB 问题（第 5.5 节），以及最后的分数 SB 问题（第 5.6 节）。对每一种问题变体，我们都会给出问题的直觉与形式化定义、必要的理论背景，以及有助于理解该问题及其最优解的相关证明与推导。

### 5.1 高斯 Schrödinger 桥问题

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

### 5.2 广义 Schrödinger 桥问题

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

### 5.3 多边缘 Schrödinger 桥问题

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

### 5.4 非平衡 Schrödinger 桥问题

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

### 5.5 分支 Schrödinger 桥问题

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

### 5.6 分数 Schrödinger 桥问题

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

### 5.7 第 5 节结语

在本节中，我们扩展了动态 Schrödinger 桥问题的理论，使其覆盖更广泛的约束与问题设定。我们从高斯 SB 问题出发，证明它存在闭式解，且该解属于高斯 Markov 过程类。随后我们引入了广义 SB 问题，它把经典表述扩展到带平均场相互作用的系统——其中单个粒子的动力学依赖演化中的总体分布。

接下来，我们探讨了在更复杂设定下出现的 SB 框架的若干重要扩展，包括：多边缘 SB 问题，它纳入多个中间边缘约束；非平衡 SB 问题，它允许沿传输轨迹创生或销毁质量；以及分支 SB 问题，它刻画随机轨迹分叉流向多个终端模态的情形。最后，我们考虑了由分数 Brownian 运动驱动的另一类随机过程，由此得到分数 SB 问题的表述。

这些扩展展现了 Schrödinger 桥框架在描述各类复杂随机系统时所具有的巨大灵活性。在介绍了 SB 问题静态表述与动态表述的理论基础、以及它们向多样约束与动力学的扩展之后，我们现在已经准备好深入现代生成建模框架——这些框架利用 Schrödinger 桥理论为高维数据构造可扩展的算法。

## 第 6 章 用 Schrödinger 桥做生成式建模

本节我们建立 Schrödinger 桥理论与现代生成建模框架之间的联系，说明生成建模可以被表述为这样一个问题：学习受控的随机动力学，使其在初始分布与目标分布之间插值，同时最小化相对于参考过程的相对熵。

我们首先简要介绍基于 score 的生成建模（第 6.1 节），重点是以前向与反向时间随机过程给出的表述。随后，我们通过在耦合的前向–后向 SDE 上最大化似然来联合学习前向与反向控制漂移，以此扩展这一视角（第 6.2 节）。作为另一种范式，我们介绍扩散 Schrödinger 桥匹配（diffusion Schrödinger bridge matching），它借助参数化漂移、通过路径空间中的 reciprocal 投影与 Markov 投影来构造生成模型（第 6.3 节）。最后，我们给出两种以 simulation-free 方式学习 Schrödinger 桥的方法：score and flow matching（第 6.4 节）与 adjoint matching（第 6.5 节）。

本节通篇展示 Schrödinger 桥如何提供一个统一的框架，把基于似然的训练、路径空间 KL 最小化以及 score and flow matching 框架纳入同一个自洽的理论。

### 6.1 基于 score 的生成建模入门

由第 4.2 节可知，Schrödinger 桥是扩散模型的推广，其中先验分布是简单的高斯先验。回忆具有 variance-exploding 漂移的前向 SDE 所对应的后向 SDE（时间反演公式）：

<div class="math-block">
$$
dX_t = f(X_t, t)\,dt + \sigma_t\,dB_t, \qquad X_0 \sim \pi_0 := p_{\text{data}}
\tag{6.1}
$$
</div>

<div class="math-block">
$$
d\tilde X_s = \Big[-f(\tilde X_s, T-s) + \sigma_{T-s}^2 \nabla\log\tilde p_s(\tilde X_s)\Big]ds + \sigma_{T-s}\,d\tilde B_s, \qquad \tilde X_0 \sim \pi_T := p_{\text{prior}}
\tag{6.2}
$$
</div>

其中 @@MI5c74696c646520705f73287829@@ 是扩散 SDE 在时刻 @@MI73@@ 生成的密度，@@MI5c6e61626c615c6c6f675c74696c646520705f73287829@@ 是一个梯度漂移：给定时刻 @@MI73@@ 的含噪数据分布，它把密度推向似然较高的区域。这一过程引导扩散过程采样到真实数据分布 @@MI5c74696c646520705f54287829203d20705f30287829@@。表达式 @@MI5c6e61626c615c6c6f675c74696c646520705f73287829@@ 称为 score 函数。

基于 score 的生成建模旨在训练一个从数据分布 @@MI5c70695f30203a3d20705f7b5c746578747b646174617d7d@@ 采样的生成模型：它用参数为 @@MI5c7468657461@@ 的神经网络来参数化 score 函数，该网络称为基于 score 的模型 @@MI735f5c746865746128782c7329205c617070726f78205c6e61626c615c6c6f675c74696c646520705f73287829@@，它在状态空间 @@MI785c696e5c6d617468626220525e64@@ 与时间坐标 @@MI735c696e5b302c545d@@ 上估计 score 函数。

给定基于 score 的模型 @@MI735f5c746865746128782c7329@@，我们可以定义估计的后向 SDE：

<div class="math-block">
$$
d\tilde X_s = \Big[-f(\tilde X_s, T-s) + \sigma_{T-s}^2 s_\theta(\tilde X_s, s)\Big]ds + \sigma_{T-s}\,d\tilde B_s, \qquad \tilde X_0 \sim p_{\text{prior}}
\tag{6.3}
$$
</div>

通过 SDE (6.3) 在 @@MI735c696e5b302c545d@@ 上模拟大量 @@MI5c74696c646520585f305c73696d20705f7b5c746578747b7072696f727d7d@@ 所生成的干净样本，其分布逼近数据分布 @@MI705f7b5c746578747b646174617d7d@@。

当基于 score 的模型与真实 score 函数匹配时恰好被极小化的一个简单目标，是 score matching 损失 @@MI5c6d61746863616c204c5f7b534d7d@@（Hyvärinen et al., 2005; Song et al., 2021），它定义为在时间上积分的加权平方差：

<div class="math-block">
$$
\mathcal L_{SM}(\theta) := \frac12\int_0^T \mathbb E_{\tilde p_s}\Big[\lambda(t)\big\|\nabla\log\tilde p_s(x) - s_\theta(x,s)\big\|^2\Big]ds
\qquad\text{(Score Matching Loss)}
$$
</div>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_14.webp" alt="图 14" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 14</span>基于 score 的生成模型。基于 score 的生成模型学习一个扩散过程的 score 函数 @@MI5c6e61626c615c6c6f6720705f74287829@@，该扩散过程通过前向 SDE 用噪声逐步扰动数据。神经网络 @@MI735f5c746865746128782c7429@@ 用 score matching 损失训练，以逼近这一时变的 score。学成之后，反向时间 SDE 利用估计出的 score 迭代地为样本去噪，把噪声转化为数据。</figcaption>
</figure>

为使该目标可处理，我们需要 @@MI5c6e61626c615c6c6f675c74696c646520705f73287829@@ 的闭式表达。对于干净数据分布的生成建模，前向随机过程（即噪声注入过程）可以借助条件分布 @@MI705f74285c74696c646520785f74205c6d696420785f3029203a3d205c6d61746863616c204e285c74696c646520785f743b20785f302c205c7369676d615f745e3220495f6429@@ 来定义，其中 @@MI785f305c73696d20705f7b5c746578747b646174617d7d@@；当 @@MI743e73@@ 时 @@MI5c7369676d615f743e5c7369676d615f73@@，该过程以越来越大的方差逐步平滑数据分布（Song et al., 2019）。由此得到可处理的 score 函数：

<div class="math-block">
$$
\begin{aligned}
\nabla\log q_t(\tilde x_t \mid x_0) &= \nabla\log\Big[\frac{1}{\sqrt{2\pi\sigma_t^2}}\exp\Big(-\frac{\|\tilde x_t - x_0\|^2}{2\sigma_t^2}\Big)\Big]\\
&= \nabla\Big(-\frac{\|\tilde x_t - x_0\|^2}{2\sigma_t^2} + C\Big) = \frac{x_0 - \tilde x_t}{\sigma_t^2}
\end{aligned}
\tag{6.4}
$$
</div>

它可以配合如下 score matching 目标进行优化：

<div class="math-block">
$$
\mathcal L_{SM}(\theta) := \frac12\int_0^T \mathbb E_{p_t(\tilde x_t\mid x_0),\,p_{\text{data}}(x_0)}\Big[\Big\|\frac{x_0-\tilde x_t}{\sigma_t^2} - s_\theta(x,t)\Big\|^2\Big]dt
\tag{6.5}
$$
</div>

虽然 score matching 通过估计 score 函数提供了一种 simulation-free 地学习反向时间漂移的方式，它的前提假设是：生成过程具有简单的先验分布（通常是像 (6.4) 中那样的标准高斯），且前向扩散动力学被选为线性的（如 (6.5) 所示），从而无需模拟即可解析处理。这一设计约束把可允许的动力学类别限制为简单参考过程的扰动，只能在噪声与数据之间进行变换。为了把这一思想推广到在结构化分布之间建模输运（此时前向控制漂移未知），我们为刻画 Schrödinger 桥的前向–后向 SDE 引入一个基于似然的训练框架。

### 6.2 前向–后向 SDE 的似然训练

**前置**：第 4.3 节

正如在基于 score 的生成建模中，似然训练为估计 score 函数提供了一个有理论依据的训练目标，我们也可以为第 4.3 节定义的前向–后向随机微分方程（SDE）的 log-likelihood 导出一个下界，从而得到一个可处理的训练目标，其目的在于最大化该下界（Chen et al., 2021）。由于第 4.3 节中 @@MI595f74203d205c6c6f675c7661727068695f7428585f7429@@ 与 @@MI5c68617420595f74203d205c6c6f675c6861745c7661727068695f7428585f7429@@ 的定义共同决定了 SB 解的 log 密度 @@MI595f74202b205c68617420595f74203d205c6c6f6720705e5c737461725f7428585f7429@@，我们可以把给定数据点 @@MI585f30203d20785f30@@ 时 @@MI595f30202b205c68617420595f30203d205c6c6f6720705e5c737461725f3028585f3029@@ 的估计值写成 FBSDE 之下的似然：

<div class="math-block">
$$
\log p^\star_0(x_0) = \mathbb E\big[\log p^\star_0(X_0)\,\big|\,X_0 = x_0\big] = \mathbb E\big[Y_0 + \hat Y_0\,\big|\,X_0 = x_0\big]
\tag{6.6}
$$
</div>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_15.webp" alt="图 15" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 15</span>前向与后向 Schrödinger 势的似然训练。Schrödinger 桥可以通过参数化前向与后向势的 log 梯度 @@MI5a5e5c74686574615f74203d205c6e61626c615c6c6f675c7661727068695f7428585f7429@@ 与 @@MI5c686174205a5e5c7068695f74203d205c6e61626c615c6c6f675c6861745c7661727068695f7428585f7429@@ 来学习，它们定义了端点分布之间的前向与反向 SDE。@@MI5c7468657461@@ 与 @@MI5c706869@@ 通过最大化路径似然来训练，具体是借助前向与反向目标函数——每个目标都在相应受控 SDE 生成的轨迹上评估。两个似然损失合在一起，耦合了前向与反向动力学，使模型能够学到边缘分布之间一致的 Schrödinger 桥。</figcaption>
</figure>

首先，我们回忆定义非线性 SB 问题解的三条耦合 FBSDE：

<div class="math-block">
$$
\begin{cases}
dX_t = \big(f(X_t,t) + \sigma_t Z_t\big)\,dt + \sigma_t\,dB_t,\\[2pt]
dY_t = \frac12\|Z_t\|^2 dt + Z_t^\top dB_t,\\[2pt]
d\hat Y_t = \big(\nabla\cdot(\sigma_t\hat Z_t - f) + \frac12\|\hat Z_t\|^2 + \sigma_t^2 Z_t^\top \hat Z_t\big)dt + \hat Z_t^\top dB_t
\end{cases}
\tag{6.7}
$$
</div>

由于 @@MI595f74@@ 与 @@MI5c68617420595f74@@ 按照带边界约束 @@MI595f54202b205c68617420595f54203d205c6c6f675c70695f5428585f5429@@ 的后向 SDE 演化，我们可以通过 (4.50) 中定义的 SDE 把终端条件反向积分，将 @@MI595f30@@ 与 @@MI5c68617420595f30@@ 写成：

<div class="math-block">
$$
Y_T - Y_0 = \int_0^T \frac12\|Z_t\|^2 dt + \int_0^T Z_t^\top dB_t
\tag{6.8}
$$
</div>

<div class="math-block">
$$
\hat Y_T - \hat Y_0 = \int_0^T\Big[\nabla\cdot(\sigma_t\hat Z_t - f) + \frac12\|\hat Z_t\|^2 + \sigma_t^2 Z_t^\top\hat Z_t\Big]dt + \int_0^T \hat Z_t^\top dB_t
\tag{6.9}
$$
</div>

整理得到：

<div class="math-block">
$$
Y_0 = Y_T - \int_0^T\frac12\|Z_t\|^2 dt - \int_0^T Z_t^\top dB_t
\tag{6.10}
$$
</div>

<div class="math-block">
$$
\hat Y_0 = \hat Y_T - \int_0^T\Big[\nabla\cdot(\sigma_t\hat Z_t - f) + \frac12\|\hat Z_t\|^2 + \sigma_t^2 Z_t^\top\hat Z_t\Big]dt - \int_0^T \hat Z_t^\top dB_t
\tag{6.11}
$$
</div>

把它代入 log-likelihood，得到：

<div class="math-block">
$$
\begin{aligned}
\log p^\star_t(x_0) = \mathbb E\big[Y_0 + \hat Y_0\,\big|\,X_0 = x_0\big] = \mathbb E\Big[&Y_T - \int_0^T\frac12\|Z_t\|^2 dt - \int_0^T Z_t^\top dB_t\\
&+ \hat Y_T - \int_0^T\Big[\nabla\cdot(\sigma_t\hat Z_t - f) + \frac12\|\hat Z_t\|^2 + \sigma_t^2 Z_t^\top\hat Z_t\Big]dt - \int_0^T \hat Z_t^\top dB_t\,\Big|\,X_0 = x_0\Big]
\end{aligned}
\tag{6.12}
$$
</div>

合并同类项，得到：
<div class="math-block">
$$
\begin{aligned}
\log p^\star(x_0, 0) &= \mathbb E\big[Y_T + \hat Y_T\,\big|\,X_0 = x_0\big]\\
&\quad - \int_0^T\mathbb E\Big[\frac12\|Z_t\|^2 + \nabla\cdot(\sigma_t\hat Z_t - f) + \frac12\|\hat Z_t\|^2 + \sigma_t^2 Z_t^\top\hat Z_t\,\Big|\,X_0 = x_0\Big]dt\\
&\quad - \underbrace{\mathbb E\Big[\int_0^T Z_t^\top dB_t + \int_0^T\hat Z_t^\top dB_t\,\Big|\,X_0 = x_0\Big]}_{=\,0\ \text{(Itô integral has zero-expectation)}}
\end{aligned}
\tag{6.13}
$$
</div>

由于 Itô 积分具有零期望，且 @@MI595f54202b205c68617420595f54203d205c6c6f6720705f5428585f5429@@，我们只剩下：

<div class="math-block">
$$
\log p^\star_0(x_0) = \underbrace{\mathbb E\big[\log p^\star(X_T)\big]}_{(i)} - \int_0^T\mathbb E\Big[\underbrace{\frac12\|Z_t\|^2}_{(ii)} + \underbrace{\frac12\|\hat Z_t\|^2}_{(iii)} + \underbrace{\nabla\cdot(\sigma_t\hat Z_t - f)}_{(iv)} + \underbrace{\sigma_t^2 Z_t^\top\hat Z_t}_{(v)}\Big]dt
\tag{6.14}
$$
</div>

这正是我们想要最大化的数据点 log-likelihood。每一项可作如下解释：

(i) 终端分布匹配奖赏：最大化它时，前向桥在时刻 @@MI54@@ 生成的分布与 @@MI705f54@@ 匹配。

(ii) 通过前向势漂移 @@MI5a5f74203d205c7369676d615f745c6e61626c615c6c6f675c7661727068695f7428585f7429@@ 引导样本的能量代价；当 log-likelihood 被最大化时它被最小化。

(iii) 通过后向势漂移 @@MI5c686174205a5f74203d205c7369676d615f745c6e61626c615c6c6f675c6861745c7661727068695f7428585f7429@@ 引导样本的能量代价；当 log-likelihood 被最大化时它被最小化。

(iv) 这一散度项保证漂移与时变密度 @@MI705e5c737461725f7428585f7429@@ 一致。利用恒等式 @@MI5c6e61626c615c63646f7428757629203d20285c6e61626c612075295c63646f742076202b20755c6e61626c615c63646f742076@@，改写为 @@MI755c6e61626c615c63646f742076203d205c6e61626c615c63646f7428757629202d20285c6e61626c612075295c63646f742076@@，展开散度项 @@MI5c6e61626c615c63646f74285c7369676d615f745c686174205a5f7429@@，即可看到这一点：

<div class="math-block">
$$
\begin{aligned}
\mathbb E_{p^\star_t}\big[\nabla\cdot(\sigma_t\hat Z_t)\big] &= \int_{\mathbb R^d}\big(\sigma_t\nabla\cdot\hat Z_t\big)p^\star_t\,dX_t = \underbrace{\int_{\mathbb R^d}\nabla\cdot(\sigma_t p^\star_t\hat Z_t)\,dX_t}_{=\,0} - \int_{\mathbb R^d}\hat Z_t\cdot\nabla p^\star_t\,dX_t\\
&= -\int_{\mathbb R^d}\hat Z_t\cdot\nabla p^\star_t\,dX_t
\end{aligned}
\tag{6.15}
$$
</div>

(v) 前向–后向势的一致性。我们希望两个漂移生成的桥恰好对称相反；当两个向量完全相反时点积取最小值 @@MI2d31@@，因此当 log-likelihood 被最大化时该项被最小化。

由于基于 SB 势的 @@MI5a5f74@@ 与 @@MI5c686174205a5f74@@ 决定了前向与反向的最优漂移，我们可以用神经网络 @@MI5a5e5c74686574615f745c617070726f78205a5f74@@ 与 @@MI5c686174205a5e5c7068695f745c617070726f785c686174205a5f74@@（参数分别为 @@MI5c7468657461@@ 与 @@MI5c706869@@）对它们做参数化，从而训练一个生成式 SB 模型。用 (6.14) 定义 SB 损失，便得到一个有理论依据的最大化目标，它为真实 log-likelihood 提供下界，即 @@MI5c6c6f6720705e5c737461725f3028785f30295c205c67655c205c6d61746863616c204c5f7b53427d@@，其中

<div class="math-block">
$$
\mathcal L_{SB}(\theta,\phi) = \mathbb E\big[\log p^\star_T(X_T)\big] - \int_0^T\mathbb E\Big[\frac12\|Z^\theta_t\|^2 + \frac12\|\hat Z^\phi_t\|^2 + \nabla\cdot(\sigma_t\hat Z^\phi_t - f) + \sigma_t^2 Z^{\theta\top}_t\hat Z^\phi_t\Big]dt
\tag{6.16}
$$
</div>

用该目标联合训练 @@MI5a5e5c74686574615f74@@ 与 @@MI5c686174205a5e5c7068695f74@@ 的做法是：(i) 用 @@MI5a5e5c74686574615f74@@ 与 @@MI5c686174205a5e5c7068695f74@@ 模拟 SDE 的前向轨迹 @@MI585f7b303a547d@@；(ii) 用 (6.16) 计算最大似然目标 @@MI5c6d61746863616c204c5f7b53427d@@；(iii) 对每个时间步，关于 @@MI5c7468657461@@ 与 @@MI5c706869@@ 穿过 SDE 求解器反向传播，这需要保留 SDE 的完整计算图。

虽然这一训练方案对低维数据可行，但对图像这类高维数据在计算上不可行。为克服这一点，我们可以把 SDE 轨迹以静态状态序列 @@MI585f74@@ 的形式存入 replay buffer，同时丢弃包含梯度路径的计算图。关键在于，这打破了轨迹对当前模型参数的依赖，却让我们能在多次梯度更新中复用同一批 SDE。若用 @@MI5c6e61626c615f5c74686574615c6d61746863616c204c5f7b53427d@@ 更新其中一个模型（例如 @@MI5a5e5c74686574615f74@@），SDE 的 @@MI585f74@@ 就会改变；因此若用原始 SDE 同时更新 @@MI5c686174205a5e5c7068695f74@@，就会破坏优化问题的对称性。

相反，我们可以利用 Schrödinger 桥的对称性质：

(i) 给定真实的 forward potential drift @@MI5a5f74203d205c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@，最优的 backward potential drift @@MI5c686174205a5e5c7068695f74@@ 可通过匹配前向轨迹来学习。

(ii) 给定真实的 backward potential drift @@MI5c686174205a5f74203d205c7369676d615f745c6e61626c615c6c6f675c6861745c7661727068695f74@@，最优的 forward potential drift @@MI5a5e5c74686574615f74@@ 可通过匹配反向轨迹来学习。

为在冻结前向模型 @@MI5a5e7b5c6261725c74686574617d5f74@@（其中 @@MI5c6261725c7468657461203a3d205c6f70657261746f726e616d657b73746f70677261647d285c746865746129@@）生成的轨迹上训练后向势漂移，我们可以使用 (6.16) 定义的同一个最大似然目标，但去掉所有不依赖 @@MI5c706869@@ 的项：

<div class="math-block">
$$
\tilde{\mathcal L}_{SB}(\phi) = -\int_0^T\mathbb E_{X_{0:T}\sim P^{\bar\theta}}\Big[\frac12\|\hat Z^\phi_t\|^2 + \nabla\cdot(\sigma_t\hat Z^\phi_t - f) + \sigma_t^2 Z^{\theta\top}_t\hat Z^\phi_t\Big]dt
\tag{6.17}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\qquad P^{\bar\theta}:\ dX_t = \big(f + \sigma_t^2\nabla\log\varphi_t(X_t)\big)dt + \sigma_t\,dB_t,\qquad X_0\sim\pi_0
\tag{6.18}
$$
</div>

鉴于 SB 在两个方向上是对称的，当轨迹由冻结的后向模型 @@MI5c686174205a5e7b5c6261725c7068697d5f74@@（其中 @@MI5c6261725c706869203a3d205c6f70657261746f726e616d657b73746f70677261647d285c70686929@@）生成时，训练前向势漂移的目标与 (6.17) 相同，只需交换 @@MI5a5e5c74686574615f74@@ 与 @@MI5c686174205a5e5c7068695f74@@：
<div class="math-block">
$$
\tilde{\mathcal L}_{SB}(\theta) = -\int_0^T\mathbb E_{X_{0:T}\sim P^{\bar\phi}}\Big[\frac12\|Z^\theta_t\|^2 + \nabla\cdot(\sigma_t Z^\theta_t - f) + \sigma_t^2 \hat Z^{\phi\top}_t Z^\theta_t\Big]dt
\tag{6.19}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\qquad P^{\bar\phi}:\ dX_t = \big(f - \sigma_t^2\nabla\log\hat\varphi_t(X_t)\big)dt + \sigma_t\,dB_t,\qquad X_T\sim\pi_T
\tag{6.20}
$$
</div>

**推导梗概**。该对称目标可按如下方式导出：定义反向时间坐标 @@MI73203a3d20542d74@@，并把先验非线性过程定义为前向先验动力学的反向类比，其 SDE 为 @@MI64585f73203d202d6628585f732c73296473202b205c7369676d615f742064425f73@@。然后以负漂移 @@MI2d66@@ 重新定义 Hopf–Cole 线性 PDE 约束与前向–后向 SDE，并仿照从 (6.8) 到 (6.14) 的类似推导，对来自先验分布（或 @@MI5c70695f54@@）的样本 @@MI785f54@@ 写出 log-likelihood @@MI5c6c6f6720705e5c737461725f3028785f5429203d205c6d617468626220455b595f30202b205c68617420595f305c6d696420585f54203d20785f545d@@。@@MI5c737175617265@@

本节表明，由 Schrödinger 势定义的最优前向与反向控制漂移，可以通过最大化“重构两端边缘约束的 log-likelihood”的下界来学习。这些目标导向一个对称的交替优化过程，其结构与第 1.5 节 Sinkhorn 算法的结构相呼应。接下来我们转向另一种视角：把这一优化过程看作执行迭代的 Markovian 投影与 reciprocal 投影，而非最大化似然。

### 6.3 扩散 Schrödinger 桥匹配

**前置**：第 4.5 节

在第 4.5 节 Iterative Markovian Fitting（IMF）过程的基础上，我们现来描述 Diffusion Schrödinger Bridge Matching（DSBM）算法（Shi et al., 2023）。该算法统一了 denoising diffusion（Ho et al., 2020; Song et al., 2020b）与 flow matching（Lipman et al., 2022）的思想：它参数化一个 Markov 漂移，使其经 Markovian 投影与 reciprocal 投影后与 Schrödinger 桥漂移相匹配，从而求解任意边缘分布下的 SB 问题。

尽管 IMF 过程为在路径空间中通过交替 KL 投影来构造 Schrödinger 桥提供了有理论依据的步骤，其表述仍然是抽象的、无穷维的。为了让这些思想在高维设定下计算可行，我们可以利用 Markovian 投影的显式 SDE 表示：
<div class="math-block">
$$
dX_t = \Big(f(X_t,t) + \sigma_t^2\,\mathbb E_{\Pi_{T\mid t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\,\big|\,X_t\big]\Big)dt + \sigma_t\,dB_t
\qquad\text{(Forward Markovian Projection SDE)}
$$
</div>

并用 @@MI755f5c746865746128782c7429@@ 参数化前向时间的 Markov 控制漂移 @@MI5c7369676d615f745c2c5c6d617468626220455f7b5c50695f7b545c6d696420747d7d5b5c6e61626c615c6c6f6720515f7b545c6d696420747d28585f545c6d696420585f74295c6d696420585f745d@@，使其通过一系列 IMF 迭代收敛到最优漂移 @@MI755e5c73746172@@。

尽管理论上 Markovian 投影保持桥测度 @@MI4d5e5c737461725f74203d205c50695f74@@（命题 4.10），但实践中只参数化前向时间 SDE 会带来误差：由（Forward Markovian Projection SDE）模拟得到的终端边缘 @@MI705f54@@ 未必精确匹配真实的边缘约束 @@MI5c70695f54@@。因此，为避免 IMF 序列中的误差累积，我们同时参数化反向时间的 Markovian 投影，其定义如下。

**命题 6.1**（前向与反向时间 Markovian 投影（Shi et al. (2023) 中的命题 9））。设 @@MI5c5069203d205c50695f7b302c547d515f7b5c63646f745c6d696420302c547d@@ 是如下 SDE 生成的参考测度 @@MI51@@ 的 reciprocal class 中的一个桥混合，即 @@MI5c50695c696e5c6d61746863616c2052285129@@，其中 @@MI64585f74203d206628585f742c74296474202b205c7369676d615f742064425f74@@。则 Markovian 投影 @@MI4d203a3d205c6f70657261746f726e616d657b70726f6a7d5f4d285c506929@@ 可同时写成如下前向与反向时间的 SDE：

<div class="math-block">
$$
dX_t = \Big(f(X_t,t) + \sigma_t^2\,\mathbb E_{\Pi_{T\mid t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\,\big|\,X_t\big]\Big)dt + \sigma_t\,dB_t
\tag{6.21}
$$
</div>

<div class="math-block">
$$
d\tilde X_s = \Big(-f(\tilde X_s, T-s) + \sigma_{T-s}^2\,\mathbb E_{\Pi_{0\mid T-s}}\big[\nabla\log Q_{T-s\mid 0}(\tilde X_s\mid \tilde X_T)\,\big|\,\tilde X_s\big]\Big)dt + \sigma_{T-s}\,d\tilde B_s
\tag{6.22}
$$
</div>

初值分别为 @@MI585f305c73696d5c50695f30@@ 与 @@MI5c74696c646520585f305c73696d5c50695f54@@。

**证明**。本命题的证明直接来自 (4.10) 中 Markovian 投影的定义，并应用第 4.2 节描述的（时间反演公式）。@@MI5c737175617265@@

用漂移 @@MI755f5c746865746128782c7429@@ 参数化前向时间的 Markovian 投影、用漂移 @@MI755f5c70686928782c7429@@ 参数化反向时间的 Markovian 投影，我们将 Diffusion Schrödinger Bridge Matching（DSBM）算法（Shi et al., 2023）概述如下。

**算法 6.3**（Diffusion Schrödinger Bridge Matching）。DSBM 生成一列 Markov 投影 @@MI284d5f6e295f7b6e5c696e5c6d6174686262204e7d@@ 与 reciprocal 投影 @@MI285c50695f6e295f7b6e5c696e5c6d6174686262204e7d@@，从 @@MI5c50695f30203a3d205c70695f7b302c547d515f7b5c63646f745c6d696420302c547d@@ 初始化，交替执行以下步骤：

(1a) 更新参数化漂移 @@MI755f5c7468657461@@ 以最小化 @@MI5c6d61746863616c204c5f7b4453424d7d285c746865746129203a3d204b4c285c50695f7b326e7d5c7c4d5f5c746865746129@@，求解前向时间的 Markovian 投影 @@MI4d5f7b326e2b317d203a3d205c6f70657261746f726e616d657b70726f6a7d5f4d285c50695f7b326e7d29@@。

(1b) 定义 reciprocal 投影 @@MI5c50695f7b326e2b317d203a3d204d5f7b326e2b317d515f7b5c63646f745c6d696420302c547d@@。

(2a) 更新参数化漂移 @@MI755f5c706869@@ 以最小化 @@MI5c6d61746863616c204c5f7b4453424d7d285c70686929203a3d204b4c285c50695f7b326e2b317d5c7c4d5f5c70686929@@，求解反向时间的 Markovian 投影 @@MI4d5f7b326e2b327d203a3d205c6f70657261746f726e616d657b70726f6a7d5f4d285c50695f7b326e2b317d29@@。

(2b) 定义 reciprocal 投影 @@MI5c50695f7b326e2b327d203a3d204d5f7b326e2b327d515f7b5c63646f745c6d696420302c547d@@。

为在步骤 (1a) 与 (2a) 中学习前向与反向时间的 Markovian 投影，我们可以极小化由 KL 散度定义的损失函数（其推导见第 2.6 节）：

<div class="math-block">
$$
\mathcal L_{DSBM}(\theta) = \int_0^T\mathbb E_{\Pi_{t,T}}\Big[\big\|\sigma_t\nabla\log Q_{T\mid t}(X_T\mid X_t) - u_\theta(X_t,t)\big\|^2\Big]dt
\qquad\text{(Forward DSBM Loss)}
$$
</div>

<div class="math-block">
$$
\mathcal L_{DSBM}(\phi) = \int_0^T\mathbb E_{\Pi_{t,0}}\Big[\big\|\sigma_t\nabla\log Q_{t\mid 0}(X_t\mid X_0) - u_\phi(X_t,t)\big\|^2\Big]dt
\qquad\text{(Reverse DSBM Loss)}
$$
</div>

> 脚注 25：在 Shi et al. (2023) 中，参数化控制漂移没有乘上扩散系数，因而分母中会多出一个 @@MI5c7369676d615f745e32@@。由于我们在 SDE 中把控制定义为 @@MI5c7369676d615f7420755f5c7468657461@@，这个额外的 @@MI5c7369676d615f745e32@@ 便消失了。

给定 @@MI5c74686574612c5c706869@@ 具有足够的表达能力，容易看出：对所有的 @@MI28782c7429@@ 优化上述损失，恰好得到 Markov 投影 @@MI5c6f70657261746f726e616d657b70726f6a7d5f4d285c506929@@ 的控制漂移：

<div class="math-block">
$$
u^{\theta\star}(x,t) = \sigma_t\,\mathbb E_{\Pi_{T\mid t}}\big[\nabla\log Q_{T\mid t}(X_T\mid X_t)\,\big|\,X_t = x\big]
\tag{6.23}
$$
</div>

<div class="math-block">
$$
u^{\phi\star}(x,t) = \sigma_t\,\mathbb E_{\Pi_{0\mid t}}\big[\nabla\log Q_{t\mid 0}(X_t\mid X_0)\,\big|\,X_t = x\big]
\tag{6.24}
$$
</div>

在 (1b) 与 (2b) 中执行的相应 reciprocal 投影的获得方式是：先用 @@MI755f5c7468657461@@ 模拟前向 SDE（或用 @@MI755f5c706869@@ 模拟反向 SDE），得到轨迹 @@MI585f7b303a547d@@，以获得端点律 @@MI28785f302c785f54295c73696d204d5f7b302c547d@@ 的样本；然后从参考过程 @@MI51@@ 的条件桥 @@MI585f745c73696d2051285c63646f745c6d696420785f302c785f5429@@ 中采样。

通过算法 6.3 优化这些损失，正是借助参数化的 SDE 控制漂移来执行第 4.5 节的 Iterative Markovian Fitting（IMF）过程。因此，由定理 4.17，diffusion SBM 算法的唯一不动点给出最优 Schrödinger 桥 @@MI505e5c73746172@@。Shi et al. (2023) 进一步表明，不必把前向与反向 Markovian 投影步骤分开：它们可以同时进行，这模拟了真实的 IMF 过程，其中每次投影都对应精确的 Markov 投影与 reciprocal 投影。

**前向与反向 Markovian 投影的联合训练**。由于这两个目标都可以通过从联合分布采样 @@MI28785f302c785f54295c73696d5c50695f7b302c547d@@、并从桥测度采样中间状态 @@MI585f745c73696d20515f7b745c6d696420302c547d285c63646f745c6d696420785f302c785f5429@@ 来计算，我们可以联合优化 @@MI5c7468657461@@ 与 @@MI5c706869@@。每次迭代 @@MI6e@@ 之后，更新后的参数可用于定义前向 Markov 过程 @@MI4d5e7b6e2b317d5f66@@ 与反向 Markov 过程 @@MI4d5e7b6e2b317d5f62@@，其 SDE 为：

<div class="math-block">
$$
M^{n+1}_f:\quad dX_t = \big[f(X_t,t) + \sigma_t u_\theta(X_t,t)\big]dt + \sigma_t\,dB_t,\qquad X_0\sim\pi_0
\tag{6.25}
$$
</div>

<div class="math-block">
$$
M^{n+1}_b:\quad d\tilde X_s = \big[-f(\tilde X, T-s) + \sigma_{T-s}u_\phi(\tilde X_s, T-s)\big]ds + \sigma_{T-s}\,dB_s,\qquad \tilde X_0\sim\pi_T
\tag{6.26}
$$
</div>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_16.webp" alt="图 16" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 16</span>扩散 Schrödinger 桥匹配。以交替的 Markovian 投影与 reciprocal 投影示意 diffusion Schrödinger bridge matching（DSBM）流程。从初始 reciprocal 测度 @@MI5c50695f30203d205c70695f7b302c547d515f7b5c63646f745c6d696420302c547d@@ 出发，算法在以下两者之间交替：(i) 前向时间 Markovian 投影 @@MI4d5f7b326e2b317d@@，更新参数化前向漂移 @@MI755f5c7468657461@@ 以匹配 @@MI5c50695f7b326e7d@@；(ii) 反向时间 Markovian 投影 @@MI4d5f7b326e2b327d@@，更新参数化反向漂移 @@MI755f5c706869@@ 以匹配 @@MI5c50695f7b326e2b317d@@。每次 Markovian 投影之后紧跟一次 reciprocal 投影，它以更新后的端点律为条件构造参考桥的混合，记作 @@MI5c50695f7b326e2b317d@@ 与 @@MI5c50695f7b326e2b327d@@。这一交替过程产生一列路径测度，它们逐步减小到最优桥的 KL 散度，并收敛到 Schrödinger 桥解；该解在 Markov 投影与 reciprocal 投影达到平衡 @@MI4d5e5c73746172203d205c50695e5c73746172203d20505e5c73746172@@ 时出现。</figcaption>
</figure>

在平衡点，前向与反向 SDE 应当相互匹配，这意味着反转 @@MI4d5e6e5f66@@ 得到 @@MI4d5e6e5f62@@，反转 @@MI4d5e6e5f62@@ 得到 @@MI4d5e6e5f66@@。为在训练中强制这一点，我们可以用（时间反演公式）计算后向 SDE (6.26) 的时间反演，得到：

<div class="math-block">
$$
dX_t = \Big[f(X_t,t) + \sigma_t\Big(-u_\phi(X_t,t) + \underbrace{\sigma_t\nabla\log\Pi^{2n}_t(X_t)}_{\text{should match } u_\theta(X_t,t)}\Big)\Big]dt + \sigma_t\,dB_t,\qquad X_0\sim\pi_0
\tag{6.27}
$$
</div>

为确保 (6.27) 与 (6.25) 中的控制漂移彼此对齐，我们利用如下一致性损失：
<div class="math-block">
$$
\begin{aligned}
\mathcal L_{cons}(\theta,\phi) &= \int_0^T\mathbb E_{\Pi^{2n}_t}\Big[\big\|u_\theta(X_t,t) + u_\phi(X_t,t) - \sigma_t\nabla\log\Pi^{2n}_t(X_t)\big\|^2\Big]dt
\qquad\text{(Consistency Loss)}\\
&= \int_0^T\mathbb E_{\Pi^{2n}_t}\Big[\Big\|u_\theta(X_t,t) + u_\phi(X_t,t) - \sigma_t\big(\mathbb E_{\Pi^{2n}_{T\mid t}}[\nabla\log Q_{T\mid t}\mid x] + \mathbb E_{\Pi^{2n}_{0\mid t}}[\nabla\log Q_{t\mid 0}\mid x]\big)\Big\|^2\Big]dt
\end{aligned}
$$
</div>

其中我们用下面的恒等式，把 score 函数 @@MI5c6e61626c615c6c6f675c50695e7b326e7d5f7428585f7429@@ 用已知的条件密度 @@MI515f7b545c6d696420747d@@ 与 @@MI515f7b305c6d696420747d@@ 改写：

<div class="math-block">
$$
\nabla\log\Pi^{2n}_t(x) = \mathbb E_{\Pi^{2n}_{T\mid t}}\big[\nabla\log Q_{T\mid t}\,\big|\,X_t = x\big] + \mathbb E_{\Pi^{2n}_{0\mid t}}\big[\nabla\log Q_{t\mid 0}\,\big|\,X_t = x\big]
\tag{6.28}
$$
</div>

它把时刻 @@MI74@@ 的边缘 score 定义为两端条件高斯 score 之和。因此，总的联合训练损失可定义为：

<div class="math-block">
$$
\mathcal L_{DSBM}(\theta,\phi) = \mathcal L_{DSBM}(\theta) + \mathcal L_{DSBM}(\phi) + \lambda\mathcal L_{cons}(\theta,\phi)
\tag{6.29}
$$
</div>

其中 @@MI5c6c616d6264613e30@@ 是正权重，决定一致性损失的强度。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_17.webp" alt="图 17" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 17</span>条件 score and flow matching。条件 score and flow matching 通过把轨迹条件化在端点对 @@MI28785f302c785f54295c73696d5c70695f7b302c547d@@ 上来学习随机桥的动力学。模型联合估计条件控制漂移 @@MI7528782c745c6d696420785f302c785f5429@@ 与条件 score @@MI5c6e61626c615c6c6f6720705f7428785c6d696420785f302c785f5429@@，它们刻画轨迹如何在两端点之间演化。通过极小化组合目标，学到的动力学生成 Brownian bridge 的混合；给定熵正则 OT 耦合 @@MI5c70695e5c737461725f7b302c547d@@ 时，该混合等于 Schrödinger 桥 @@MI505e5c73746172@@。</figcaption>
</figure>

这一表述为借助参数化漂移执行路径空间投影提供了可处理的途径，这些漂移在推断时可以用 SDE 求解器模拟。实践中，Markov 投影需要同时学习前向与反向漂移以满足边缘约束，尽管底层的桥测度本身是等价的。然而这种方法在计算上仍然开销很大，因为训练依然依赖模拟完整的随机轨迹——最优桥没有闭式的采样过程。受这一局限的启发，我们接下来考虑另一种视角：让中间状态有可处理的表达，从而得到 simulation-free 的 matching 目标。

### 6.4 simulation-free 的 score and flow matching

**前置**：第 4.1、4.2 节

为了克服第 6.1 节所述基于 score 的生成建模对高斯先验分布的限制，我们重点介绍 simulation-free 的 score and flow matching（[SF]²M；Tong et al. (2023b)）框架，它把 score matching 推广到任意先验分布。关键在于，我们将证明：给定最优的熵正则 OT 耦合（静态 SB 问题），[SF]²M 通过一个以端点为条件的目标求解（动态 SB 问题），且该目标的梯度与无条件目标的梯度相同。

该框架考虑一个数据驱动的 SB 问题：我们拥有来自两个边缘分布的经验样本 @@MI785f305c73696d5c70695f30@@ 与 @@MI785f545c73696d5c70695f54@@。在这一设定下，我们可以求解经验样本之间的熵正则最优传输（OT）问题以确定最优耦合 @@MI5c70695e5c737461725f7b302c547d@@；如命题 4.3 与推论 4.2 所证，以 Brownian 过程 @@MI51@@ 为参考过程的动态 SB 问题的解，就是以最优静态耦合 @@MI5c70695e5c737461725f7b302c547d@@ 加权的 Brownian bridge 混合。

回忆第 4.2 节，我们把 (4.40) 写为：

<div class="math-block">
$$
\begin{cases}
dX_t = \sigma_t u(X_t,t)\,dt + \sigma_t\,dB_t\\[2pt]
d\tilde X_s = \big(-\sigma_t u(\tilde X_s, T-s) + \sigma_{T-s}^2\nabla\log p(\tilde X_s, T-s)\big)ds + \sigma_{T-s}\,d\tilde B_s
\end{cases}
\tag{6.30}
$$
</div>

其中我们把参考漂移定义为纯布朗运动 @@MI66203a3d2030@@。关键在于，score 函数 @@MI5c6e61626c615c6c6f6720705f7428585f7429@@ 作为修正项出现在反向时间的漂移中：它补偿产生熵的前向扩散，确保反转后的动力学重现正确的边缘分布。这种把控制与 score 函数分解开的方式，启发了一个组合目标：它同时学习参数化控制漂移 @@MI755f5c7468657461@@（学习反向控制 @@MI755f5c746865746128782c74295c617070726f78207528782c7429@@），以及 score 函数 @@MI5c6e61626c615c6c6f6720705f74287829@@。

> 脚注 26：由于控制是非确定性的，我们直接把反向控制记作 @@MI7528782c7429@@，为简单起见省略负号。

**定义 6.2**（无条件 score and flow matching 目标）。无条件 score and flow matching 目标旨在把参数化控制场 @@MI755f5c746865746128782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 与 score 函数 @@MI735f5c746865746128782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 匹配到定义（动态 SB 问题）之解的真实速度场与 score 函数，其方式是极小化：

<div class="math-block">
$$
\mathcal L_{U[SF]^2M}(\theta) := \int_0^T\mathbb E_{p_t}\Big[\underbrace{\|u_\theta(x,t) - u(x,t)\|^2}_{\text{flow matching loss}} + \underbrace{\lambda(t)^2\|s_\theta(x,t) - \nabla\log p^\star_t(x)\|^2}_{\text{score matching loss}}\Big]dt
\qquad\text{(Unconditional Objective)}
$$
</div>

其中 @@MI705e5c737461725f74@@ 是动态 SB 的最优边缘密度，@@MI5c6c616d6264612874293a5b302c545d5c746f5c6d61746862622052@@ 是某个正权重。

虽然该目标在理论上是自洽的，但对一般的目标分布，@@MI7528782c7429@@ 与 @@MI5c6e61626c615c6c6f6720705f74287829@@ 都是无定义的或不可处理的。在这一设定下，我们假设可以获得来自两个边缘分布 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 的显式样本，并为预先给定的耦合 @@MI28785f302c785f54295c73696d5c70695f7b302c547d@@ 之间的 Brownian bridge 定义可处理的控制漂移与 score：

<div class="math-block">
$$
\begin{aligned}
u(x,t\mid x_0,x_T) &= \frac{1-2t}{t(1-t)}\big(x - (tx_1 + (1-t)x_0)\big) + (x_1 - x_0)\\
\nabla\log p_t(x\mid x_0,x_T) &= \frac{tx_1 + (1-t)x_0 - x}{\sigma_t^2\,t(1-t)}
\end{aligned}
\tag{6.31}
$$
</div>

利用这种以端点为条件（endpoint-conditioned）的速度场与 score 函数的定义，我们可以对经验分布 @@MI5c70695f30@@ 取期望，来定义条件速度与 score：

<div class="math-block">
$$
u(x,t) = \mathbb E_{\pi_{0,T}}\Big[u(x,t\mid x_0,x_T)\frac{p_t(x\mid x_0,x_T)}{p_t(x)}\Big]
\tag{6.32}
$$
</div>

<div class="math-block">
$$
\nabla\log p_t(x) = \mathbb E_{\pi_{0,T}}\Big[\frac{p_t(x\mid x_0,x_T)}{p_t(x)}\nabla\log p_t(x\mid x_0,x_T)\Big]
\tag{6.33}
$$
</div>

这些条件控制漂移与 score 函数的可处理定义，启发了条件 score and flow matching 目标（Tong et al., 2023b）的定义；我们将证明，它给出的梯度与无条件目标的梯度相同。

**命题 6.3**（条件 score and flow matching 目标（Tong et al. (2023b) 中的 Theorem 3.2））。考虑条件 score and flow matching 目标：它旨在把参数化控制漂移 @@MI765f5c746865746128782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 与 score 函数 @@MI735f5c746865746128782c74293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 匹配到以端点为条件 @@MI7a5c73696d5c70695f54@@ 的速度与 score 函数分布，其方式是极小化：

<div class="math-block">
$$
\mathcal L_{[SF]^2M}(\theta) := \int_0^T\mathbb E_{p_{t\mid 0,T},\,\pi_{0,T}}\Big[\underbrace{\|v_\theta(x,t) - u(x,t\mid x_0,x_T)\|^2}_{\text{conditional flow matching loss}} + \underbrace{\lambda(t)^2\|s_\theta(x,t) - \nabla\log p_t(x\mid x_0,x_T)\|^2}_{\text{conditional score matching loss}}\Big]dt
\qquad\text{(Conditional Objective)}
$$
</div>

其中期望取自端点律的样本 @@MI28785f302c785f54295c73696d5c70695f7b302c547d@@，以及给定目标端点时时刻 @@MI745c696e5b302c545d@@ 条件分布的样本 @@MI785c73696d20705f7b745c6d696420302c547d285c63646f745c6d696420785f302c785f5429@@。于是，条件目标的梯度与（无条件目标）的梯度一致，即 @@MI5c6e61626c615f5c74686574615c6d61746863616c204c5f7b5b53465d5e324d7d285c746865746129203d205c6e61626c615f5c74686574615c6d61746863616c204c5f7b555b53465d5e324d7d285c746865746129@@。

**证明**。本证明的目标是展示条件期望与无条件期望的梯度等价：
<div class="math-block">
$$
\nabla_\theta\mathbb E_{p_{t\mid 0,T},\,\pi_{0,T}}\big[\|w_\theta(x,t) - w(x,t\mid x_0,x_T)\|^2\big] = \nabla_\theta\mathbb E_{p_t}\big[\|w_\theta(x,t) - w(x,t)\|^2\big]
\tag{6.34}
$$
</div>

它可同时用于条件 flow matching 损失（取 @@MI7728782c745c6d696420785f302c785f5429203a3d207528782c745c6d696420785f302c785f5429@@）与条件 score matching 损失（取 @@MI7728782c745c6d696420785f302c785f5429203a3d205c6e61626c615c6c6f6720705f7428785c6d696420785f302c785f5429@@）。展开条件目标中的平方损失，有：

<div class="math-block">
$$
\|w_\theta(x,t) - w(x,t\mid x_0,x_T)\|^2 = \underbrace{\|w_\theta(x,t)\|^2}_{\text{independent of } x_0,x_T} - 2\langle w_\theta(x,t), w(x,t\mid x_0,x_T)\rangle + \underbrace{\|w(x,t\mid x_0,x_T)\|^2}_{\text{independent of } \theta}
\tag{6.35}
$$
</div>

其中我们观察到，第一项与条件对 @@MI28785f302c785f5429@@ 无关，因此它显然与无条件梯度等价。最后一项与 @@MI5c7468657461@@ 无关，对 @@MI5c7468657461@@ 的梯度为零。因此，我们可以把无条件期望与条件期望之差写成：

<div class="math-block">
$$
\begin{aligned}
&\nabla_\theta\mathbb E_{p_{t\mid 0,T},\,\pi_{0,T}}\big[\|w_\theta(x,t) - w(x,t\mid x_0,x_T)\|^2\big] = \nabla_\theta\mathbb E_{p_t}\big[\|w_\theta(x,t) - w(x,t)\|^2\big]\\
&\nabla_\theta\mathbb E_{p_{t\mid 0,T},\,\pi_{0,T}}\big[-2\langle w_\theta(x,t), w(x,t\mid x_0,x_T)\rangle\big] = \nabla_\theta\mathbb E_{p_t}\big[-2\langle w_\theta(x,t), w(x,t)\rangle\big]\\
&\nabla_\theta\mathbb E_{p_{t\mid 0,T},\,\pi_{0,T}}\big[\langle w_\theta(x,t), w(x,t\mid x_0,x_T)\rangle\big] = \nabla_\theta\mathbb E_{p_t}\big[\langle w_\theta(x,t), w(x,t)\rangle\big]
\end{aligned}
\tag{6.36}
$$
</div>

现在，我们要证明这两个期望是等价的。从下式出发：

<div class="math-block">
$$
\begin{aligned}
\nabla_\theta\mathbb E_{p_t}\big[\langle w_\theta(x,t), w(x,t)\rangle\big] &= \int_{\mathbb R^d}\langle w_\theta(x,t), w(x,t)\rangle p_t(x)\,dx\\
&= \int_{\mathbb R^d}\Big\langle w_\theta(x,t), \underbrace{\int_{\mathbb R^d}\frac{p_t(x\mid x_0,x_T)}{p_t(x)}w(x,t\mid x_0,x_T)\pi_{0,T}(x_0,x_T)\,dx_0\,dx_T}_{(\star)}\Big\rangle p_t(x)\,dx\\
&= \int_{\mathbb R^d}\int_{\mathbb R^d}\langle w_\theta(x,t), w(x,t\mid x_0,x_T)\rangle\frac{p_t(x\mid x_0,x_T)}{p_t(x)}\pi_T(x_0,x_T)p_t(x)\,dx\,dx_0\,dx_T\\
&= \int_{\mathbb R^d}\int_{\mathbb R^d}\langle w_\theta(x,t), w(x,t\mid x_0,x_T)\rangle p_t(x\mid x_0,x_T)\pi_{0,T}(x_0,x_T)\,dx\,dx_0\,dx_T\\
&= \nabla_\theta\mathbb E_{p_{t\mid 0,T},\,\pi_{0,T}}\big[\langle w_\theta(x,t), w(x,t\mid x_0,x_T)\rangle\big]
\end{aligned}
\tag{6.37}
$$
</div>

其中 @@MI285c7374617229@@ 一步来自提出标量并应用 Fubini 定理交换积分次序，从而得到边缘目标与条件目标之间的等价。@@MI5c737175617265@@

这一结果在 flow matching 文献（Lipman et al., 2022; Tong et al., 2023a）中早已确立，它是训练参数化 flow 的标准做法：借助来自目标数据分布的经验样本，去逼近不可处理的边缘分布。然而，该边缘分布尚未解决 Schrödinger 桥问题——用于采样 @@MI28785f302c785f5429@@ 的耦合分布 @@MI5c70695f7b302c547d@@ 未必与熵正则 OT 耦合一致。为了确立如何用条件 score and flow matching 目标求解（动态 SB 问题），我们给出如下命题。

**命题 6.4**（score and flow matching 恢复 Schrödinger 桥（Tong et al. (2023b) 中的 Proposition 3.4））。设 @@MI505e5c73746172@@ 表示在边缘约束 @@MI5c70695f302c5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 与纯布朗运动参考过程 @@MI5c7369676d612042@@ 下求解动态 SB 的路径测度。考虑求解（熵正则 OT 问题）的最优端点律 @@MI5c70695e5c737461725f7b302c547d@@，其传输代价为二次代价 @@MI6328782c7929203a3d205c7c782d795c7c5e32@@：

<div class="math-block">
$$
\pi^\star_{0,T} = \arg\min_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)}\Big\{\int_{\mathbb R^d\times\mathbb R^d}\|x-y\|^2\,d\pi_{0,T}(x,y) + 2\sigma_t^2\,KL(\pi_{0,T}\|\pi_0\otimes\pi_T)\Big\}
\tag{6.38}
$$
</div>

若参数化的 score 函数 @@MI735e5c737461725f5c746865746128782c7429@@ 与控制漂移 @@MI765e5c737461725f5c746865746128782c7429@@ 在耦合 @@MI28785f302c785f54295c73696d5c70695e5c737461725f7b302c547d@@ 下全局极小化（条件目标），则由如下 SDE 给出的随机过程

<div class="math-block">
$$
dX_t = \big[v^\star_\theta(X_t,t) + \sigma_t^2 s^\star_\theta(X_t,t)\big]dt + \sigma_t\,dB_t,\qquad X_0\sim\pi_0
\tag{6.39}
$$
</div>

生成 Schrödinger 桥路径测度 @@MI505e5c73746172@@。

**证明梗概**。关键思想是：（条件目标）在
<div class="math-block">
$$
v_\theta(x,t) = \mathbb E_{(x_0,x_T)\sim p_{0,T\mid t}}\big[u(x,t\mid x_0,x_T)\big],\qquad s_\theta(x,t) = \mathbb E_{(x_0,x_T)\sim p_{0,T\mid t}}\big[\nabla\log p_t(x\mid x_0,x_T)\big]
\tag{6.40}
$$
</div>

对所有 @@MI28782c74295c696e5c6d617468626220525e645c74696d65735b302c545d@@ 逐点极小化，其中 @@MI705f7b302c545c6d696420747d@@ 是给定中间状态 @@MI78@@ 时端点律 @@MI5c70695f7b302c547d@@ 上的后验分布，可用 Bayes 法则写为：

<div class="math-block">
$$
p_{0,T\mid t}(x_0,x_T\mid x) = \frac{p_{t\mid 0,T}(x\mid x_0,x_T)\,\pi_{0,T}(x_0,x_T)}{p_t(x)}
\tag{6.41}
$$
</div>

该极小点正是 Brownian bridge 混合的概率流漂移与 score 函数。由第 4.1 节的推论 4.2，我们已证明：若 @@MI5c70695e5c737461725f7b302c547d@@ 取二次传输代价下的熵正则 OT 方案，则该桥混合恰为 Schrödinger 桥，因此学到的 SDE 恢复 Schrödinger 桥 @@MI505e5c73746172@@。@@MI5c737175617265@@

借助一个两阶段框架——先确定最优的静态 SB 耦合，再学习条件速度与 score 函数——score and flow matching 为学习 Schrödinger 桥提供了一个可扩展、simulation-free 的框架。然而该方法的一个关键局限在于：构造条件目标与端点耦合需要来自源分布与目标分布两方的显式样本。在许多实际设定中，例如只知道分布到一个未归一化的密度或能量函数时，显式样本未必容易获得。这促使我们讨论不依赖目标分布配对样本或显式样本的其他方法。

### 6.5 基于 adjoint matching 的 Schrödinger 桥

**前置**：第 3 节

本节我们探讨 adjoint matching 框架（Domingo-Enrich et al., 2024）如何被用于高效求解 Schrödinger 桥问题，正如 Adjoint Schrödinger Bridge Sampler（Liu et al., 2025）所述。Adjoint matching（AM；Domingo-Enrich et al. (2024)）是一个能高效求解随机最优控制（SOC）问题的生成建模框架，它已被推广到多种应用，包括微调（Domingo-Enrich et al., 2024）与采样（Havens et al., 2025; Park et al., 2025）。在 Schrödinger 桥问题的语境中，adjoint 变量指的是值函数 @@MI565f74287829@@ 的梯度，它定义了最优控制漂移：

<div class="math-block">
$$
u^\star(x,t) = \sigma_t\nabla\psi_t(x) = -\sigma_t\nabla V_t(x) = -\sigma_t\nabla J^\star(x,t;u)
\tag{6.42}
$$
</div>

求解 adjoint 变量的标准方法，要么直接对（SOC 目标）求导（Han et al., 2016），要么用重要性加权的 matching 目标直接匹配目标 @@MI5c6e61626c61204a5e5c7374617228782c743b755e5c7374617229@@（Domingo i Enrich et al., 2024; Rubinstein et al., 2004; Zhang et al., 2014）。然而，adjoint matching 引入了一种在计算上更有利、且根本不同的做法。

**定义 6.5**（伴随状态）。随机最优控制（SOC）问题的伴随状态（adjoint state）记为 @@MI613a2043285b742c545d2c5c6d617468626220525e64295c74696d65735b302c545d5c746f5c6d617468626220525e64@@，它定义为对（SOC 目标）中定义的 SOC 目标取梯度：

<div class="math-block">
$$
a(X_{t:T}, t) = \nabla\Big(\int_t^T\Big(\frac12\|u(X_s,s)\|^2 + c(X_s,s)\Big)ds + \Phi(X_T)\Big)
\tag{6.43}
$$
</div>

它在期望意义下给出 @@MI4a28782c743b7529@@ 的梯度场：
<div class="math-block">
$$
\nabla J(x,t;u) = \mathbb E_{X_{t:T}\sim P^u}\big[a(X_{t:T},t)\,\big|\,X_t = x\big]
\tag{6.44}
$$
</div>

给定终端条件 @@MI6128585f7b743a547d2c543b7529203d205c6e61626c615f7b785f547d5c50686928585f5429@@，伴随状态可以由反向积分求解：

<div class="math-block">
$$
\frac{d}{dt}a(X_{t:T},t;u) = -\Big[a(X_{t:T},t;u)^\top\big(\nabla(f(X_t,t)+\sigma_t u(X_t,t)) + \nabla\big(c(X_t,t) + \frac12\|u(X_t,t)\|^2\big)\big)\Big]
\tag{6.45}
$$
</div>

由此得到另一种形式：

<div class="math-block">
$$
\begin{aligned}
a(X_{t:T},t;u) = \int_t^T\Big(&\nabla\big(f(X_s,s)^\top a(X_{t:T},t;u) + \sigma_t v(X_s,s)\big)\\
&+ \nabla\big(c(X_s,s) + \frac12\|u(X_s,s)\|^2\big)\Big)ds + \nabla\Phi(X_T)
\end{aligned}
\tag{6.46}
$$
</div>

与其直接匹配目标 adjoint 向量场 @@MI2d5c7369676d615f745c6e61626c61204a5e5c7374617228782c743b755e5c7374617229@@，adjoint matching 考虑的目标是去匹配由当前控制生成的向量场 @@MI2d5c7369676d615f745c6e61626c61204a28782c743b7529@@。这绕开了重要性加权的需要，同时得到的优化器梯度在期望意义上与目标 adjoint 目标的梯度相等。

**命题 6.6**（基础 adjoint matching 给出最优控制（Domingo-Enrich et al. (2024) 中的 Proposition 2））。考虑由伴随状态 @@MI613a2043285b302c545d3b5c6d617468626220525e64295c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 定义的基础 adjoint matching 目标：

<div class="math-block">
$$
\mathcal L_{\text{basic-AM}}(u) := \mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\nabla a(X_{t:T},t;\bar u)\big\|^2 dt\Big],\qquad \bar u = \operatorname{stopgrad}(u)
\tag{6.47}
$$
</div>

其中 @@MI5c6261722075203d205c6f70657261746f726e616d657b73746f70677261647d287529@@ 是这样一个控制漂移：关于 @@MI75@@ 的、使其生成路径的梯度不被追踪，也就是说，路径 @@MI585f7b743a547d@@ 不能对它求导。则 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d287529@@ 有唯一极小点，且等于最优控制 @@MI755e5c73746172@@。

**证明**。为导出泛函目标 (6.47) 的极小点，我们计算 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d@@ 的一阶变分：定义带微小扰动的控制漂移 @@MI28752b5c657073696c6f6e207629@@，其中 @@MI763a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 是任意向量场，得到：

<div class="math-block">
$$
\frac{d}{d\epsilon}\mathcal L_{\text{basic-AM}}(u+\epsilon v) = \frac{d}{d\epsilon}\mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|(u+\epsilon v)(X_t,t) + \sigma_t\nabla a(X_{t:T},t;\bar u)\big\|^2 dt\Big]\Big|_{\epsilon=0}
\tag{6.48}
$$
</div>

应用性质 @@MI5c667261637b647d7b645c657073696c6f6e7d5c6672616331325c7c792b5c657073696c6f6e207a5c7c5e325c6269677c5f7b5c657073696c6f6e3d307d203d205c6672616331325b3228792b5c657073696c6f6e207a297a5d5c6269677c5f7b5c657073696c6f6e3d307d203d205c6c616e676c6520792c7a5c72616e676c65@@，有：

<div class="math-block">
$$
\begin{aligned}
\frac{d}{d\epsilon}\mathcal L_{\text{basic-AM}}(u+\epsilon v) &= \mathbb E_{X_{t:T}\sim P^{\bar u}}\Big[\int_0^T\frac{d}{d\epsilon}\frac12\|u(X_t,t)+\sigma_t a(X_{t:T},t;\bar u)+\epsilon v(X_t,t)\|^2 dt\Big]\Big|_{\epsilon=0}\\
&= \mathbb E_{X_{t:T}\sim P^{\bar u}}\Big[\int_0^T\langle v(X_t,t),\, u(X_t,t)+\sigma_t a(X_{t:T},t;\bar u)\rangle dt\Big]\\
&= \mathbb E_{x\sim p^{\bar u}_t}\Big[\int_0^T\Big\langle v(x,t),\, u(x,t) + \sigma_t\underbrace{\mathbb E_{X_{t:T}\sim P^{\bar u}}[a(X_{t:T},t;\bar u)\mid X_t=x]}_{\text{must vanish point-wise at optimality}}\Big\rangle dt\Big]
\end{aligned}
\tag{6.49}
$$
</div>

其中我们使用了全期望公式，因为只有 @@MI6128585f7b743a547d2c743b5c626172207529@@ 依赖路径 @@MI585f7b743a547d@@。由于 @@MI7628585f742c7429@@ 是任意的，一阶变分 (6.49) 为零的唯一解，是对所有 @@MI76@@ 该期望都为零的解；而这当且仅当对所有 @@MI28782c7429@@ 满足下式时成立：

<div class="math-block">
$$
u(x,t) + \sigma_t\mathbb E_{X_{t:T}\sim P^{\bar u}}[a(X_{t:T},t;\bar u)\mid X_t = x] = 0
\tag{6.50}
$$
</div>

因此，把 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d287529@@ 关于 @@MI75@@ 的泛函导数在 @@MI28782c7429@@ 处逐点写出，得到：

<div class="math-block">
$$
\frac{\delta}{\delta u}\mathcal L_{\text{basic-AM}}(u)(x,t) = u(x,t) + \sigma_t\mathbb E_{X_{t:T}\sim P^{\bar u}}[a(X_{t:T},t;\bar u)\mid X_t = x]
\tag{6.51}
$$
</div>

其临界点满足：
<div class="math-block">
$$
u(x,t) = -\sigma_t\mathbb E_{X_{t:T}\sim P^{\bar u}}[a(X_{t:T},t;\bar u)\mid X_t = x] \overset{(6.44)}{=} -\sigma_t\nabla J(x,t;u)
\tag{6.52}
$$
</div>

为证明任何对所有 @@MI28782c74295c696e5c6d617468626220525e645c74696d65735b302c545d@@ 满足 (6.52) 的 @@MI75@@ 都是最优控制 @@MI755e5c73746172@@，我们建立如下引理。

**命题 6.7**（最优控制的不动点解（Domingo-Enrich et al. (2024) 中的 Lemma 6））。考虑对所有 @@MI28782c74295c696e5c6d617468626220525e645c74696d65735b302c545d@@ 满足 @@MI7528782c7429203d202d5c7369676d615f745c6e61626c61204a28782c743b7529@@ 的控制漂移 @@MI7528782c7429@@。则函数 @@MI4a285c63646f742c5c63646f743b75293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d61746862622052@@ 满足 (2.72) 中定义的 Hamilton–Jacobi–Bellman 方程。由于 HJB 方程有唯一解，我们可以断定：

<div class="math-block">
$$
\forall (x,t)\in\mathbb R^d\times[0,T],\qquad J(x,t;u) = V_t(x)\ \Longrightarrow\ u(x,t)\equiv u^\star(x,t) = -\sigma_t\nabla V_t(x)
\tag{6.53}
$$
</div>

**证明**。首先，我们利用（Bellman 最优性原理）分解 @@MI4a28782c743b7529@@——它说时刻 @@MI74@@ 的最优代价等于 @@MI5b742c742b5c44656c746120745d@@ 上的增量代价加上时刻 @@MI742b5c44656c74612074@@ 的代价，于是得到：

<div class="math-block">
$$
\begin{aligned}
J(x,t;u) &= \mathbb E\Big[\Big(\int_t^{t+\Delta t} + \int_{t+\Delta t}^T\Big)\Big(\frac12\|u(X_s,s)\|^2 + c(X_s,s)\Big)ds + \Phi(X_T)\,\Big|\,X_t = x\Big]\\
&= \mathbb E\Big[\int_t^{t+\Delta t}\Big(\frac12\|u(X_s,s)\|^2 + c(X_s,s)\Big)ds\,\Big|\,X_t = x\Big] + \mathbb E\big[J(X_{t+\Delta t},t+\Delta t;u)\mid X_t = x\big]
\end{aligned}
\tag{6.54}
$$
</div>

两边减去 @@MI4a28782c743b7529@@，除以 @@MI5c44656c74612074@@，并取连续时间极限 @@MI5c44656c746120745c746f2030@@，得到：

<div class="math-block">
$$
\begin{aligned}
0 &= \lim_{\Delta t}\Bigg\{\frac{\mathbb E[J(X_{t+\Delta t},t+\Delta t;u)\mid X_t=x] - J(x,t;u)}{\Delta t} + \frac{\mathbb E\big[\int_t^{t+\Delta t}\big(\frac12\|u(X_s,s)\|^2 + c(X_s,s)\big)ds\,\big|\,X_t=x\big]}{\Delta t}\Bigg\}\\
0 &= \mathcal A^u J(x,t;u) + \frac12\|u(x,t)\|^2 + c(x,t)\\
0 &= \mathcal A^u J(x,t;u) + \frac{\sigma_t^2}{2}\|\nabla J(x,t;u)\|^2 + c(x,t)
\end{aligned}
\tag{6.55}
$$
</div>

用（受控生成元）展开受控生成元 @@MI5c6d61746863616c20415e75204a28782c743b7529@@，得到：
<div class="math-block">
$$
\begin{aligned}
\mathcal A^u J(x,t;u) &= \partial_t J(x,t;u) + \langle\nabla J(x,t;u), f(x,t) + \sigma_t u(x,t)\rangle + \frac{\sigma_t^2}{2}\Delta J(x,t;u)\\
&= \partial_t J(x,t;u) + \langle\nabla J(x,t;u), f(x,t)\rangle + \langle\nabla J(x,t;u), \sigma_t u(x,t)\rangle + \frac{\sigma_t^2}{2}\Delta J(x,t;u)\\
&= \partial_t J(x,t;u) + \langle\nabla J(x,t;u), f(x,t)\rangle + \langle\nabla J(x,t;u), -\sigma_t\sigma_t\nabla J(x,t;u)\rangle + \frac{\sigma_t^2}{2}\Delta J(x,t;u)\\
&= \partial_t J(x,t;u) + \langle\nabla J(x,t;u), f(x,t)\rangle - \sigma_t^2\|\nabla J(x,t;u)\|^2 + \frac{\sigma_t^2}{2}\Delta J(x,t;u)
\end{aligned}
\tag{6.56}
$$
</div>

把它代入 (6.55) 并配方，得到：

<div class="math-block">
$$
\begin{aligned}
0 &= \mathcal A^u J(x,t;u) + \frac{\sigma_t^2}{2}\|\nabla J(x,t;u)\|^2 + c(x,t)\\
0 &= \partial_t J(x,t;u) + \langle\nabla J(x,t;u), f(x,t)\rangle - \sigma_t^2\|\nabla J(x,t;u)\|^2 + \frac{\sigma_t^2}{2}\Delta J(x,t;u) + \frac{\sigma_t^2}{2}\|\nabla J(x,t;u)\|^2 + c(x,t)\\
0 &= \partial_t J(x,t;u) + \langle\nabla J(x,t;u), f(x,t)\rangle - \frac{\sigma_t^2}{2}\|\nabla J(x,t;u)\|^2 + \frac{\sigma_t^2}{2}\Delta J(x,t;u) + c(x,t)
\end{aligned}
\tag{6.57}
$$
</div>

整理各项，我们重新得到（值函数 HJB 方程）中的 HJB 方程：

<div class="math-block">
$$
\begin{aligned}
\partial_t J(x,t;u) &= -\langle\nabla J(x,t;u), f(x,t)\rangle - \underbrace{\frac{\sigma_t^2}{2}\Delta J(x,t;u)}_{\text{uncontrolled generator}} + \frac{\sigma_t^2}{2}\|\nabla J(x,t;u)\|^2 - c(x,t)\\
&= \mathcal A_t J(x,t;u) + \frac{\sigma_t^2}{2}\|\nabla J(x,t;u)\|^2 - c(x,t)
\end{aligned}
\tag{6.58}
$$
</div>

又因为我们定义 @@MI4a28782c543b7529203d205c506869287829@@，这就证明了在 @@MI7528782c7429203d202d5c7369676d615f745c6e61626c61204a28782c743b7529@@ 之下，@@MI4a285c63646f742c5c63646f743b7529@@ 对所有 @@MI28782c74295c696e5c6d617468626220525e645c74696d65735b302c545d@@ 满足 HJB。由 HJB 方程解的唯一性，我们可以断定 @@MI4a28782c743b7529203d20565f74287829@@，且 @@MI7528782c7429203d20755e5c7374617228782c7429@@ 是最优控制。@@MI5c737175617265@@

基础 adjoint matching 目标 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d@@ 为 adjoint matching 方法提供了理论基础，但它在计算上仍然低效：它需要对代价泛函求导，而代价泛函依赖整条轨迹。由于我们已经证明 @@MI755e5c7374617228782c7429@@ 是 (6.47) 的唯一极小点，它可以写成回归目标的条件期望：

<div class="math-block">
$$
u^\star(x,t) = \mathbb E_{X_{t:T}\sim P^{u^\star}}\big[-\sigma_t a(X_{t:T},t;u^\star)\,\big|\,X_t = x\big]
\tag{6.59}
$$
</div>

在最优时，前向控制与伴随状态应当处处平衡，因此我们可以把等式两边乘以 Jacobian @@MI5c6e61626c61207528782c74295c696e5c6d617468626220525e7b645c74696d657320647d@@，得到：

<div class="math-block">
$$
u^\star(x,t)^\top\nabla u^\star(x,t) = \mathbb E_{X_{t:T}\sim P^{u^\star}}\big[-\sigma_t a(X_{t:T},t;u^\star)^\top\nabla u^\star(x,t)\,\big|\,X_t = x\big]
\tag{6.60}
$$
</div>

由于左边只依赖 @@MI78@@，整理可得：

<div class="math-block">
$$
\mathbb E_{X_{t:T}}\big[u^\star(x,t)^\top\nabla u^\star(x,t) + \sigma_t a(X_{t:T},t;u^\star)^\top\nabla u^\star(x,t)\,\big|\,X_t = x\big] = 0
\tag{6.61}
$$
</div>

它表明在最优时，伴随导数 (6.45) 中依赖控制 @@MI7528782c7429@@ 的两项都取值为零。利用这一点，Domingo-Enrich et al. (2024) 引入了 lean adjoint state：它丢掉依赖 @@MI75@@ 的项，从而得到一个计算上更高效的目标。

**定义 6.8**（lean adjoint state（Domingo-Enrich et al., 2024））。lean adjoint state @@MI5c74696c646520613a2043285b742c545d2c5c6d617468626220525e64295c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 由如下微分方程定义，给定终端条件 @@MI5c74696c6465206128582c5429203d205c6e61626c615c50686928585f5429@@，它可以沿时间反向求解：

<div class="math-block">
$$
\frac{d}{dt}\tilde a(X_{t:T},t) = -\big[\tilde a(X_{t:T},t)^\top\nabla f(X_t,t) + \nabla c(X_t,t)\big],\qquad \tilde a(X,T) = \nabla\Phi(X_T)
\tag{6.62}
$$
</div>

与定义 6.5 中定义的伴随状态不同，lean adjoint state @@MI5c74696c64652061@@ 不依赖控制 @@MI75@@，也不需要计算 Jacobian @@MI5c6e61626c61207528782c7429@@。

<div class="math-block">
$$
\tilde a(X_{t:T},t) = \int_t^T\big(\nabla f(X_s,s)^\top\tilde a(X_{s:T},s) + \nabla f(X_s,s)\big)ds + \nabla c(X_T)
\tag{6.63}
$$
</div>

借助这一 lean adjoint state，我们可以构造一个直接匹配最优控制的目标，而无需显式计算值函数或其梯度。

**命题 6.9**（lean adjoint matching 给出最优控制（Domingo-Enrich et al. (2024) 中的 Proposition 7））。考虑由 lean adjoint state @@MI5c74696c646520613a2043285b742c545d2c5c6d617468626220525e64295c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 定义的 lean adjoint matching 目标：

<div class="math-block">
$$
\mathcal L_{AM}(u) := \mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\tilde a(X_{t:T},t)\big\|^2 dt\Big],\qquad \bar u := \operatorname{stopgrad}(u)
\qquad\text{(Lean AM Objective)}
$$
</div>

其中 @@MI5c6261722075203a3d205c6f70657261746f726e616d657b73746f70677261647d287529@@ 是不追踪梯度的控制漂移。则 @@MI5c6d61746863616c204c5f7b414d7d287529@@ 有唯一极小点，且恰为最优控制 @@MI755e5c73746172@@。

**证明**。为证明这一点，我们先确立 @@MI5c6d61746863616c204c5f7b414d7d287529@@ 的某个临界点 @@MI5c6861742075@@ 的形式，并证明它同时也是基础 adjoint matching 损失 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d@@ 的临界点。然后应用命题 6.7 的结果，断定 @@MI5c6861742075@@ 唯一且等于最优控制 @@MI5c6861742075203d20755e5c73746172@@。

**第 1 步：导出临界点。** 由于（Lean AM 目标）的形式依赖随机变量 @@MI585f7b303a547d@@，要取泛函导数，我们需要在某个确定性状态 @@MI585f74203d2078@@ 处求值。在 @@MI5c6d61746863616c204c5f7b414d7d@@ 中，固定 @@MI585f74203d2078@@ 之后，唯一包含 @@MI585f7b743a547d5c73696d20505e7b5c62617220757d@@ 随机性的项是 @@MI5c74696c6465206128585f7b743a547d2c7429@@，因此我们在 @@MI5c6d61746863616c204c5f7b414d7d@@ 平方内的表达式中加减条件期望 @@MI5c6d617468626220455b5c74696c6465206128585f7b743a547d2c74295c6d696420585f745d@@，得到：

<div class="math-block">
$$
u(X_t,t) + \sigma_t\tilde a(X_{t:T},t) = u(X_t,t) + \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t] + \underbrace{\sigma_t\tilde a(X_{t:T},t) - \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t]}_{\text{vanishes when evaluated at a point } X_t = x}
\tag{6.64}
$$
</div>

然后把这个表达式代回（Lean AM 目标），有：

<div class="math-block">
$$
\begin{aligned}
\mathcal L_{AM}(u) &= \mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t] + \sigma_t\tilde a(X_{t:T},t) - \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t]\big\|^2 dt\Big]\\
&= \mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t]\big\|^2\Big]dt\\
&\quad + \underbrace{\mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|\sigma_t\big(\tilde a(X_{t:T}) - \mathbb E[\tilde a(X_{t:T},t)\mid X_t]\big)\big\|^2\Big]dt}_{\text{not dependent on } u}
\end{aligned}
$$
</div>

然后在 @@MI585f74203d2078@@ 处计算泛函导数 @@MI5c667261637b5c64656c74617d7b5c64656c746120757d5c6d61746863616c204c5f7b414d7d28752928782c7429@@，得到：

<div class="math-block">
$$
\frac{\delta}{\delta u}\mathcal L_{AM}(u)(x,t) = u(x,t) + \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t = x]
\tag{6.65}
$$
</div>

由于临界点 @@MI5c6861742075@@ 处一阶变分 @@MI5c667261637b5c64656c74617d7b5c64656c746120757d5c6d61746863616c204c5f7b414d7d285c686174207529@@ 为零，我们得到 @@MI5c6d61746863616c204c5f7b414d7d@@ 的临界点满足：

<div class="math-block">
$$
\forall x\in\mathbb R^d,\qquad \frac{\delta}{\delta u}\mathcal L_{AM}(\hat u)(x,t) = 0\ \Longrightarrow\ \hat u(x,t) = -\sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t = x]
\tag{6.66}
$$
</div>

接下来我们将证明它也是 (6.47) 中基础 adjoint matching 目标 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d@@ 的临界点。

**第 2 步：把临界点匹配到基础 adjoint matching 目标。** 沿用导出 lean adjoint state 时的同一观察：在最优时前向控制与 adjoint state 可以平衡，因此可以把 (6.66) 两边乘以 Jacobian @@MI5c6e61626c615c686174207528782c7429@@，得到：

<div class="math-block">
$$
\nabla\hat u(X_t,t)^\top\hat u(X_t,t) = -\sigma_t\nabla\hat u(X_t,t)^\top\mathbb E[\tilde a(X_{t:T},t)\mid X_t]
$$
</div>

<div class="math-block">
$$
\Longrightarrow\quad \mathbb E\Big[\int_t^T\Big(\sigma_s\nabla\hat u(X_s,s)^\top\mathbb E[\tilde a(X_{s:T},s)\mid X_s] + \nabla\Big(\frac12\|\hat u(X_s,s)\|^2\Big)\Big)ds\,\Big|\,X_t\Big] = 0
\tag{6.67}
$$
</div>

然后，用 (6.63) 中的定义，把这个零期望平衡条件加到 lean adjoint state 的条件期望 @@MI5c6d617468626220455b5c74696c6465206128585f7b743a547d2c74295c6d696420585f745d@@ 上，得到：

<div class="math-block">
$$
\begin{aligned}
\mathbb E[\tilde a(X_{t:T},t)\mid X_t] &= \mathbb E\Big[\int_t^T\Big(\nabla f(X_s,s)^\top\mathbb E[\tilde a(X_{s:T},s)\mid X_s] + \nabla f(X_s,s)\Big)ds + \nabla c(X_T)\,\Big|\,X_t\Big]\\
&\quad + \underbrace{\mathbb E\Big[\int_t^T\Big(\sigma_s\nabla\hat u(X_s,s)^\top\mathbb E[\tilde a(X_{s:T},s)\mid X_s] + \nabla\Big(\frac12\|\hat u(X_s,s)\|^2\Big)\Big)ds\,\Big|\,X_t\Big]}_{\text{zero-expectation balancing condition (6.67)}}\\
&= \mathbb E\Big[\int_t^T\big(\nabla(f(X_s,s)+\sigma_s\hat u(X_s,s))^\top\mathbb E[\tilde a(X_{s:T},s)\mid X_s] + \nabla f(X_s,s)\big)ds\\
&\qquad\qquad + \nabla\Big(c(X_T) + \frac12\|\hat u(X_s,s)\|^2\Big)\,\Big|\,X_t\Big]
\end{aligned}
\tag{6.68}
$$
</div>

由于伴随状态 @@MI6128585f7b743a547d2c743b7529@@ 也满足由 (6.46) 得到的、对任意 @@MI76@@ 定义的等价积分方程：

<div class="math-block">
$$
\begin{aligned}
\mathbb E[a(X_{t:T},t;u)\mid X_t] = \mathbb E\Big[\int_t^T\big(&\nabla(f(X_s,s)+\sigma_s v(X_s,s))^\top\mathbb E[\tilde a(X_{s:T},s)\mid X_s] + \nabla f(X_s,s)\big)ds\\
&+ \nabla\Big(c(X_T) + \frac12\|v(X_s,s)\|^2\Big)\,\Big|\,X_t\Big]
\end{aligned}
\tag{6.69}
$$
</div>

在 (6.69) 中令 @@MI76203a3d205c6861742075@@，对所有 @@MI745c696e5b302c545d@@ 得到唯一解 @@MI5c6d617468626220455b6128585f7b743a547d2c743b5c6861742075295c6d696420585f745d203d205c6d617468626220455b5c74696c6465206128585f7b743a547d2c74295c6d696420585f745d@@（唯一性见脚注 27）。把这一等式代入 (6.51) 中基础 adjoint matching 损失 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d287529@@ 的泛函导数，得到：

<div class="math-block">
$$
\begin{aligned}
\frac{\delta}{\delta u}\mathcal L_{\text{basic-AM}}(\hat u)(x,t) &= \hat u(x,t) + \sigma_t\mathbb E[a(X_{t:T},t;u)\mid X_t] = \hat u(x,t) + \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t]\\
&\overset{(6.66)}{=} -\sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t] + \sigma_t\mathbb E[\tilde a(X_{t:T},t)\mid X_t] = 0
\end{aligned}
\tag{6.70}
$$
</div>

这说明 @@MI5c6d61746863616c204c5f7b414d7d@@ 的所有临界点 @@MI5c6861742075@@ 都是 @@MI5c6d61746863616c204c5f7b5c746578747b62617369632d414d7d7d@@ 的临界点；再由命题 6.7，我们断定 @@MI5c6861742075@@ 唯一且等于最优控制 @@MI5c6861742075203d20755e5c73746172@@。@@MI5c737175617265@@

> 脚注 27：该积分方程的唯一性可通过如下方式得到：把任意两个解之差写成一个积分不等式，并注意到两个解之间最大的平方距离被它自身的积分所界定。由 Grönwall 不等式，这意味着它们的平方差必须为零，因此解是唯一的。完整证明见 Domingo-Enrich et al. (2024) 中的 Proposition 8。
给定 adjoint matching 目标的这一一般形式，我们可以针对参考过程为纯布朗运动（@@MI66203a3d2030@@）且 running cost 为零（@@MI63203a3d2030@@）的情形进一步化简它：此时 (6.62) 中定义的反向时间演化 @@MI5c667261637b647d7b64747d5c74696c64652061@@ 消失，于是对所有 @@MI745c696e5b302c545d@@，lean adjoint state 退化为终端代价关于当前状态的梯度，即 @@MI5c74696c6465206128585f7b743a547d2c7429203d205c6e61626c615f7b785f547d5c50686928585f5429@@。因此，化简后的 adjoint matching 目标变为：

<div class="math-block">
$$
\mathcal L_{\text{simple-AM}}(u) := \mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\nabla_{x_T}\Phi(X_T)\big\|^2 dt\Big]
\qquad\text{(Simplified AM Objective)}
$$
</div>

<div class="math-block">
$$
\bar u = \operatorname{stopgrad}(u)
$$
</div>

为进一步化简该目标，Havens et al. (2025) 引入了 reciprocal adjoint matching 目标：它不再通过反复模拟受控 SDE 对完整轨迹 @@MI585f7b303a547d5c73696d20505e7b5c62617220757d@@ 取期望，而是利用下面这一关键性质：当 @@MI66203a3d2030@@、@@MI63203a3d2030@@ 且 @@MI585f30203d2030@@ 时，（Simplified AM 目标）只依赖 @@MI28585f742c585f5429@@，而在最优 Schrödinger 桥测度 @@MI505e5c73746172@@ 之下 @@MI28585f742c585f5429@@ 的联合分布可分解为：

<div class="math-block">
$$
P^\star(X_t,X_T) = \pi_T(X_T)P^\star_{t\mid T}(X_t\mid X_T) = \pi_T(X_T)Q_{t\mid T}(X_t\mid X_T)
\tag{6.71}
$$
</div>

之所以成立，是因为 @@MI505e5c73746172@@ 属于 reciprocal class @@MI5c6d61746863616c2052285129@@，它与参考过程共享条件桥 @@MI505e5c737461725f7b745c6d696420547d28585f745c6d696420585f5429203d20515f7b745c6d696420547d28585f745c6d696420585f5429@@。这给出目标：

<div class="math-block">
$$
\mathcal L_{RAM}(u) := \mathbb E_{X_t\sim Q^{\bar u}_{t\mid T},\,X_T\sim p^{\bar u}_T}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\nabla_{x_T}\Phi(X_T)\big\|^2 dt\Big]
\qquad\text{(Reciprocal AM Loss)}
$$
</div>

<div class="math-block">
$$
\bar u = \operatorname{stopgrad}(u)
$$
</div>

关键在于：给定终端状态 @@MI585f545c73696d20705e7b5c62617220757d5f54@@ 后，样本 @@MI585f745c73696d20515f7b745c6d696420547d@@ 之间相互独立，因此单个终端状态即可生成任意多个中间样本用于训练。为极小化该目标，Havens et al. (2025) 提出了一个高效的迭代两步算法，称为 adjoint sampling。

**Box 6.5**（Adjoint Sampling 算法）。adjoint sampling 算法（Havens et al., 2025）是一个迭代的两步过程：

(i) 首先，用不追踪梯度的控制 @@MI5c6261722075@@ 模拟前向时间的受控 SDE，得到一组固定的样本 @@MI585f545c73696d20705e7b5c62617220757d5f54@@，并计算其终端代价的梯度 @@MI5c6e61626c615f7b785f547d5c50686928585f5429@@。然后把该样本集存入 replay buffer @@MI5c6d61746863616c2042203d205c7b585e695f542c205c6e61626c615f7b785e695f547d6728585e695f54295c7d5f7b693d317d5e42@@。

(ii) 通过反复从后验 @@MI585f745c73696d20515f7b745c6d696420547d@@ 中、以 replay buffer @@MI5c6d61746863616c2042@@ 中的样本为条件采样中间状态，优化（Reciprocal AM 损失）。

如此重复，直到达到最优的 @@MI755e5c73746172@@。

直观地说，用（Reciprocal AM 损失）优化任意控制 @@MI76@@ 可以看成：先做一次 reciprocal 投影（命题 4.13，把端点约束为 @@MI705e7b5c62617220757d5f5428585f5429@@），再做一次 Markovian 投影（命题 4.10，投影到 Markov 桥测度 @@MI515f7b745c6d696420547d28585f745c6d696420585f5429@@ 上，其中 @@MI51@@ 是 Markov 参考布朗运动）。

**命题 6.10**（adjoint sampling 的收敛性（Havens et al. (2025) 中的 Theorem 3.2））。考虑给定当前控制 @@MI5c6261722075@@ 时优化（Reciprocal AM 损失）@@MI5c6d61746863616c204c5f7b52414d7d@@，这相当于把任意控制 @@MI76@@ 投影到桥 @@MI505e7b5c62617220757d28585f7b303a547d29203d20705e7b5c62617220757d5f5428585f54295128585f7b303a547d29@@ 上，其中 @@MI705e7b5c62617220757d5f54@@ 是目标分布：

<div class="math-block">
$$
\operatorname{proj}(u) = \arg\min_v KL\big(P^v(X_{0:T})\,\|\,p^{\bar u}_T(X_T)Q(X_{0:T})\big)
\tag{6.72}
$$
</div>

则在每一次迭代中得到更新：

<div class="math-block">
$$
u_{n+1} = \operatorname{proj}(u_n) - \frac{\delta}{\delta u}\mathcal L_{AM}(\operatorname{proj}(u_n))
\tag{6.73}
$$
</div>

其中 @@MI5c667261637b5c64656c74617d7b5c64656c746120757d5c6d61746863616c204c5f7b414d7d@@ 是 (6.65) 中定义的 adjoint matching 目标 @@MI5c6d61746863616c204c5f7b414d7d@@ 的泛函导数。唯一不动点 @@MI75203d205c6f70657261746f726e616d657b70726f6a7d287529203d2075202d205c667261637b5c64656c74617d7b5c64656c746120757d5c6d61746863616c204c5f7b414d7d287529@@ 恰为最优控制 @@MI755e5c73746172203d205c6f70657261746f726e616d657b70726f6a7d28755e5c7374617229@@。

**证明**。本证明利用 (6.66) 中临界点的形式与 (6.65) 中的泛函导数。

**第 1 步：统一 reciprocal adjoint 与 lean adjoint matching 目标。** 首先，我们定义一个更一般的 reciprocal adjoint matching 目标形式：匹配目标是任意向量场 @@MI76@@，当前控制是 @@MI75@@。

<div class="math-block">
$$
\mathcal L(u;v) = \mathbb E_{X_{0:T}\sim P^v}\Big[\int_0^T\frac12\|u(X_t,t) + \sigma_t\nabla_{x_T}\Phi(X_T)\|^2 dt\Big]
\tag{6.74}
$$
</div>

<div class="math-block">
$$
\mathcal L_{RAM}(u) := \mathcal L(u;\operatorname{proj}(\bar u)),\qquad \mathcal L_{\text{simple-AM}}(u) := \mathcal L(u;\bar u)
\tag{6.75}
$$
</div>

在 @@MI5c6261722075203d205c6f70657261746f726e616d657b73746f70677261647d287529@@ 之下，它们是（Reciprocal AM 损失）与（Simplified AM 目标）的等价定义。

**第 2 步：导出 adjoint sampling 迭代的表达式。** 由 (6.75) 中 lean adjoint 与 reciprocal adjoint matching 损失之间的关系，我们可以应用 (6.66)，把极小化 @@MI5c6d61746863616c204c28753b5c6f70657261746f726e616d657b70726f6a7d28755f6e2929@@ 的最优一步迭代写成满足下式：

<div class="math-block">
$$
u_{n+1}(x,t) = -\sigma_t\mathbb E_{P^{\operatorname{proj}(u_n)}}\big[\nabla_{x_T}\Phi(X_T)\,\big|\,X = x\big]
\tag{6.76}
$$
</div>

由于 @@MI5c6d61746863616c204c5f7b52414d7d@@ 就是把目标设为 @@MI5c6f70657261746f726e616d657b70726f6a7d28755f6e29@@ 的 @@MI5c6d61746863616c204c5f7b414d7d@@，我们同样应用 (6.65)，把在 @@MI5c6f70657261746f726e616d657b70726f6a7d28755f6e29@@ 处取值的 @@MI5c6d61746863616c204c5f7b414d7d@@ 泛函导数写成：

<div class="math-block">
$$
\begin{aligned}
\frac{\delta}{\delta u}\mathcal L_{AM}(\operatorname{proj}(u_n)) &= \operatorname{proj}(u_n) + \underbrace{\sigma_t\mathbb E_{P^{\operatorname{proj}(u_n)}}[\nabla_{x_T}\Phi(X_T)\mid X = x]}_{=:\,u_{n+1}}\\
&= \operatorname{proj}(u_n) - \frac{\delta}{\delta u}\mathcal L_{AM}(\operatorname{proj}(u_n))\\
u_{n+1}(x,t) &= \operatorname{proj}(u_n) - \frac{\delta}{\delta u}\mathcal L_{AM}(\operatorname{proj}(u_n))
\end{aligned}
\tag{6.77}
$$
</div>

这就完成了命题中 (6.73) 的证明。

**第 3 步：adjoint sampling 迭代的不动点。** 现在我们要证明：@@MI75@@ 是 adjoint sampling 的不动点即 @@MI75203d205c6f70657261746f726e616d657b70726f6a7d287529@@，当且仅当 @@MI75@@ 是（Lean AM 目标）的临界点；由命题 6.9 这又蕴含 @@MI75203d20755e5c73746172@@。

首先证明 @@MI75203d205c6f70657261746f726e616d657b70726f6a7d287529205c52696768746172726f772075203d20755e5c73746172@@。假设 @@MI75203d205c6f70657261746f726e616d657b70726f6a7d287529@@。由 (6.73) 有 @@MI5c667261637b5c64656c74617d7b5c64656c746120757d5c6d61746863616c204c5f7b414d7d285c6f70657261746f726e616d657b70726f6a7d28752929203d205c667261637b5c64656c74617d7b5c64656c746120757d5c6d61746863616c204c5f7b414d7d287529203d2030@@。这意味着 @@MI75@@ 是 @@MI5c6d61746863616c204c5f7b414d7d@@ 的临界点；由命题 6.9，@@MI75@@ 唯一且等于最优控制 @@MI75203d20755e5c73746172@@。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_18.webp" alt="图 18" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 18</span>基于 adjoint matching 的 Schrödinger 桥。Adjoint matching 通过在以下两者之间交替来学习 Schrödinger 桥：用 adjoint matching 损失优化前向半桥的 @@MI7528782c7429@@，以及用 corrector matching 损失优化后向半桥的 @@MI5c686174205a5f5428585f5429@@。</figcaption>
</figure>

接下来证明 @@MI75203d20755e5c73746172205c52696768746172726f772075203d205c6f70657261746f726e616d657b70726f6a7d287529@@。假设 @@MI75203d20755e5c73746172@@。那么由命题 6.9 已知 @@MI75203d20755e5c73746172@@。又因为按定义 @@MI755e5c73746172@@ 生成的是投影的最优目标 @@MI505e5c7374617228585f7b303a547d29203d205c70695f5428585f54295128585f7b303a547d29@@，投影到 @@MI505e5c73746172@@ 会得到它自身，所以 @@MI755e5c73746172203d205c6f70657261746f726e616d657b70726f6a7d28755e5c7374617229@@。@@MI5c737175617265@@

adjoint sampling（Box 6.5）提供了一种有理论依据且计算高效的方法来获得最优控制 @@MI755e5c73746172@@，其前提是参考动力学下的后验容易采样，即 @@MI585f745c73696d20515f7b745c6d696420547d285c63646f745c6d696420585f5429@@；例如 @@MI66203a3d2030@@ 且初始分布为零处的 Dirac delta @@MI5c70695f30203a3d205c64656c74615f30@@ 的线性布朗运动情形。然而，它对 Dirac delta 先验的限制，使它无法用于具有 informative prior 的更一般设定，例如高斯先验或任务特定的先验。

此外，adjoint matching 还要求参考过程是 memoryless 的，使 @@MI28585f302c585f5429@@ 的联合分布可以分解为 @@MI5128585f302c585f5429203d20715f3028585f3029715f5428585f5429@@。这是为了避免 Box 3.1 中所述的初始值函数偏置：命题 3.9 导出的最优联合分布 @@MI505e5c7374617228585f302c585f5429@@ 依赖不可处理的初始值函数 @@MI565f3028585f3029@@：

<div class="math-block">
$$
P^\star(X_0,X_T) = Q(X_0,X_T)e^{-\Phi(X_T)+V_0(X_0)}
\tag{6.78}
$$
</div>

虽然利用 memoryless 的参考漂移保证了采样路径能生成真实的目标分布 @@MI5c70695f54@@，但它阻止了为采样复杂目标分布而使用信息更丰富的先验分布，并且关键地排除了所有这样的任务：其目标是在分布之间映射，而不仅仅是采样自某个目标分布。这促使我们使用第 3.2 节引入的（SB-SOC 目标），它利用了由下式定义的 SB 势 @@MI285c7661727068692c5c6861745c76617270686929@@：

<div class="math-block">
$$
u^\star(x,t) = -\sigma_t\nabla\log\varphi_t(x),\qquad p^\star_t(x) = \varphi_t(x)\hat\varphi_t(x)
\qquad\text{(SB Optimality)}
$$
</div>

其中

<div class="math-block">
$$
\begin{cases}
\varphi_t(x) = \displaystyle\int_{\mathbb R^d} Q_{T\mid t}(y\mid x)\varphi_T(y)dy, & \pi_0(x) = \varphi_0(x)\hat\varphi_0(x)\\[4pt]
\hat\varphi_t(x) = \displaystyle\int_{\mathbb R^d} Q_{t\mid 0}(x\mid y)\hat\varphi_0(y)dy, & \pi_T(x) = \varphi_T(x)\hat\varphi_T(x)
\end{cases}
$$
</div>

利用这些方程，我们可以把 @@MI5c6d61746863616c204c5f7b5c746578747b73696d706c652d414d7d7d@@（Simplified AM 目标）中的终端代价替换为（SB 终端代价）中给出的定义

<div class="math-block">
$$
\nabla\Phi(x) = \nabla\log\frac{\hat\varphi_T(x)}{\pi_T(x)} = \nabla\log\hat\varphi_T(x) - \nabla\log\pi_T(x)
$$
</div>

从而得到 Schrödinger 桥 adjoint matching（SB-AM）损失。

**定义 6.11**（Schrödinger 桥 adjoint matching 目标）。求解（SB-SOC 目标）的 Schrödinger 桥 adjoint matching（SB-AM）损失定义为：

<div class="math-block">
$$
\mathcal L_{SB\text{-}AM}(u) := \mathbb E_{X_{0:T}\sim P^{\bar u}}\Big[\frac12\int_0^T\big\|u(X_t,t) + \sigma_t\big(\nabla_{x_T}\log\hat\varphi_T(X_T) - \nabla_{x_T}\log\pi_T(X_T)\big)\big\|^2 dt\Big]
\qquad\text{(SB-AM Objective)}
$$
</div>

其中 @@MI5c6261722075203d205c6f70657261746f726e616d657b73746f70677261647d287529@@ 是不追踪梯度的控制漂移。

为了可处理地计算 @@MI5c6e61626c615f7b785f547d5c6c6f675c6861745c7661727068695f5428785f5429@@，我们定义 bridge-matching 或称 corrector matching 目标（CM），它已被应用于数据驱动问题（Liu et al., 2023b; Shi et al., 2023）与采样问题（Liu et al., 2025）。

**命题 6.12**（corrector matching 目标）。log Schrödinger 桥势的梯度 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f74287829@@ 可以表示为如下 Schrödinger 桥 corrector matching（SB-CM）损失的极小点：

<div class="math-block">
$$
\mathcal L_{SB\text{-}CM}(\hat Z_T) := \mathbb E_{p^\star_{0,T}}\big[\big\|\hat Z_T(X_T) - \nabla_{x_T}\log Q_{T\mid 0}(X_T\mid X_0)\big\|^2\big]
\qquad\text{(Corrector Matching Objective)}
$$
</div>

其中极小点定义了 log 势的后向梯度：

<div class="math-block">
$$
\nabla\log\hat\varphi_T(x) = \hat Z^\star_T = \arg\min_{\hat Z_T}\mathbb E_{p^\star_{0,T}}\big[\big\|\hat Z_T(X_T) - \nabla_{x_T}\log Q_{T\mid 0}(X_T\mid X_0)\big\|^2\big]
\tag{6.79}
$$
</div>

**证明**。从（SB 最优性）中 @@MI5c6861745c7661727068695f74@@ 的定义出发，有：

<div class="math-block">
$$
\begin{aligned}
\nabla\log\hat\varphi_t(x) &= \frac{\nabla\hat\varphi_t(x)}{\hat\varphi_t(x)} = \frac{1}{\hat\varphi_t(x)}\nabla\Big(\int_{\mathbb R^d} Q_{t\mid 0}(x\mid y)\hat\varphi_0(y)dy\Big)\\
&= \frac{1}{\hat\varphi_t(x)}\int_{\mathbb R^d}\nabla Q_{t\mid 0}(x\mid y)\hat\varphi_0(y)dy\\
&= \frac{\varphi_t(x)}{p^\star_t(x)}\int_{\mathbb R^d}\nabla\log Q_{t\mid 0}(x\mid y)\,Q_{t\mid 0}(x\mid y)\hat\varphi_0(y)dy
\end{aligned}
\tag{6.80}
$$
</div>

回顾（SB-SOC 联合密度）：任意两个时刻 @@MI735c6c652074@@ 之间的联合密度为 @@MI705e5c737461725f7b732c747d28792c7829203d205128585f73203d20795c6d696420585f74203d2078295c6861745c7661727068695f732879295c7661727068695f74287829@@，我们注意到可以替换高亮项，得到：

<div class="math-block">
$$
\begin{aligned}
\nabla\log\hat\varphi_t(x) &= \int_{\mathbb R^d}\nabla\log Q_{t\mid 0}(x\mid y)\underbrace{\frac{1}{p^\star_t(x)}Q_{t\mid 0}(x\mid y)\hat\varphi_0(y)\varphi_t(x)}_{=:\,p^\star_{0,t}(y,x)}dy\\
&= \int_{\mathbb R^d}\nabla\log Q_{t\mid 0}(x\mid y)\underbrace{\frac{p^\star_{0,t}(y,x)}{p^\star_t(x)}}_{=\,p^\star_{0\mid t}(y\mid x)}dy\\
&= \int_{\mathbb R^d}\nabla\log Q_{t\mid 0}(x\mid y)\,p^\star_{0\mid t}(y\mid x)dy = \mathbb E_{p^\star_{0,t}}\big[\nabla\log Q_{t\mid 0}(X_t\mid X_0)\,\big|\,X_t = x\big]
\end{aligned}
\tag{6.81}
$$
</div>

这可以改写为一个回归目标：取配对 @@MI28585f302c585f74295c73696d20705e5c737461725f7b302c747d@@，极小化参数化函数 @@MI5c686174205a5f742878293a5c6d617468626220525e645c74696d65735b302c545d5c746f5c6d617468626220525e64@@ 的平方损失：

<div class="math-block">
$$
\hat Z^\star_t := \arg\min_{h_t}\mathbb E_{p^\star_{0,t}}\big[\big\|\hat Z_t(X_t) - \nabla\log Q_{t\mid 0}(X_t\mid X_0)\big\|^2\big]
\tag{6.82}
$$
</div>

其中极小点与真实 log 势一致，即 @@MI5c686174205a5e5c737461725f74287829203d205c6e61626c615c6c6f675c6861745c7661727068695f74287829@@。对 @@MI74203d2054@@，我们得到出现在 @@MI5c6d61746863616c204c5f7b53425c746578747b2d7d414d7d@@（SB-AM 目标）中的表达式 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f54287829@@：

<div class="math-block">
$$
\hat Z^\star_T := \arg\min_{\hat Z_T}\mathbb E_{p^\star_{0,T}}\big[\big\|\hat Z_T(X_T) - \nabla\log Q_{T\mid 0}(X_T\mid X_0)\big\|^2\big]
\tag{6.83}
$$
</div>

这正是我们为（Corrector Matching 目标）给出的定义。@@MI5c737175617265@@

虽然这为获得优化（SB-AM 目标）所需的 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f54287829@@ 提供了一个具体的变分目标，它需要采样 @@MI28585f302c585f54295c73696d20705e5c737461725f7b302c547d@@。在从能量型分布采样的情形下，我们无法显式获得目标分布 @@MI705e5c737461725f54@@，而这正是 adjoint Schrödinger 桥采样器（Liu et al., 2025）算法所应对的挑战。我们不再从最优联合分布 @@MI705e5c737461725f7b302c547d@@ 中采样配对，而是用冻结控制 @@MI5c6261722075@@ 生成的联合分布 @@MI705e7b5c62617220757d5f7b302c547d@@ 的样本来优化 corrector @@MI5c686174205a5f54@@。然而，用 @@MI5c6d61746863616c204c5f7b53425c746578747b2d7d414d7d@@（SB-AM 目标）优化 @@MI75@@ 也需要计算 @@MI5c6e61626c615f7b785f547d5c6c6f675c6861745c7661727068695f5428585f5429@@，这在参数化变量之间引入了交叉依赖。

这自然催生了一种交替优化方案：在固定 @@MI5c686174205a5f54@@ 参数的情况下训练 @@MI75@@，在固定 @@MI75@@ 参数的情况下优化 @@MI5c686174205a5f54@@。具体而言，我们可以把它解释为优化一对前向与反向 SDE，它们分别由前向时间坐标 @@MI745c696e5b302c545d@@ 下的控制漂移 @@MI75@@、以及反向时间坐标 @@MI73203d20542d745c696e5b302c545d@@ 下的修正项 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f74203d205c6e61626c615c6c6f675c6861745c7661727068695f7b542d737d@@ 刻画：
<div class="math-block">
$$
\mathcal P^u:\quad dX_t = \big(f(X_t,t) + \sigma_t u(X_t,t)\big)dt + \sigma_t\,dB_t,\qquad X_0\sim\pi_0
\tag{6.84}
$$
</div>

<div class="math-block">
$$
\mathcal P^{\hat Z}:\quad d\tilde X_s = \Big[-f(\tilde X_s,s) + \sigma_s^2\nabla\log\hat\varphi_{T-s}(\tilde X_s)\Big]ds + \sigma_s\,dB_s,\qquad \tilde X_0\sim\pi_T
\tag{6.85}
$$
</div>

其中 @@MI5c6861745c7661727068695f7b542d737d@@ 在前向时间坐标下通过（SB 最优性）定义，终端约束为 @@MI5c6e61626c615f7b785f547d5c6c6f675c6861745c7661727068695f5428785f5429203d205c686174205a5f5428785f5429@@。于是，同时优化（SB-AM 目标）与（Corrector Matching 目标）就归结为确定最优对 @@MI28755e5c737461722c5c686174205a5e5c737461725f5429@@，使得前向与反向 SDE 生成的路径测度都与 Schrödinger 桥路径对齐，即 @@MI5c6d61746863616c20505e7b755e5c737461727d203d205c6d61746863616c20505e7b5c686174205a5e5c737461727d203d205c6d61746863616c20505e5c73746172@@。

事实上，交替优化方案确实能达到这一目标。下面我们通过证明以下两点来展示它：优化（SB-AM 目标）生成最优的前向半桥（命题 6.13），而优化（Corrector Matching 目标）从终端约束出发生成最优的后向半桥（命题 6.14）。

**命题 6.13**（adjoint matching 求解前向 Schrödinger 桥（Liu et al. (2025) 中的 Theorem 4.1））。考虑在第 @@MI6b@@ 次迭代时关于控制漂移 @@MI755e7b286b297d@@ 优化（SB-AM 目标），则控制 @@MI5c6d61746863616c20505e7b755e7b286b297d7d@@ 生成的路径测度求解如下由初始边缘约束 @@MI705f30203d205c70695f30@@ 定义的前向半桥：

<div class="math-block">
$$
\mathcal P^{u^{(k)}} = \arg\min_{\mathcal P^u}\big\{KL(\mathcal P^u\|\mathcal P^{\hat Z});\ \mathcal P^u_0 = \pi_0\big\}
\tag{6.86}
$$
</div>

其中 @@MI5c6d61746863616c20505e7b5c686174205a7d@@ 是 (6.85) 中定义的时间反演 SDE 所生成的路径测度。

**证明**。本证明的目标是展示：用上一次迭代的 corrector @@MI5c686174205a5e7b286b2d31297d5f54@@ 优化控制漂移 @@MI755e7b286b297d@@，求解的是与 @@MI5c686174205a5e7b286b2d31297d5f54@@ 生成的反向时间动力学在 KL 散度意义下最近的前向半桥。为此，我们先定义与 @@MI5c686174205a5e7b286b2d31297d5f54@@ 所诱导的反向时间 SDE 对应的前向时间动力学；然后应用 Itô 微积分把变分 KL 目标写成 Itô 积分，从而把前向半桥匹配目标化简为（SB-AM 目标）。在整个证明中，我们把 @@MI5c686174205a5e7b286b2d31297d5f54@@ 诱导的密度记为 @@MI705e7b5c686174205a7d205c657175697620705e7b5c686174205a5e7b286b2d31297d7d@@，并把生成梯度场 @@MI5c686174205a203d205c6e61626c615c6c6f675c686174207a5f54@@ 的势记为 @@MI5c686174207a5f54@@（见脚注 28）。

**第 1 步：由后向动力学定义前向 SDE。** 由于 corrector @@MI685e7b286b2d31297d@@ 沿时间坐标 @@MI73203d20542d74@@ 通过 (6.85) 定义了反向时间动力学，我们可以用（时间反演公式）写出 @@MI74@@ 处对应的前向时间动力学，得到：

<div class="math-block">
$$
\mathcal P^{\hat Z}:\quad dX_t = \Big[f(X_t,t) - \sigma_t^2\nabla\log\hat\varphi_t(X_t) + \sigma_t^2\underbrace{\nabla\log p^{\hat Z}_t(X_t)}_{(\star)}\Big]dt + \sigma_t\,dB_t,\qquad X_T\sim\pi_T
\tag{6.87}
$$
</div>

> 脚注 28：势 @@MI5c686174207a5f54@@ 并不是实践中真正学到的量，但它为“由学到的梯度场 @@MI5c686174205a5f54@@ 诱导的动力学”的终端约束提供了一个有用的记号。

（Corrector Matching 目标）旨在把 @@MI5c6d61746863616c20505e7b5c686174205a7d@@ 与由某个控制漂移 @@MI75@@ 诱导的路径测度相匹配，后者由如下前向时间 SDE 定义：

<div class="math-block">
$$
\mathcal P^u:\quad dX_t = \big(f(X_t,t) + \sigma_t\underbrace{u(X_t,t)}_{(\diamond)}\big)dt + \sigma_t\,dB_t,\qquad X_0\sim\pi_0
\tag{6.88}
$$
</div>

它极小化到 @@MI5c6d61746863616c20505e7b5c686174205a7d@@ 的 KL 散度。利用第 2.6 节中由 Girsanov 定理导出的 KL 散度，把 @@MI285c6469616d6f6e6429@@ 与 @@MI285c7374617229@@ 匹配可展开为：

<div class="math-block">
$$
KL(\mathcal P^u\|\mathcal P^{\hat Z}) = \mathbb E_{X^u_{0:T}\sim \mathcal P^u}\Big[\int_0^T\frac12\big\|u(X^u_t,t) + \sigma_t\big(\nabla\log\hat\varphi_t(X^u_t) - \nabla\log p^{\hat Z}_t(X^u_t)\big)\big\|^2 dt\Big]
\tag{6.89}
$$
</div>

它依赖梯度项 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f7428585f7429@@ 与 @@MI5c6e61626c615c6c6f6720705e7b5c686174205a7d5f7428585f7429@@ 的积分。由于我们知道 Itô 积分等于边界条件之差，可以用 Itô 微积分改写该目标。

**第 2 步：应用 Itô 微积分化简积分。** 为展开梯度项，我们可以对由 @@MI5c6c6f675c6861745c7661727068695f7428585e755f7429@@ 与 @@MI5c6c6f6720705e7b5c686174205a7d5f7428585e755f7429@@ 定义的 Itô 过程应用（Itô 公式）——它们包含所需的梯度项。由于 KL 散度 (6.89) 是关于 @@MI5c6d61746863616c20505e75@@ 的，底层 Itô 过程遵循 (6.88) 中的 SDE，我们把它记为 @@MI28585e755f74295f7b745c696e5b302c545d7d@@。首先，对 @@MI5c6c6f675c6861745c7661727068695f7428585e755f7429@@，有：

<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t(X^u_t) = \Big[&\partial_t\log\hat\varphi_t(X^u_t) + (f+\sigma_t u)(X^u_t,t)^\top\nabla\log\hat\varphi_t(X^u_t)\\
&+ \frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t(X^u_t)\Big]dt + \sigma_t\nabla\log\hat\varphi_t(X^u_t)\,dB_t
\end{aligned}
\tag{6.90}
$$
</div>

为了导出 @@MI5c7061727469616c5f745c6c6f675c6861745c7661727068695f7428585e755f7429@@ 的表达式，我们回忆它遵循确定性的积分 @@MI5c6861745c7661727068695f74287829203d205c696e745f7b5c6d617468626220525e647d20515f7b745c6d696420307d28785c6d69642079295c6861745c7661727068695f302879296479@@，终端条件为 @@MI5c6861745c7661727068695f54203d205c686174207a5f54@@。由第 3.2 节，我们说明：施加于 Markov 过程、由终端约束定义的任何函数都满足（Feynman–Kac 公式）。给定终端约束 @@MI5c6861745c7661727068695f54287829203d205c686174207a5f54287829@@，@@MI5c6861745c7661727068695f74@@ 满足的（Feynman–Kac 公式）为：

<div class="math-block">
$$
\partial_t\hat\varphi_t(x) = -\nabla\cdot(f(x,t)\hat\varphi_t(x)) + \frac{\sigma_t^2}{2}\Delta\hat\varphi_t(x),\qquad \hat\varphi_T(x) = \hat z_T(x)
\tag{6.91}
$$
</div>

为从 (6.91) 得到 @@MI5c7061727469616c5f745c6c6f675c6861745c7661727068695f74@@，我们应用链式法则与散度性质 @@MI5c6e61626c615c63646f7428665c6861745c7661727068695f7429203d20285c6e61626c615c63646f742066295c6861745c7661727068695f74202b20665e5c746f705c6e61626c615c6861745c7661727068695f74@@，得到：

<div class="math-block">
$$
\begin{aligned}
\partial_t\log\hat\varphi_t &= \frac{1}{\hat\varphi_t}\partial_t\hat\varphi_t = \frac{1}{\hat\varphi_t}\Big[-\nabla\cdot(f\hat\varphi_t) + \frac{\sigma_t^2}{2}\Delta\hat\varphi_t\Big]\\
&= -\frac{1}{\hat\varphi_t}\big((\nabla\cdot f)\hat\varphi_t - f^\top\nabla\hat\varphi_t\big) + \frac{\sigma_t^2}{2}\frac{\Delta\hat\varphi_t}{\hat\varphi_t}\\
&= -\nabla\cdot f - f^\top\frac{\nabla\hat\varphi_t}{\hat\varphi_t} + \underbrace{\frac{\sigma_t^2}{2}\frac{\Delta\hat\varphi_t}{\hat\varphi_t}}_{\text{Laplacian trick}}\\
&= -\nabla\cdot f - f^\top\nabla\log\hat\varphi_t + \frac{\sigma_t^2}{2}\big(\Delta\log\hat\varphi_t + \|\nabla\log\hat\varphi_t\|^2\big)
\end{aligned}
\tag{6.92}
$$
</div>

其中最后一个等式来自应用 Laplacian trick（见脚注 29）。最后，把 (6.92) 中 @@MI5c7061727469616c5f745c6c6f675c6861745c7661727068695f74@@ 的表达式代入 (6.90) 并消去同类项，得到：
<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t &= \Big[-\nabla\cdot f - f^\top\nabla\log\hat\varphi_t + \frac{\sigma_t^2}{2}\big(\Delta\log\hat\varphi_t + \|\nabla\log\hat\varphi_t\|^2\big) + (f+\sigma_t u)^\top\nabla\log\hat\varphi_t + \frac{\sigma_t^2}{2}\Delta\log\hat\varphi_t\Big]dt\\
&\quad + \sigma_t\nabla\log\hat\varphi_t\,dB_t\\
&= \Big[-\nabla\cdot f + \frac{\sigma_t^2}{2}\|\nabla\log\hat\varphi_t\|^2 + (\sigma_t u)^\top\nabla\log\hat\varphi_t + \sigma_t^2\Delta\log\hat\varphi_t\Big]dt + \sigma_t\nabla\log\hat\varphi_t\,dB_t
\end{aligned}
\qquad\text{(log }\hat\varphi\text{-SDE)}
$$
</div>

> 脚注 29：Laplacian trick 的推导为
>
> $$
> \Delta\hat\varphi_t = \nabla\cdot\nabla\hat\varphi_t = \nabla\cdot(\hat\varphi_t\nabla\log\hat\varphi_t) = \nabla\hat\varphi_t\cdot\nabla\log\hat\varphi_t + \hat\varphi_t\Delta\log\hat\varphi_t = \hat\varphi_t\Big(\frac{\nabla\hat\varphi_t}{\hat\varphi_t}\cdot\nabla\log\hat\varphi_t + \Delta\log\hat\varphi_t\Big) = \hat\varphi_t\big(\|\nabla\log\hat\varphi_t\|^2 + \Delta\log\hat\varphi_t\big)
> $$
接下来，我们对 @@MI5c7061727469616c5f745c6c6f6720705e7b5c686174205a7d5f7428585e755f7429@@ 应用 Itô 公式：

<div class="math-block">
$$
\begin{aligned}
d\log p^{\hat Z}_t(X^u_t) = \Big[&\partial_t\log p^{\hat Z}_t(X^u_t) + (f+\sigma_t u)(X^u_t,t)^\top\nabla\log p^{\hat Z}_t(X^u_t)\\
&+ \frac{\sigma_t^2}{2}\Delta\log p^{\hat Z}_t(X^u_t)\Big]dt + \sigma_t\nabla\log p^{\hat Z}_t(X^u_t)\,dB_t
\end{aligned}
\tag{6.93}
$$
</div>

这一情形下，由于 @@MI705e7b5c686174205a7d5f7428585e755f7429@@ 由前向时间 SDE (6.87) 定义，我们可以用（Fokker–Planck 方程）写出密度的时间演化 @@MI5c7061727469616c5f7420705e7b5c686174205a7d5f7428585e755f7429@@：

<div class="math-block">
$$
\begin{aligned}
\partial_t p^{\hat Z}_t &= -\nabla\cdot\Big(\underbrace{\big(f - \sigma_t^2\nabla\log\hat\varphi_t + \sigma_t^2\nabla\log p^{\hat Z}_t\big)}_{\text{drift of the SDE (6.87)}}p^{\hat Z}_t\Big) + \frac{\sigma_t^2}{2}\Delta p^{\hat Z}_t\\
&= -\nabla\cdot\big((f - \sigma_t^2\nabla\log\hat\varphi_t)p^{\hat Z}_t\big) - \nabla\cdot\Big(\sigma_t^2 p^{\hat Z}_t\underbrace{\nabla\log p^{\hat Z}_t}_{=\,\nabla p^{\hat Z}_t}\Big) + \frac{\sigma_t^2}{2}\Delta p^{\hat Z}_t\\
&= -\nabla\cdot\big((f - \sigma_t^2\nabla\log\hat\varphi_t)p^{\hat Z}_t\big) - \underbrace{\sigma_t^2\nabla\cdot(\nabla p^{\hat Z}_t)}_{=\,\Delta p^{\hat Z}_t} + \frac{\sigma_t^2}{2}\Delta p^{\hat Z}_t\\
&= -\nabla\cdot\big((f - \sigma_t^2\nabla\log\hat\varphi_t)p^{\hat Z}_t\big) - \frac{\sigma_t^2}{2}\Delta p^{\hat Z}_t
\end{aligned}
\tag{6.94}
$$
</div>

然后，应用链式法则，由 (6.94) 表达 @@MI5c7061727469616c5f745c6c6f6720705e7b5c686174205a7d5f74287829@@：

<div class="math-block">
$$
\begin{aligned}
\partial_t\log p^{\hat Z}_t &= \frac{1}{p^{\hat Z}_t}\partial_t p^{\hat Z}_t = \frac{1}{p^{\hat Z}_t}\Big[-\nabla\cdot\big((f - \sigma_t^2\nabla\log\hat\varphi_t)p^{\hat Z}_t\big) - \frac{\sigma_t^2}{2}\Delta p^{\hat Z}_t\Big]\\
&= -\frac{1}{p^{\hat Z}_t}\Big(p^{\hat Z}_t\nabla\cdot(f-\sigma_t^2\nabla\log\hat\varphi_t) + (f-\sigma_t^2\nabla\log\hat\varphi_t)^\top\nabla p^{\hat Z}_t\Big) - \frac{\sigma_t^2}{2}\frac{\Delta p^{\hat Z}_t}{p^{\hat Z}_t}\\
&= -\nabla\cdot(f-\sigma_t^2\nabla\log\hat\varphi_t) - (f-\sigma_t^2\nabla\log\hat\varphi_t)^\top\frac{\nabla p^{\hat Z}_t}{p^{\hat Z}_t} - \underbrace{\frac{\sigma_t^2}{2}\frac{\Delta p^{\hat Z}_t}{p^{\hat Z}_t}}_{\text{Laplacian trick}}\\
&= -\nabla\cdot f + \sigma_t^2\Delta\log\hat\varphi_t - (f-\sigma_t^2\nabla\log\hat\varphi_t)^\top\nabla\log p^{\hat Z}_t - \frac{\sigma_t^2}{2}\big(\Delta\log p^{\hat Z}_t + \|\nabla\log p^{\hat Z}_t\|^2\big)
\end{aligned}
\tag{6.95}
$$
</div>

最后，把 (6.95) 中 @@MI5c7061727469616c5f745c6c6f6720705e7b5c686174205a7d5f74@@ 的表达式代入 (6.93) 并消去同类项，得到：

<div class="math-block">
$$
\begin{aligned}
d\log p^{\hat Z}_t &= \Big[-\nabla\cdot f + \sigma_t^2\Delta\log\hat\varphi_t - (f-\sigma_t^2\nabla\log\hat\varphi_t)^\top\nabla\log p^{\hat Z}_t - \frac{\sigma_t^2}{2}\big(\Delta\log p^{\hat Z}_t + \|\nabla\log p^{\hat Z}_t\|^2\big)\\
&\qquad\quad + (f+\sigma_t u)^\top\nabla\log p^{\hat Z}_t + \frac{\sigma_t^2}{2}\Delta\log p^{\hat Z}_t\Big]dt + \sigma_t\nabla\log p^{\hat Z}_t\,dB_t\\
&= \Big[-\nabla\cdot f + \sigma_t^2\Delta\log\hat\varphi_t + \sigma_t^2\nabla\log\hat\varphi_t^\top\nabla\log p^{\hat Z}_t - \frac{\sigma_t^2}{2}\|\nabla\log p^{\hat Z}_t\|^2 + (\sigma_t u)^\top\nabla\log p^{\hat Z}_t\Big]dt\\
&\qquad + \sigma_t\nabla\log p^{\hat Z}_t\,dB_t
\end{aligned}
\qquad\text{(log }p^{\hat Z}_t\text{-SDE)}
$$
</div>

观察到（log @@MI5c6861745c766172706869@@-SDE）与（log @@MI705e7b5c686174205a7d5f74@@-SDE）有若干相同的项，把（log @@MI705e7b5c686174205a7d5f74@@-SDE）从（log @@MI5c6861745c766172706869@@-SDE）中减去即可抵消它们：
<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t - d\log p^{\hat Z}_t &= \Big[-\nabla\cdot f + \frac{\sigma_t^2}{2}\|\nabla\log\hat\varphi_t\|^2 + (\sigma_t u)^\top\nabla\log\hat\varphi_t + \sigma_t^2\Delta\log\hat\varphi_t\Big]dt + \sigma_t\nabla\log\hat\varphi_t\,dB_t\\
&\quad - \Big[-\nabla\cdot f + \sigma_t^2\Delta\log\hat\varphi_t + \sigma_t^2\nabla\log\hat\varphi_t^\top\nabla\log p^{\hat Z}_t - \frac{\sigma_t^2}{2}\|\nabla\log p^{\hat Z}_t\|^2 + (\sigma_t u)^\top\nabla\log p^{\hat Z}_t\Big]dt\\
&\qquad + \sigma_t\nabla\log p^{\hat Z}_t\,dB_t\\
&= \Big[(\sigma_t u)^\top(\nabla\log\hat\varphi_t - \nabla\log p^{\hat Z}_t) + \frac{\sigma_t^2}{2}\|\nabla\log\hat\varphi_t\|^2 + \frac{\sigma_t^2}{2}\|\nabla\log p^{\hat Z}_t\|^2 + \sigma_t^2\nabla\log\hat\varphi_t^\top\nabla\log p^{\hat Z}_t\Big]dt\\
&\quad + \sigma_t\nabla\log\hat\varphi_t\,p^{\hat Z}_t\,dB_t
\end{aligned}
\tag{6.96}
$$
</div>

其中括号内的项几乎就是 @@MI75202b205c6e61626c615c6c6f675c6861745c7661727068695f74202d205c6e61626c615c6c6f6720705e7b5c686174205a7d5f74@@ 的完全平方。补上 @@MI5c6672616331325c7c755c7c5e32@@ 配方，得到：

<div class="math-block">
$$
\begin{aligned}
d\log\hat\varphi_t - d\log p^{\hat Z}_t &= \underbrace{\Big[\frac12\big\|u + \nabla\log\hat\varphi_t - \nabla\log p^{\hat Z}_t\big\|^2\Big]dt}_{\text{matches the KL divergence objective}} - \frac12\|u\|^2 dt + \sigma_t\nabla\log\hat\varphi_t\,p^{\hat Z}_t\,dB_t\\
\Big[\frac12\big\|u + \nabla\log\hat\varphi_t - \nabla\log p^{\hat Z}_t\big\|^2\Big]dt &= \frac12\|u\|^2 dt + d\log\hat\varphi_t - d\log p^{\hat Z}_t - \sigma_t\nabla\log\hat\varphi_t\,p^{\hat Z}_t\,dB_t
\end{aligned}
\tag{6.97}
$$
</div>

它恢复出我们 KL 散度目标中的被积函数。

**第 3 步：改写 KL 散度。** 利用 (6.97)，我们可以把 (6.89) 中的 KL 散度目标改写为：

<div class="math-block">
$$
\begin{aligned}
KL(\mathcal P^u\|\mathcal P^{\hat Z}) &= \mathbb E_{X^u_{0:T}\sim \mathcal P^u}\Big[\int_0^T\Big(\frac12\|u(X^u_t,t)\|^2 + d\log\hat\varphi_t(X^u_t) - d\log p^{\hat Z}_t(X^u_t)\Big)dt - \underbrace{\int_0^T\sigma_t\nabla\log\hat\varphi_t(X^u_t)\,p^{\hat Z}_t(X^u_t)\,dB_t}_{=\,0\ \text{(Itô integral)}}\Big]\\
&= \mathbb E_{X^u_{0:T}\sim \mathcal P^u}\Big[\frac12\|u(X^u_t,t)\|^2 dt + \underbrace{\int_0^T d\log\hat\varphi_t(X^u_t)}_{\log\hat\varphi_T - \log\hat\varphi_0} - \underbrace{\int_0^T d\log p^{\hat Z}_t(X^u_t)}_{\log p^{\hat Z}_T - \log p^{\hat Z}_0}\Big]\\
&= \mathbb E_{X^u_{0:T}\sim \mathcal P^u}\Big[\frac12\|u(X^u_t,t)\|^2 dt + \log\frac{\hat\varphi_T(X^u_T)}{p^{\hat Z}_T(X^u_T)} - \underbrace{\log\frac{\hat\varphi_0(X^u_0)}{p^{\hat Z}_0(X^u_0)}}_{\text{constant}}\Big]
\end{aligned}
\tag{6.98}
$$
</div>

其中依赖 @@MI585e755f30@@ 的项关于 @@MI75@@ 是常数，因为我们把初始分布固定在 @@MI585f305c73696d5c70695f30@@。因此，把 @@MI5c6861745c7661727068695f54203d205c686174207a5e7b286b2d31297d5f54@@ 代入目标，有：

<div class="math-block">
$$
KL(\mathcal P^u\|\mathcal P^{\hat Z}) = \mathbb E_{X_{0:T}\sim \mathcal P^u}\Big[\frac12\|u(X_t,t)\|^2 dt + \log\frac{\hat z^{(k-1)}_T(X_T)}{\pi_T(X_T)} + \text{const}\Big]
\tag{6.99}
$$
</div>

它与（SB-AM 目标）相差一个加性常数，因此我们断定：由极小化（SB-AM 目标）得到的控制 @@MI755e7b286b297d@@，求解的是极小化 @@MI4b4c285c6d61746863616c20505e755c7c5c6d61746863616c20505e7b5c686174205a7d29@@ 的前向半桥。@@MI5c737175617265@@

然而，我们已在 (3.1) 中说明：对任意先验分布与参考漂移求解前向半桥会导致目标分布的不匹配——这正是定义（Corrector Matching 目标）、把终端代价取为 @@MI5c506869287829203a3d205c6c6f675c667261637b5c6861745c7661727068695f542878297d7b5c70695f542878297d@@ 的动机所在。

如第 3.2 节所示，这样定义终端代价可以证明地消除初始值偏置；我们还可以进一步证明：通过优化（Corrector Matching 目标），可以得到最优的 corrector @@MI5c686174205a5e7b286b297d5f54@@，它诱导的后向半桥在 KL 意义下最接近由任意控制 @@MI75@@ 定义的前向动力学，同时修正终端分布 @@MI5c70695f54@@ 处产生的偏置。

**命题 6.14**（corrector matching 求解后向 Schrödinger 桥（Liu et al. (2025) 中的 Theorem 4.2））。考虑用第 @@MI6b@@ 次迭代的控制漂移 @@MI755e7b286b297d@@ 优化（Corrector Matching 目标），则由 corrector @@MI5c686174205a5e7b286b297d5f54@@ 生成的路径测度求解如下由终端约束 @@MI705f54203d205c70695f54@@ 定义的后向半桥：

<div class="math-block">
$$
\mathcal P^{\hat Z} = \arg\min_{\mathcal P^{\hat Z}}\big\{KL(\mathcal P^{u^{(k)}}\|\mathcal P):\ p^{\hat Z}_T = \pi_T\big\}
\tag{6.100}
$$
</div>

其中 @@MI5c6d61746863616c20505e7b755e7b286b297d7d@@ 是由 (6.84) 中定义的第 @@MI6b@@ 次迭代所学控制生成的路径测度。

**证明**。本证明从定义为算法的第 @@MI6b@@ 次迭代中 @@MI755e7b286b297d@@ 所生成前向半桥的时间反演开始，然后证明：优化（Corrector Matching 目标）得到满足终端约束的最优反向时间动力学。

**第 1 步：前向受控 SDE 的时间反演。** 给定优化算法当前迭代的控制漂移 @@MI755e7b286b297d@@，我们可以用（时间反演公式）沿反向时间坐标 @@MI73203a3d20542d74@@ 定义相应的后向 SDE，得到：

<div class="math-block">
$$
\mathcal P^{u^{(k)}}:\quad d\tilde X_s = \Big(-f(\tilde X_s,s) - \sigma_s u^{(k)}(\tilde X_s,s) + \sigma_s^2\nabla\log p^{u^{(k)}}_s(\tilde X_s)\Big)ds + \sigma_s\,dB_s,\qquad \tilde X_0\sim\pi_T
\tag{6.101}
$$
</div>

其中高亮项由控制 @@MI755e7b286b297d@@ 定义。由于我们已在命题 6.13 中证明 @@MI755e7b286b297d@@ 求解前向半桥，它满足如下 SB 方程：

<div class="math-block">
$$
u^{(k)}_t(x,t) = \sigma_t\nabla\log\varphi_t(x),\qquad
\begin{cases}
\varphi_t(x) = \displaystyle\int_{\mathbb R^d} Q_{T\mid t}(y\mid x)\varphi_T(y)dy, & \pi_0(x) = \varphi_0(x)\hat\varphi_0(x)\\[4pt]
\hat\varphi_t(x) = \displaystyle\int_{\mathbb R^d} Q_{t\mid 0}(x\mid y)\hat\varphi_0(y)dy, & p^{u^{(k)}}_T(x) = \varphi_T(x)\hat\varphi_T(x)
\end{cases}
\tag{6.102}
$$
</div>

但它未必满足终端约束 @@MI705e5c737461725f54203d205c70695f54@@。（Corrector Matching 目标）的目的，就是生成这样一个后向半桥：它极小化与前向半桥的散度，同时把终端边缘约束为 @@MI705e7b5c686174205a7d5f54203d205c70695f54@@。

**第 2 步：导出匹配目标。** 为此，我们想把某个任意的控制 @@MI7628585f732c7329@@ 匹配到 (6.101) 中前向半桥的时间反演，其中初始状态 @@MI5c74696c646520585f305c73696d5c70695f54@@ 从目标边缘 @@MI5c70695f54@@ 中采样。为了把匹配损失定义为 KL 散度，令 @@MI7628782c7329@@ 为任意控制漂移，它定义初始化为 @@MI5c70695f54@@ 的反向时间 SDE：

<div class="math-block">
$$
\mathcal P^v:\quad d\tilde X_s = \big(-f(\tilde X_s,s) + \sigma_s v(\tilde X_s,s)\big)ds + \sigma_s\,dB_s,\qquad \tilde X_0\sim\pi_T
\tag{6.103}
$$
</div>

<div class="math-block">
$$
\mathcal P^{u^{(k)}}:\quad d\tilde X_s = \Big(-f(\tilde X_s,s) + \sigma_s\big(-\sigma_s\nabla\log\varphi_s(\tilde X_s) + \sigma_s\nabla\log p^{u^{(k)}}_s(\tilde X_s)\big)\Big)ds + \sigma_s\,dB_s,\qquad \tilde X_0\sim p^{u^{(k)}}_T
\tag{6.104}
$$
</div>

我们将证明，它与最优时极小化（Corrector Matching 目标）所得的结果相匹配。现在，按第 2.6 节展开 KL 散度 @@MI4b4c285c6d61746863616c20505e7b755e7b286b297d7d5c7c5c6d61746863616c20505e7629@@，有：

<div class="math-block">
$$
KL(\mathcal P^{u^{(k)}}\|\mathcal P^v) = \mathbb E_{X_{0:T}\sim \mathcal P^{u^{(k)}}}\Big[\int_0^T\frac12\big\|\big(-\sigma_s\nabla\log\varphi_s(\tilde X_s) + \sigma_s\nabla\log p^{u^{(k)}}_s(\tilde X_s)\big) - v(\tilde X_s,s)\big\|^2 ds\Big]
\tag{6.105}
$$
</div>

极小化 (6.105)，对所有的 @@MI28782c7329@@ 给出 @@MI7628782c7329@@ 的如下表达式：

<div class="math-block">
$$
v^\star(x,s) = -\sigma_s\nabla\log\varphi_{T-s}(x) + \sigma_s\nabla\log p^{u^{(k)}}_s(x) = \sigma_s\nabla\log\underbrace{\frac{\varphi_s(x)}{p^{u^{(k)}}_s(x)}}_{=\,\hat\varphi_{T-s}(x)} = \sigma_s\nabla\log\hat\varphi_{T-s}(x)
\tag{6.106}
$$
</div>

其中我们使用了（SB 最优性）所定义的 @@MI705e7b755e7b286b297d7d5f74287829203d205c7661727068695f742878295c6861745c7661727068695f74287829@@。把该表达式代入 (6.103) 中的后向路径测度 @@MI5c6d61746863616c20505e76@@，得到最优半桥由如下 SDE 生成：

<div class="math-block">
$$
d\tilde X_s = \big(-f(\tilde X_s,s) + \sigma_s^2\nabla\log\hat\varphi_{T-s}(\tilde X_s)\big)ds + \sigma_s\,dB_s,\qquad \hat\varphi_T = \frac{p^{u^{(k)}}_T}{\varphi_T}
\tag{6.107}
$$
</div>

它完全由终端条件 @@MI5c6861745c7661727068695f54203d205c667261637b705e7b755e7b286b297d7d5f547d7b5c7661727068695f547d@@ 刻画，而 @@MI5c6861745c7661727068695f7b542d737d@@ 可由（SB 最优性）定义。由命题 6.12 可知，给定最优 SB 密度 @@MI705e5c737461725f74@@ 时，优化（Corrector Matching 目标）给出 @@MI5c686174205a5e7b286b297d5f54203d205c6e61626c615c6c6f675c6861745c7661727068695f54287829@@；因此应用同样的逻辑，我们有：

<div class="math-block">
$$
\hat Z^{(k)}_T := \arg\min_{\hat Z_T}\mathbb E_{p^{u^{(k)}}_{0,T}}\Big[\big\|\hat Z_T(X_T) - \nabla\log Q_{T\mid 0}(X_T\mid X_0)\big\|^2\Big] = \nabla\log\hat\varphi_T
\tag{6.108}
$$
</div>

它通过终端约束给出与最优漂移 @@MI765e5c73746172@@ 相同的后向时间 SDE；于是我们已证明：优化（Corrector Matching 目标）等价于找到最优的反向时间动力学，去修正 SB 前向时间 SDE 使其满足终端约束。@@MI5c737175617265@@

命题 6.13 与命题 6.14 的结果表明：在优化（SB-AM 目标）与优化（Corrector Matching 目标）之间交替，等价于在“求解满足初始边缘的前向 Schrödinger 半桥”与“求解满足目标边缘的后向 Schrödinger 半桥”之间交替。这种交替方案让人回想起第 1.5 节关于 Sinkhorn 算法的讨论，只是现在换用了一个高效的 matching 目标。正如 adjoint matching 算法（Box 6.5）一样，我们可以通过在 replay buffer 的样本上反复优化，来优化（SB-AM 目标）与（Corrector Matching 目标）。

**注记 6.15**（adjoint matching 与 corrector matching 不需要目标样本）。我们强调：优化（SB-AM 目标）与（Corrector Matching 目标）不需要来自 @@MI585f545c73696d5c70695f54@@ 的显式样本——用于计算目标的样本完全来自对 @@MI75@@ 所诱导 SDE 的采样 @@MI28585f302c585f54295c73696d20705e755f7b302c547d@@。对 @@MI5c70695f54@@ 的依赖只出现在计算损失时，此时它作为 @@MI5c70695f54@@ 下的一个概率来计算；而 @@MI5c70695f54@@ 既可以是经验的，也可以是预先定义的势能函数，我们将在第 8.3 节进一步讨论。

在本节中，我们展示了如何把 adjoint state 用作一个高效的变分框架来求解 Schrödinger 桥问题：在对应于前向与后向 Schrödinger 半桥的两个可处理目标之间交替。该方法并不直接在路径测度上优化，而是把问题化归为学习前向控制漂移与后向修正——所用的匹配目标代价低廉，且可以用当前动力学生成的轨迹来评估。这一表述带来若干实际优势：

(i) 它避免了昂贵的 likelihood ratio 或完整的路径空间 KL 计算，代之以容易估计的局部 drift-matching 损失。

(ii) 交替优化天然对应熵正则最优传输中 Sinkhorn 迭代的结构，并提供收敛到最优 SB 控制 @@MI755e5c73746172@@ 的保证。

(iii) corrector matching 目标不需要目标分布的显式样本，因此可用于未知的、基于能量的目标密度。

(iv) 由于这些目标不需要对 SDE 轨迹反向传播，也不需要把整条轨迹保存在内存中，它们可以轻松扩展到高维系统。

这些性质使 adjoint matching 成为在复杂生成建模设定下学习 Schrödinger 桥的一种实用而灵活的方法。

### 6.6 第 6 章结语

在本节中，我们探讨了若干以 Schrödinger 桥（SB）理论为基础的生成建模框架。我们从经典的基于 score 的生成建模范式出发（第 6.1 节），它可以被解读为 SB 表述的一个特例：其中前向过程固定，学习只关注估计反向时间动力学。在这一视角的基础上，我们借助 SB 理论把它推广到受控的前向过程，其中前向与反向控制漂移都可以通过基于似然的训练学到（第 6.2 节）。

接着，我们通过 Iterative Markovian Fitting（IMF）过程与扩散 Schrödinger 桥匹配算法（第 6.3 节）引入了另一种视角，它依托第 4.5 节发展的 Markov 投影与 reciprocal 投影理论。在这一表述中，求解 Schrödinger 桥问题可以理解为在路径空间中执行迭代投影。

为克服前述方法在路径空间中对完整随机轨迹进行优化的局限，我们最后给出了两种以高效 matching 目标学习 Schrödinger 桥的方法：score and flow matching（第 6.4 节）与 adjoint matching（第 6.5 节）。它们局部地优化控制漂移，使生成的轨迹与最优 Schrödinger 桥动力学一致。

总的来说，本节建立了利用 Schrödinger 桥理论的核心生成建模框架背后的直觉。它并非对该领域算法进展的穷尽综述，但应当提供理解一大类现代生成建模技术所需的核心理论基础。

到目前为止，我们一直把注意力限制在连续状态空间，其中数据表示为 @@MI5c6d617468626220525e64@@ 中的连续值向量。本指南贯穿始终的许多思想——包括随机微分方程、路径测度与布朗运动——都需要连续状态空间的结构。这自然引出一个问题：当状态属于有限或可数集合而非连续向量空间时，Schrödinger 桥理论如何推广到离散状态空间？这正是我们在下一节要探讨的问题：

(i) 我们将引入离散状态空间上的随机过程，即连续时间 Markov 链（CTMC），其中 SDE 中的控制漂移在离散状态空间里具有与之对应的形式：转移速率矩阵（transition rate matrix）。

(ii) 虽然离散 Schrödinger 桥问题的结构保持不变，我们还将引入 KL 散度在离散状态空间中的本质差异。这将为“用生成建模求解离散 Schrödinger 桥问题”的讨论提供理论依据，其中的做法会改造前几节发展的若干思想以适应离散状态空间。

这样，我们就把 Schrödinger 桥框架从连续空间上的扩散过程推广到离散状态空间上的跳跃过程，为更广泛的一类生成建模方法奠定基础。

## 第 7 章 从连续状态空间到离散状态空间

在已经建立了理解并构造 Schrödinger 桥所必需的基础之后——在那里，状态是某个状态空间 @@MI5c6d61746863616c20585c73756273657465715c6d617468626220525e64@@ 中的连续隐向量——我们现在把目光转向离散状态空间。在离散状态空间中，状态以「落在某个有限离散状态集合中的概率」的形式存在。我们将看到，离散状态空间中的动力学不再由沿光滑曲线输运状态的速度场来刻画，而是由**转移速率**（transition rates）来刻画，后者描述处于每个状态的概率的瞬时变化。

本节中，我们不以 SDE、而以由速率矩阵定义的**连续时间 Markov 链**（CTMC）来引入离散状态的路径测度（第 7.1 节）。借助 CTMC 的理论，我们定义离散 Schrödinger 桥问题，并把 Radon–Nikodym 导数（RND）与 KL 散度的定义推广到 CTMC（第 7.2 节）。随后，我们分析与连续状态空间情形相镜像的两种离散 SB 问题求解方法：先从随机最优控制表述入手（第 7.3 和 3.2 节），最后以基于 Markov 投影与 reciprocal 投影的迭代 Markov 拟合（Iterative Markovian Fitting）的离散类比收尾（第 7.5 与 7.6 节）。

### 7.1 连续时间 Markov 链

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

### 7.2 离散 Schrödinger 桥问题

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

### 7.3 CTMC 的随机最优控制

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

### 7.4 用随机最优控制的离散 Schrödinger 桥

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

### 7.5 离散 Markov 投影与 reciprocal 投影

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

### 7.6 离散扩散 Schrödinger 桥匹配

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

### 7.7 第 7 章结语

本节引入了连续时间 Markov 链（CTMC）的理论。在离散状态空间 @@MI5c6d61746863616c20583d5c7b312c5c646f74732c645c7d@@ 中为随机过程建模时，它正是随机微分方程的自然类比。在这一设定下，控制漂移的角色由生成元（即转移速率矩阵）@@MI515e755f74@@ 取代，后者支配过程的跳跃动力学。借助这一表示，我们定义了离散 Schrödinger 桥问题：它寻求生成元为 @@MI515e755f74@@ 的受控 CTMC 路径测度 @@MI505e75@@，使其在 KL 散度意义下与生成元为 @@MI515e305f74@@ 的参考路径测度 @@MI51@@ 最接近，同时满足边缘约束 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@。

在这一表述的基础上，我们引入了求解离散 Schrödinger 桥问题的两个框架：随机最优控制（SOC）与迭代 Markov 拟合（IMF）。这两种方法与它们的连续状态对应物相镜像，把受控 SDE 与路径空间投影的思想翻译到由 CTMC 生成元支配的跳跃过程这一设定中。

综合来看，我们已表明 Schrödinger 桥框架可以从连续空间中的扩散过程自然地推广到离散状态空间中的跳跃过程。有了这一理论基础，我们现在已准备好探索本指南中发展出的这些思想如何在实践中应用于解决真实的数据驱动问题与科学问题。在最后一部分，我们考察 Schrödinger 桥生成式建模的若干应用，说明本指南中发展的理论工具如何被用来在多种领域中构造实用的生成模型。

## 第 8 章 Schrödinger 桥生成式建模的应用

Schrödinger 桥虽然可以看作一个统一的框架，涵盖了从去噪扩散到基于分数的生成式建模再到流匹配的相当大一部分生成式建模技术，但仍有若干应用是 Schrödinger 桥框架专门去求解的。本节着重介绍三个突出的应用：基于 Schrödinger 桥的生成式建模的进展在这些应用中带来了有原则且实际有效的解决方案，包括数据翻译（第 8.1 节）、单细胞建模（第 8.2 节）以及高 Boltzmann 能量分布采样（第 8.3 节）。我们的目标并不是对应用做穷尽式的综述，而是说明在结构化分布之间学习熵正则随机路径这一思想如何能够应用于多样的科学与数据驱动问题。

### 8.1 数据翻译

前置知识：第 6.1 节

数据翻译的目标是把样本从一个未知分布变换到另一个未知分布。具体而言，我们聚焦于 image-to-image 翻译：它旨在学习成对图像之间的映射，可用于去模糊、inpainting 和图像编辑等诸多任务，如图 22 所示。在该设定下，源数据集与目标数据集对应于定义在图像空间上的两个概率分布，目标是学习一个变换，把样本从源分布输运到目标分布，同时保留数据的底层结构。

Schrödinger 桥框架为该问题提供了一个有原则的概率表述。给定源分布 @@MI5c70695f30@@ 与目标分布 @@MI5c70695f54@@ 的经验样本，Schrödinger 桥构造连接这两个分布的最可能随机过程，同时保持与参考扩散的接近。桥并不学习个体样本之间的确定性映射，而是定义一个随机输运过程，把源分布中的一张图像变换为目标分布中许多可能的图像。

在许多图像复原任务中，退化图像已经包含关于目标图像的丰富结构信息。Schrödinger 桥不要求从随机噪声开始生成，而是允许生成过程直接从退化图像分布出发，并将其逐渐变换为干净图像分布。

由于数据翻译任务假设样本是成对的，我们可以考虑如下形式的 SB 问题：其中干净分布 @@MI5c70695f543d5c64656c74615f78@@ 是目标数据点（如干净图像）处的 Dirac delta 函数，对应于某种初始样本分布 @@MI785f545c73696d5c70695f54285c63646f745c6d696420785f3029@@（如退化或损坏的图像）。由此得到配对样本的联合分布：

<div class="math-block">
$$
\pi(x_0,x_T)=\pi_0(x_0)\pi(x_T\mid x_0) \tag{8.1}
$$
</div>

给定该联合分布，我们可以定义一种 SB 问题的形式：它从联合数据分布中采样数据对，并学习数据对之间的高斯插值 (Liu et al., 2023b)。

**定义 8.1**（基于 Schrödinger 桥的数据翻译）给定从联合分布 @@MI28785f302c785f54295c73696d5c70695f3028785f30295c70695f5428785f545c6d696420785f3029@@ 中采样的数据对，最优 Schrödinger 桥在中间时刻 @@MI745c696e5b302c545d@@ 的密度取如下高斯形式：

<div class="math-block">
$$
X_t\sim p_t(X_t\mid x_0,x_T)=\mathcal N\big(X_t;\mu_t(x_0,x_T),\Sigma_t\big) \tag{8.2}
$$
</div>

其中 @@MI5c6d755f745c696e5c6d617468626220525e64@@ 是时刻 @@MI74@@ 的条件均值，@@MI5c5369676d615f745c696e5c6d617468626220525e7b645c74696d657320647d@@ 是协方差矩阵。图像复原中所采用的一种参数化 (Liu et al., 2023b) 定义 @@MI5c7369676d615f745c696e5c6d61746862622052@@ 为前向时间上累积的方差、@@MI5c6261725c7369676d615f745c696e5c6d61746862622052@@ 为反向时间坐标上累积的方差，并由此显式地给出均值与协方差：

<div class="math-block">
$$
\mu_t=\frac{\bar\sigma^2_t}{\bar\sigma^2_t+\sigma_t}x_0+\frac{\sigma^2_t}{\bar\sigma^2_t+\sigma_t}x_T,\qquad \Sigma_t=\frac{\sigma^2_t\bar\sigma^2_t}{\bar\sigma^2_t+\sigma^2_t}I_d,\qquad \sigma^2_t:=\int_0^t\beta_s\,ds,\qquad \bar\sigma^2_t:=\int_t^T\beta_s\,ds \tag{8.3}
$$
</div>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_22.webp" alt="图 22" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 22</span>用 Schrödinger 桥做 image-to-image 翻译。Schrödinger 桥通过学一个随机过程来实现 image-to-image 翻译，该过程在结构化先验分布 @@MI5c70695f30@@（例如损坏或部分观测的图像）与干净目标分布 @@MI5c70695f54@@ 之间输运样本（从右到左）。模型不从纯高斯噪声生成图像，而是学习以端点为条件的最优随机插值——当扩散较小时，它对应于动态最优传输映射。这样得到的生成轨迹会逐步恢复结构，适用于 inpainting、去模糊或翻译等任务，相比仅从噪声去噪，转换更高效、也更可解释。</figcaption>
</figure>

当 @@MI5c626574615f745c65717569765c62657461@@ 在 @@MI745c696e5b302c545d@@ 上为常数且足够小时，最优 SB 退化为数据对 @@MI28785f302c785f5429@@ 之间的动态最优传输映射，其定义为：

<div class="math-block">
$$
v_t(X_t)=\frac{X_t-x_0}{t},\qquad \mu_t=\Big(1-\frac{t}{T}\Big)x_0+\frac{t}{T}x_T \tag{8.4}
$$
</div>

为了学习把样本从 @@MI5c70695f30@@ 最优输运到 @@MI5c70695f54@@ 的速度 @@MI765f5c7468657461@@，我们优化如下定义的 matching 损失：

<div class="math-block">
$$
L(\theta):=\mathbb E_{x_0\sim\pi_0(X_0),\,x_T\sim\pi_T(X_T\mid X_0)}\int_0^T\Big\|v_\theta(X_t,t)-\underbrace{\frac{X_t-x_0}{\sigma_t}}_{\nabla\log\hat\varphi_t(X_t\mid x_0)}\Big\|^2 \tag{8.5}
$$
</div>

其中 @@MI5c6e61626c615c6c6f675c6861745c7661727068695f7428585f745c6d696420785f3029@@ 是 SB 势漂移，它等价于条件分数函数 @@MI5c6e61626c615c6c6f6720705f7428585f745c6d696420785f3029@@，这里 @@MI585f745c73696d20705f74285c63646f745c6d696420785f302c785f5429@@。

我们注意到，这一目标与标准的条件分数匹配目标颇为相似：其分数函数由 @@MI5c6e61626c615c6c6f6720705f7428585f745c6d6964207929@@ 给出，其中 @@MI79@@ 是条件信息，在数据翻译的情形下即初始样本或损坏样本。然而在条件分数匹配中，生成过程从高斯噪声 @@MI785f305c73696d5c6d61746863616c204e28302c495f6429@@ 出发，并且只是把损坏样本当作模型的又一个输入来学习分数函数。

当损坏样本已经接近目标分布时，从纯噪声出发生成干净目标就非常低效——这正揭示了 Schrödinger 桥的优势：它学习的是从具有结构信息的先验 @@MI5c70695f30@@ 到目标分布 @@MI5c70695f54@@ 的最优插值桥。由于 SB 动力学显式地连接了损坏图像分布与干净图像分布，其生成轨迹对应于渐进修复过程，而非从纯噪声去噪，从而带来更可解释、更高效的生成。

### 8.2 建模单细胞状态动力学

前置知识：第 5.2、5.3、5.4、5.5 节

<figure class="fig-block">
<img src="/images/sb-bridges/fig_23.webp" alt="图 23" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 23</span>用 Schrödinger 桥对细胞动力学建模。细胞过程（如分化、扰动响应和发育）可以看作高维细胞状态空间中的随机轨迹，该空间由单细胞测量推断得到。由于单细胞测序只提供离散时刻上细胞群体的静态快照，底层动力学不能被直接观测。Schrödinger 桥推断把初始细胞分布 @@MI5c70695f30@@ 输运到之后观测到的分布 @@MI5c70695f54@@ 的最可能随机过程，从而给出一个细胞状态演化的概率模型，它既捕捉确定性的分化趋势，也捕捉随机的生物变异性。</figcaption>
</figure>

细胞系统会经历动态的状态转移：从细胞分化，到遗传或药物扰动下的响应，再到发育和疾病过程中的适应性变化。这些过程可以看作高维细胞状态空间 @@MI5c6d617468626220525e64@@ 中的轨迹，该空间通常由单细胞 RNA 测序（scRNA-seq）的基因表达测量来定义。

由于单细胞测序技术具有破坏性——测量之后细胞即被杀灭——数据往往只是离散时间点上细胞群体的静态快照集合，而非连续时间的测量。因此，支配细胞如何在状态之间转移的底层随机动力学并不能被直接观测。取而代之，问题变成：推断一个动力过程，它把初始条件下的细胞分布 @@MI5c70695f305c696e5c6d61746863616c2050285c6d617468626220525e6429@@ 输运到较晚时刻观测到的分布 @@MI5c70695f545c696e5c6d61746863616c2050285c6d617468626220525e6429@@。

<div class="math-block">
$$
\underbrace{\pi_0(x)}_{\text{初始细胞分布}}\xrightarrow{\ \text{分化、扰动等}\ }\underbrace{\pi_T(x)}_{\text{终态细胞分布}},\qquad x\in\mathbb R^d \tag{8.6}
$$
</div>

由于细胞状态天然位于一个非线性生物流形上，Schrödinger 桥框架为这一问题提供了自然的途径。给定若干相继时间点上细胞状态的经验分布 @@MI5c7b5c70695f7b745f6b7d5c7d5f7b6b3d317d5e4b@@，Schrödinger 桥找出连接这些分布、同时保持与所选参考扩散接近的最可能随机过程。在该表述中，推断出的桥代表细胞状态演化的概率模型，它既捕捉驱动分化的确定性漂移，也捕捉生物系统固有的随机变异性。

**用 Schrödinger 桥建模细胞动力学**

考虑离散时间间隔上细胞群体的快照序列 @@MI5c7b5c70695f7b745f6b7d5c696e5c6d61746863616c2050285c6d617468626220525e64295c7d5f7b6b3d317d5e4b@@，其中 @@MI303d745f303c5c63646f74733c745f6b3c5c63646f74733c745f4b3d54@@，@@MI5c6d617468626220525e64@@ 表示 @@MI64@@ 维基因表达空间。于是，快照之间的细胞动力学建模问题可以表述为：优化参数化的控制 @@MI755f5c746865746128782c7429@@，使其最小化（多边缘 SB 问题）与（广义 SB 问题）的组合：

<div class="math-block">
$$
\inf_{u_\theta}\ \mathbb E_{X_{0,T}\sim P^u}\Big[\int_0^T\Big(\frac12\|u_\theta(X,t)\|^2+I(X,p_t,t)\Big)dt\Big]\quad\text{s.t.}\quad\begin{cases}dX_t=(f(x,t)+\sigma_t u_\theta(X_t,t))\,dt+\sigma_t\,dB_t\\ X_0\sim\pi_0,\quad X_T\sim\pi_T\end{cases} \tag{8.7}
$$
</div>

其中 @@MI6628782c7429@@ 是细胞群体底层的漂移，@@MI5c7369676d615f74@@ 是代表细胞演化中随机性的扩散系数，@@MI4928782c705f74293a5c6d617468626220525e645c74696d65735c6d61746863616c2050285c6d617468626220525e64295c746f5c6d61746862622052@@ 是相互作用代价，它度量细胞相对于整个群体如何演化。

当细胞群体随时间变化时，我们可以把细胞建模问题表述为带有非平衡边缘约束的（非平衡 SB 问题）：

<div class="math-block">
$$
\inf_{p_t,u_\theta,g_\phi}\int_0^T\int_{\mathbb R^d}\Big[\frac12\|u_\theta(x,t)\|^2+\alpha\Psi(g_\phi(x,t))\Big]p_t(x)\,dx\,dt\quad\text{s.t.}\quad\begin{cases}\partial_t p_t=-\nabla\cdot\big(p_t(f+\sigma_t u)+\frac{\sigma_t^2}{2}\Delta p_t+g\,p_t\big)\\ \forall k\in\{1,\dots,K\},\quad p_{t_k}=\pi_{t_k}\end{cases} \tag{8.8}
$$
</div>

其中 @@MI675f5c70686928782c7429@@ 参数化增长率，它决定细胞群体的质量如何增加或减少；@@MI5c50736928675f5c70686928782c742929@@ 是惩罚细胞增殖与死亡的标量函数。

最后，我们可以考虑分支细胞动力学的情形：终态细胞群体包含多个不同的模式 @@MI5c70695f543d5c7b5c70695f7b542c6b7d5c7d5f7b6b3d317d5e4b@@，它们定义了因分化或细胞扰动而分化出的不同亚群。该问题可以自然地表述为（分支 SB 问题），其求解方法是定义一组参数化的控制漂移与增长率 @@MI5c7b755f7b5c74686574612c6b7d2c675f7b5c7068692c6b7d5c7d5f7b6b3d317d5e4b@@，使下式最小：

<div class="math-block">
$$
\inf_{\{u_{\theta,k},g_{\phi,k}\}_{k=1}^K}\int_0^T\Big\{\mathbb E_{p_{t,0}}\Big[\frac12\|u_{\theta,0}(X_{t,0},t)\|^2+c(X_{t,0},t)\Big]w_{t,0}+\sum_{k=1}^K\mathbb E_{p_{t,k}}\Big[\frac12\|u_{\theta,k}(X_{t,k},t)\|^2+c(X_{t,k},t)\Big]w_{t,k}\Big\}dt \tag{8.9}
$$
</div>

<div class="math-block">
$$
\text{s.t.}\quad\begin{cases}dX_{t,k}=(f(X_{t,k},t)+\sigma_t u_{\theta,k}(X_{t,k},t))\,dt+\sigma_t\,dB_t\\ X_0\sim\pi_0,\quad X_{T,k}\sim\pi_{T,k}\\ w_{0,k}=\delta_{k=0},\quad w_{T,k}=w^\star_{T,k}\end{cases}
$$
</div>

其中主支的权重由 @@MI775f7b742c307d3d312b5c696e745f305e7420675f7b742c5c7068697d28585f7b732c307d2c73295c2c6473@@ 给出，@@MI4b@@ 条次支的权重由 @@MI775f7b742c6b7d3d5c696e745f305e7420675f7b6b2c5c7068697d28585f7b732c6b7d2c73295c2c6473@@ 给出。

这表明，Schrödinger 桥定义了一个统一的问题，它可以特化为若干具有生物学意义的设定。在平衡设定下，桥捕捉多个细胞群体分布之间的平滑状态转移；在非平衡设定下，它通过增长项纳入细胞增殖与死亡，允许总群体质量随时间变化；最后，分支 Schrödinger 桥表述把群体分解为多条子轨迹，每条子轨迹由各自的动力学与权重支配，从而建模谱系多样化以及对扰动的多样响应。

综合起来，这些表述为建模复杂的细胞过程（包括分化、扰动响应与谱系分支）提供了一个有原则且灵活的框架 (Tang et al., 2026; Zhang et al., 2024; 2025b)。通过学习底层的桥动力学，我们不仅能插值出中间的细胞状态，还能恢复群体演化的潜在结构，从而能够预测性地建模细胞群体在变化的生物条件下如何演化。

### 8.3 Boltzmann 分布采样

采样问题的目标是生成一个概率分布的完整重构。计算科学中特别关注的一类分布是 Boltzmann 分布：它未归一化，通常维数很高，并且仅由能量函数 @@MI552878293a5c6d617468626220525e645c746f5c6d61746862622052@@ 定义，没有显式样本 (Binder et al., 1992; Tuckerman, 2023; Yang et al., 2019)。

**定义 8.2**（Boltzmann 分布采样）给定定义在 @@MI5c6d617468626220525e64@@ 上的能量函数 @@MI552878293a5c6d617468626220525e645c746f5c6d61746862622052@@，Boltzmann 分布定义为：

<div class="math-block">
$$
\pi_T(x):=\frac{e^{-U(x)}}{Z},\qquad Z:=\int_{\mathbb R^d}e^{-U(x)}\,dx \tag{8.10}
$$
</div>

使其满足 @@MI5c696e745f7b5c6d617468626220525e647d5c70695f542878295c2c64783d31@@，而 @@MI5a@@ 是某个通常难以计算的归一化因子。

由于评估分子系统的能量函数需要付出计算代价，这类分布特别难以采样。诸如 Markov 链 Monte Carlo（MCMC）(Metropolis et al., 1953; Neal, 2001) 与序贯 Monte Carlo（SMC）(Doucet et al., 2001) 等传统方法虽然可以证明收敛到目标分布 @@MI5c70695f54@@，但混合时间慢——采得的分布需要大量模拟步才能收敛到目标分布，并且可能被困在局部极小值中，对全局能量景观的重构很差，对于具有高维表示和多模态能量景观的大分子尤其如此。

为克服这些挑战，人们发展了生成式建模框架，把该问题视为将易采样的源分布 @@MI585f305c73696d5c70695f30@@（如高斯分布或原点处的 Dirac delta）输运到目标 Boltzmann 分布 @@MI5c70695f542878293d5c667261637b655e7b2d552878297d7d7b5a7d@@。具体而言，这些框架定义参数化的控制漂移 @@MI755f5c746865746128782c7429@@，通过如下受控 SDE 把样本引向目标 Boltzmann 分布 @@MI5c70695f542878293d5c667261637b655e7b2d552878297d7d7b5a7d@@：

<div class="math-block">
$$
dX_t=[f_t(X_t)+\sigma_t u_\theta(X_t,t)]\,dt+\sigma_t\,dB_t,\qquad X_0\sim\pi_0 \tag{8.11}
$$
</div>

在该设定下，我们无法获得目标分布 @@MI5c70695f54@@ 的显式样本，只能通过能量函数 @@MI5c70695f542878293d5c667261637b655e7b2d552878297d7d7b5a7d@@ 来评估其未归一化密度。这种隐式指定使直接采样不可行，也自然引出使用随机最优控制（SOC）的表述，如第 3 节所述：我们优化控制 @@MI755f5c746865746128782c7429@@，使得由最优控制 @@MI755e5c7374617228782c7429@@ 生成的终态分布与 Boltzmann 分布匹配，即 @@MI705e5c737461725f543d5c70695f54@@。

具体而言，我们考虑第 3.2 节所述的（SB-SOC 目标），其终态约束定义为 @@MI5c6c6f675c667261637b5c6861745c7661727068695f5428585f54297d7b5c70695f5428585f54297d@@，其中 @@MI5c6861745c7661727068695f54@@ 是在时刻 @@MI743d54@@ 取值的反向 Schrödinger 势。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_24.webp" alt="图 24" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 24</span>用 Schrödinger 桥采样 Boltzmann 分布。Boltzmann 分布 @@MI5c70695f542878295c70726f70746f20655e7b2d552878297d@@ 出现在许多科学应用中，但由于归一化常数 @@MI5a@@ 难以计算，通常很难从中采样。Schrödinger 桥通过学一个受控随机过程来解决这一问题：该过程把样本从易采样的先验 @@MI5c70695f30@@（例如高斯分布）输运到目标 Boltzmann 分布。学到的控制漂移引导轨迹，使其终态分布匹配 @@MI5c70695f54@@，从而实现从基于能量的模型中高效采样。</figcaption>
</figure>

当从 Boltzmann 分布采样时，该约束变为：

<div class="math-block">
$$
\log\frac{\hat\varphi_T(X_T)}{\pi_T(X_T)}=\log\hat\varphi_T(X_T)-\log\Big(\frac{e^{-U(X_T)}}{Z}\Big)=\log\hat\varphi_T(X_T)+U(X_T)+\log Z \tag{8.12}
$$
</div>

使用这一终态约束的定义，我们可以定义 Boltzmann SB-SOC 问题。

**命题 8.3**（用 Schrödinger 桥与随机最优控制采样 Boltzmann 分布 (Liu et al., 2025)）生成 Boltzmann 分布 @@MI5c70695f5428585f54293d5c667261637b655e7b2d5528585f54297d7d7b5a7d@@ 样本的最优控制漂移 @@MI755e5c7374617228782c7429@@ 求解如下随机最优控制（SOC）问题：

<div class="math-block">
$$
\inf_u\ \mathbb E_{X_{0:T}\sim P^{u_\theta}}\Big[\int_0^T\frac12\|u_\theta(X_t,t)\|^2\,dt+\log\hat\varphi_T(X_T)+U(X_T)+\log Z\Big]\quad\text{s.t.}\quad dX_t=(f(X_t,t)+\sigma_t u_\theta(X_t,t))\,dt+\sigma_t\,dB_t,\ X_0\sim\pi_0 \tag{8.13}
$$
</div>

其中 @@MI5c6861745c7661727068695f54287829@@ 是反向 Schrödinger 势。在最优控制 @@MI755e5c7374617228782c7429@@ 下，生成的分布 @@MI705e5c737461725f54@@ 精确重构 Boltzmann 分布：@@MI705e5c737461725f543d5c70695f54@@。

**证明。** 该结果可由命题 3.11 的证明立即得到：把终值约束替换为 @@MI5c6c6f675c667261637b5c6861745c7661727068695f5428585f54297d7b5c70695f5428585f54297d3d5c6c6f675c6861745c7661727068695f5428585f54292b5528585f54292b5c6c6f67205a@@，即得

<div class="math-block">
$$
P^\star(X_0,X_T)=\frac{1}{Z}Q(X_0,X_T)\exp\big(-\log\hat\varphi_T(X_T)-U(X_T)-\log Z-\log\varphi_0(X_0)\big) \tag{8.14}
$$
</div>

再对 @@MI585f54@@ 积分，得到由最优控制漂移 @@MI755e5c73746172@@ 生成的终态分布

<div class="math-block">
$$
p^\star_T(X_T)=\exp\big(-U(X_T)-\log Z\big)=\pi_T(X_T) \tag{8.15}
$$
</div>

它恰好匹配目标 Boltzmann 密度，而不带初始值函数的偏置。□

求解该问题的一种途径是使用（SB-AM 目标）与（corrector matching 目标）(Liu et al., 2025)，它们专为采样 Boltzmann 密度而定义：

<div class="math-block">
$$
L_{\mathrm{SB\text{-}AM}}(u):=\mathbb E_{\bar P^u_{0,T}}\Big[\frac12\int_0^T\mathbb E_{\bar P^u_{t\mid 0,T}}\big[\|u(X_t,t)+\sigma_t(\nabla U(X_T)+\nabla\log\hat\varphi_T(X_T))\|^2\big]dt\Big] \tag{8.16}
$$
</div>

<div class="math-block">
$$
L_{\mathrm{SB\text{-}CM}}(\hat Z_T):=\mathbb E_{\bar P^u_{0,T}}\big[\|\hat Z_T(X_T)-\nabla_{x_T}\log Q_{T\mid 0}(X_T\mid X_0)\|^2\big] \tag{8.17}
$$
</div>

由于采样问题的先验分布通常是高斯分布，且中间动力学可以任意定义，只要它收敛到目标分布即可，我们考虑 @@MI51@@ 为漂移为零（@@MI665f743a3d30@@）的纯 Brownian motion 的情形：此时条件分布 @@MI5c62617220705e755f7b745c6d696420302c547d@@ 具有可处理的形式，无需采样完整路径（见脚注 33）@@MI585f7b303a547d5c73696d5c62617220505e75@@。

> 脚注 33：显式定义见 (Liu et al., 2025) 附录 A。

这一视角揭示出：从 Boltzmann 分布采样可以解释为学习简单先验分布与目标基于能量的分布之间的最优 Schrödinger 桥。我们表明，这一表述导出了高效的算法，它们显著减少了能量评估的次数，并通过模拟带参数化控制漂移的 SDE 实现快速推断。值得注意的是，这些例子凸显了 Schrödinger 桥方法作为高维、复杂能量景观采样的可扩展框架的更广阔潜力，有望用于建模和理解多样的分子性质。

### 8.4 第 8 章结语

本节展示了若干突出的例子，说明 Schrödinger 桥表述如何超越统一的理论框架，成为强大的、面向具体任务的生成式建模工具。从数据翻译、单细胞动力学到复杂能量景观的采样，共同的原则是学习熵正则随机路径——这些路径既尊重数据的结构，也尊重底层的物理或统计约束。通过把这些问题表述为受控随机过程，Schrödinger 桥提供了一种灵活的机制来纳入领域知识、处理分布失配，并在高维设定下实现高效推断。这些成功彰显了该框架的多面性，也表明基于 Schrödinger 桥的方法将继续在推进科学与数据驱动领域的生成式建模中扮演核心角色。

## 第 9 章 结论

### 9 结论

本指南旨在对 Schrödinger 桥的基础及其在现代生成式建模中的作用做一套自包含的理论探讨。我们从最优传输、随机过程与信息论的基本概念出发，逐步构建 Schrödinger 桥的构建理论，以及利用 Schrödinger 桥理论来建模真实世界高维系统与数据的现代生成式建模算法。贯穿全篇，我们展示了 Schrödinger 桥问题如何为熵正则最优传输、随机最优控制与基于分数的生成提供一个统一的视角。与其把生成式建模看作一堆彼此不相连的算法技术，Schrödinger 桥框架揭示了这些方法背后统一的数学结构。在这一基础之上，还存在着面向各种问题设定的推广与算法创新。

本指南的核心主题之一是：生成式建模可以理解为路径测度空间中的概率输运问题。在这一视角下，目标不只是通过一个确定性映射把一个分布映到另一个分布，而是在给定参考过程下，找出构成分布之间连续时间桥的最可能随机过程。这一视角把若干看似不同的范式——包括基于分数的生成模型、流匹配与随机最优控制——统一在一个基于路径测度之间相对熵的共同变分原理之下。

展望未来，Schrödinger 桥方法很可能在生成式建模与概率机器学习的发展中扮演愈发重要的角色。关于可扩展桥求解器 (Gushchin et al., 2024; Zhang et al., 2025a)、随机控制表述 (Liu et al., 2025; Tang et al., 2025a)、面向应用的算法 (Li et al., 2025a; Li et al., 2025b) 以及向离散状态空间的推广 (Guo et al., 2026; Ksenofontov et al., 2025) 的持续工作，表明了这一框架的适应性与可扩展性。值得注意的是，Schrödinger 桥在科学应用中的新兴用法——从预测药物扰动对细胞群体的影响 (Tang et al., 2026) 与细胞分化建模 (Zhang et al., 2024)，到分子动力学模拟 (Du et al., 2024; Tang et al., 2025a) 以及高维分子能量景观采样 (Liu et al., 2025)——凸显了基于桥的方法在建模复杂随机过程方面的潜力。

我们希望本指南既能作为概念基础，也能作为实用参考，服务于对 Schrödinger 桥的理论与应用感兴趣的研究者、实践者与学习者。通过建立支撑现代生成式模型的数学原理，我们希望提供一个框架，用以理解现有方法，并发展弥合理论与面向应用的设计之间差距的新方法。

**作者的话**

我深深感谢所有研究导师与合作者，感谢他们在我从事这一领域期间所有富有教益与启发的对话。作为一个喜欢写作、喜欢从第一性原理出发拆解理论的人，撰写本指南的过程是一段极其充实的经历；我希望它能成为对生成式建模基础感兴趣的研究者与学习者的核心资源。
