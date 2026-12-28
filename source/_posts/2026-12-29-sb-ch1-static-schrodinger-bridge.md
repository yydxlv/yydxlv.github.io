---
title: "薛定谔桥基础 第 1 章：静态 Schrödinger 桥问题"
date: 2026-12-29 10:01:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 1 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch0-preface-notation/)　·　[下一章](/2026/12/29/sb-ch2-dynamic-schrodinger-bridge/)

我们从 Schrödinger 桥在经典最优质量传输（optimal mass transport, OMT）问题中的起源出发——包括 Monge 与 Kantorovich 两种表述——开始对 Schrödinger 桥的深入探讨。这一视角自然地把静态 Schrödinger 桥问题刻画为 OMT 问题的一种概率正则化，从而将确定性传输理论与随机过程以及熵最小化联系起来¹。

> 脚注 1：由于本指南聚焦于面向生成建模的 Schrödinger 桥，我们分析最优传输与熵正则最优传输，意在将其与第 2 节中的动态问题联系起来。关于熵正则 OT 更全面的论述，请读者参阅 Nutz (2021)。

## 1.1 最优质量传输问题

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

## 1.2 概率空间上的熵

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

## 1.3 熵正则最优传输问题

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

## 1.4 静态 Schrödinger 桥问题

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

## 1.5 Sinkhorn 算法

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

## 1.6 第 1 节结语

在本节中，我们把 Schrödinger 桥问题的起源追溯到了 Monge 与 Kantorovich 提出的经典最优质量传输（OMT）问题：它在概率分布之间寻找使给定传输代价最小的最优耦合。受 OMT 问题解中可能出现的不唯一性与不稳定性所驱动，我们引入了熵正则最优传输（EOT）的表述：在传输目标中加入一个度量与参考耦合偏离程度的熵正则项。由此得到的熵正则化问题具有唯一且计算稳定的解。通过重新参数化参考耦合，我们证明了 EOT 问题等价于静态 Schrödinger 桥（SB）问题：后者的目标是在满足给定边缘分布的同时，找到一个在相对熵意义下与参考端点分布最接近的耦合。最后，我们介绍了经典的 Sinkhorn 算法——一种在实践中高效求解静态 SB 问题的迭代方案。

虽然静态表述为理解概率质量如何在分布之间最优传输提供了基础，但它与现代生成建模的联系要通过 Schrödinger 桥问题的动态表述才能显现出来。动态视角把静态耦合问题提升到随机路径测度的空间，描述概率在受控随机动力学下如何随时间流动。在下一节中，我们将推进这一视角：引入随机过程与路径测度的理论，在路径空间上定义 KL 散度，并以非线性与线性偏微分方程（PDE）的形式导出动态 Schrödinger 桥的最优性条件。
