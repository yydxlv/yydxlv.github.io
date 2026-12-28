---
title: "薛定谔桥基础 第 8 章：应用"
date: 2026-12-29 10:08:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 8 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch7-discrete-state-space/)　·　[下一章](/2026/12/29/sb-ch9-conclusion/)

Schrödinger 桥虽然可以看作一个统一的框架，涵盖了从去噪扩散到基于分数的生成式建模再到流匹配的相当大一部分生成式建模技术，但仍有若干应用是 Schrödinger 桥框架专门去求解的。本节着重介绍三个突出的应用：基于 Schrödinger 桥的生成式建模的进展在这些应用中带来了有原则且实际有效的解决方案，包括数据翻译（第 8.1 节）、单细胞建模（第 8.2 节）以及高 Boltzmann 能量分布采样（第 8.3 节）。我们的目标并不是对应用做穷尽式的综述，而是说明在结构化分布之间学习熵正则随机路径这一思想如何能够应用于多样的科学与数据驱动问题。

## 8.1 数据翻译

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

## 8.2 建模单细胞状态动力学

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

## 8.3 Boltzmann 分布采样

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

## 8.4 第 8 章结语

本节展示了若干突出的例子，说明 Schrödinger 桥表述如何超越统一的理论框架，成为强大的、面向具体任务的生成式建模工具。从数据翻译、单细胞动力学到复杂能量景观的采样，共同的原则是学习熵正则随机路径——这些路径既尊重数据的结构，也尊重底层的物理或统计约束。通过把这些问题表述为受控随机过程，Schrödinger 桥提供了一种灵活的机制来纳入领域知识、处理分布失配，并在高维设定下实现高效推断。这些成功彰显了该框架的多面性，也表明基于 Schrödinger 桥的方法将继续在推进科学与数据驱动领域的生成式建模中扮演核心角色。
