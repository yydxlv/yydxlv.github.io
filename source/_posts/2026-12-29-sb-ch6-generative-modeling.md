---
title: "薛定谔桥基础 第 6 章：生成式建模中的 Schrödinger 桥"
date: 2026-12-29 10:06:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 6 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch5-variations/)　·　[下一章](/2026/12/29/sb-ch7-discrete-state-space/)

本节我们建立 Schrödinger 桥理论与现代生成建模框架之间的联系，说明生成建模可以被表述为这样一个问题：学习受控的随机动力学，使其在初始分布与目标分布之间插值，同时最小化相对于参考过程的相对熵。

我们首先简要介绍基于 score 的生成建模（第 6.1 节），重点是以前向与反向时间随机过程给出的表述。随后，我们通过在耦合的前向–后向 SDE 上最大化似然来联合学习前向与反向控制漂移，以此扩展这一视角（第 6.2 节）。作为另一种范式，我们介绍扩散 Schrödinger 桥匹配（diffusion Schrödinger bridge matching），它借助参数化漂移、通过路径空间中的 reciprocal 投影与 Markov 投影来构造生成模型（第 6.3 节）。最后，我们给出两种以 simulation-free 方式学习 Schrödinger 桥的方法：score and flow matching（第 6.4 节）与 adjoint matching（第 6.5 节）。

本节通篇展示 Schrödinger 桥如何提供一个统一的框架，把基于似然的训练、路径空间 KL 最小化以及 score and flow matching 框架纳入同一个自洽的理论。

## 6.1 基于 score 的生成建模入门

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

## 6.2 前向–后向 SDE 的似然训练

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

## 6.3 扩散 Schrödinger 桥匹配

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

## 6.4 simulation-free 的 score and flow matching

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

## 6.5 基于 adjoint matching 的 Schrödinger 桥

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

## 6.6 第 6 章结语

在本节中，我们探讨了若干以 Schrödinger 桥（SB）理论为基础的生成建模框架。我们从经典的基于 score 的生成建模范式出发（第 6.1 节），它可以被解读为 SB 表述的一个特例：其中前向过程固定，学习只关注估计反向时间动力学。在这一视角的基础上，我们借助 SB 理论把它推广到受控的前向过程，其中前向与反向控制漂移都可以通过基于似然的训练学到（第 6.2 节）。

接着，我们通过 Iterative Markovian Fitting（IMF）过程与扩散 Schrödinger 桥匹配算法（第 6.3 节）引入了另一种视角，它依托第 4.5 节发展的 Markov 投影与 reciprocal 投影理论。在这一表述中，求解 Schrödinger 桥问题可以理解为在路径空间中执行迭代投影。

为克服前述方法在路径空间中对完整随机轨迹进行优化的局限，我们最后给出了两种以高效 matching 目标学习 Schrödinger 桥的方法：score and flow matching（第 6.4 节）与 adjoint matching（第 6.5 节）。它们局部地优化控制漂移，使生成的轨迹与最优 Schrödinger 桥动力学一致。

总的来说，本节建立了利用 Schrödinger 桥理论的核心生成建模框架背后的直觉。它并非对该领域算法进展的穷尽综述，但应当提供理解一大类现代生成建模技术所需的核心理论基础。

到目前为止，我们一直把注意力限制在连续状态空间，其中数据表示为 @@MI5c6d617468626220525e64@@ 中的连续值向量。本指南贯穿始终的许多思想——包括随机微分方程、路径测度与布朗运动——都需要连续状态空间的结构。这自然引出一个问题：当状态属于有限或可数集合而非连续向量空间时，Schrödinger 桥理论如何推广到离散状态空间？这正是我们在下一节要探讨的问题：

(i) 我们将引入离散状态空间上的随机过程，即连续时间 Markov 链（CTMC），其中 SDE 中的控制漂移在离散状态空间里具有与之对应的形式：转移速率矩阵（transition rate matrix）。

(ii) 虽然离散 Schrödinger 桥问题的结构保持不变，我们还将引入 KL 散度在离散状态空间中的本质差异。这将为“用生成建模求解离散 Schrödinger 桥问题”的讨论提供理论依据，其中的做法会改造前几节发展的若干思想以适应离散状态空间。

这样，我们就把 Schrödinger 桥框架从连续空间上的扩散过程推广到离散状态空间上的跳跃过程，为更广泛的一类生成建模方法奠定基础。
