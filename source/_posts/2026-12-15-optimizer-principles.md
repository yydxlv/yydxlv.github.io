---
title: "论文精读：论神经网络优化器背后的原理"
date: 2026-12-15 03:30:00
categories: ["论文精读"]
tags: ["优化器", "Adam", "Hessian", "深度学习理论"]
mathjax: true
---
<!-- -->
<!--more-->
<span id="no-heading-num" hidden></span>

## 论文精读：论神经网络优化器背后的原理

> **On the Principles Behind Neural Network Optimizers**
> Yushun Zhang（张宇顺）· 香港中文大学（深圳）数据科学学院
> 导师：Zhi-Quan Luo（罗智泉）· 委员会主席：Ruoyu Sun（孙若愚）
> arXiv:2608.16760v2 [cs.LG]，2026-11-29
> 2026 INFORMS George B. Dantzig 博士论文奖竞赛参赛稿（同名博士论文的 24 页摘要版，证明均省略、相关工作综述大幅压缩）
> 学位于 2026-03-31 授予

---

### 一句话结论

Adam 的安全性与有效性都不取决于算法本身，而取决于它与问题几何的匹配程度：收敛/发散由 $(\beta_1,\beta_2)$ 与批大小的联合决定（存在相变），有效性由 Hessian 的块对角结构加块异质性决定；而这个结构来自大矩阵变量的连续乘法。据此设计的 Adam-mini 用一半的优化器显存追平 AdamW。

### 这篇论文回答的四个问题

| # | 问题 | 答案在哪 | 一句话答案 |
| --- | --- | --- | --- |
| (i) | vanilla Adam 到底发散还是收敛？ | 第 2 章 | 两者都可能。存在依赖批大小的相变：$\beta_2$ 越过问题依赖阈值就收敛，否则可发散到无穷 |
| (ii) | 为什么 SGD 在 Transformer 上大幅落后 Adam？ | 第 3 章 | Hessian 近似块对角，且块之间谱异质。SGD 对所有块用同一学习率，吃亏在这里 |
| (iii) | 这种 Hessian 结构何时出现、为什么出现？ | 3.1 节 | 来自大矩阵变量的连续乘法，训练会抹掉层间的块循环/稠密分量。CE loss 不是关键 |
| (iv) | 能否利用这个结构造更好的优化器？ | 第 4 章 | 能。块级标量学习率就够，Adam-mini 省 50% 优化器显存且性能持平 |

### 阅读路线

- **只看结论**：读第 2 章的 Fig 2.1 相图与备注 2、3（调参准则），第 3 章的观察 1、2 与 Fig 3.4/3.7，第 4 章的 Algorithm 4.1。
- **做优化理论**：重点是 2.3 节的 Lemma 2.1（预条件子集中性）与 3.1 节的 Lindeberg 解耦四步。
- **做工程**：第 4 章 + 3.2 节的 Muon 段落。head-wise Muon 已被 DeepSeek V4.1 Flash 与 Kimi K3 采用。
- **做审稿/找研究点**：直接跳到本文末尾的「深度解读」环节 9–12 与「Review」。

### 关键数字

| 数字 | 出处 | 含义 |
| --- | --- | --- |
| 104 GB | 第 4 章动机 | 13B 模型仅 Adam 的 $m,v$ 显存占用，单张 A100-80GB 装不下 |
| 50% | 摘要、第 4 章 | Adam-mini 节省的优化器状态显存 |
| $\ge 99.9\%$ | 第 4 章 | Adam 的 $v$ 中被替换成可忽略数量标量的元素比例 |
| $1 - O\left(\frac{1-\beta_1^n}{n^5}\right)$ | 定理 2.2 | $\beta_2$ 的收敛阈值。批越小（$n$ 越大）要求越大的 $\beta_2$ |
| $O(1/C)$、$O(1/C^2)$ | 定理 3.1 | 输出维度 $C$ 越大，Hessian 的块对角性越干净 |
| $r\cdot\max_l \kappa_l \le 1000$ vs $\kappa = 5000$ | 3.2 节 | 块异质下 Adam 比 GD 快约 5 倍（1000 次随机试验，概率 $\ge 2/3$） |
| 8 + 500 块 | Fig 3.3 | 1 隐层网络（$m=8, d=C=500$）Hessian 的块数 |
| 256 块 | Fig 3.8 | 词表 256 的小 Transformer，一个块对应一个 token |
| 400+ star / 3000+ 月下载 | 第 4 章 | Adam-mini 的开源采用度 |

## 摘要

可靠的优化是神经网络（NN）训练的核心，然而作为现代 LLM 默认优化器的 Adam，却建立在一个脆弱的基础之上。本文为 Adam 发展出有原则的理论根基，并由此启发新的设计。第一，我们重新审视 Adam 的发散—收敛之争，并证明存在一个依赖于问题的相变：在恰当选取的、依赖于批大小（batch size）的超参数下，Adam 收敛；而在小 $\beta_2$ 区间（small-$\beta_2$ regimes）下，Adam 可能发散。第二，我们通过 Hessian 结构研究为什么 Adam 在 Transformer 上大幅优于 SGD。我们发现，Hessian 在训练过程中会演化到一种近似块对角（near-block-diagonal）的形式，并伴随强烈的块异质性（block heterogeneity）。我们证明，这一结构使得 Adam 的对角预条件子（preconditioner）变得有效。我们进一步证明，这种特殊的 Hessian 结构源自大矩阵变量的连续乘法，并基于随机矩阵理论给出了严格的分析。最后，这些洞见启发了一个新的优化器 Adam-mini，它在保持 Adam 性能的同时，将 Adam 的显存占用降低 50%。我们的结果在 Adam 之外也具有更广泛的意义：它们揭示了基于矩阵的非凸问题中的新局部结构，也有助于理解和改进近期的 NN 优化器，例如 Muon。

## 1. 引言

神经网络（NN）从经典的多层感知机（MLP）演化到当代的大语言模型（LLM），是现代人工智能（AI）的核心引擎（例如 [Achiam et al., 2023]）。这些模型的效力取决于它们从数据中学习复杂模式的能力，而这一过程本质上被刻画为一个优化问题。本文聚焦于如下经验风险最小化（ERM）问题，它是训练现代 NN 的标准优化表述：

<div class="math-block">
$$
\underset{\theta \in \mathbb{R}^d}{\text{minimize}} \quad \ell(\theta) := \frac{1}{n}\sum_{i=0}^{n-1}\ell_i(\theta). \tag{1.1}
$$
</div>

这里，$\theta \in \mathbb{R}^d$ 表示可训练的 NN 参数，$n \in \mathbb{N}$ 是划分数据集的 mini-batch 数量，$\ell_i(\theta)$ 表示第 $i$ 个 mini-batch 数据上的训练损失。

为了大规模地求解 (1.1)，需要一个稳定且计算高效的优化器。然而，尽管当前的 NN 优化器在工业界被广泛部署，它们却建立在一个出人意料地脆弱的基础之上。

最突出的例子是 Adam [Kingma and Ba, 2014]。一方面，Adam 已经成为现代 NN（包括 LLM，例如 Llama 与 DeepSeek 系列 [Touvron et al., 2023; Liu et al., 2024]）中使用最广泛的优化器。另一方面，Adam 长期被批评存在“理论缺陷”。特别地，一项有影响力的工作 [Reddi et al., 2018]（ICLR 2018 最佳论文奖得主 [ICLR, 2018]）指出，Adam 即使在简单的例子上也可能发散。这一发现对 Adam 在 AI 模型训练中的部署提出了严重关切，因为发散可能引发不可预测的训练失败警报。

进一步地，当不顾风险而部署时，Adam 的经验行为通常落在现有理论的范围之外，因此依然难以预测。例如，它在简单的随机高斯二次目标上表现不如 GD，

但在更复杂的 Transformer 训练上却始终优于 SGD（见后文第 3 节），而现有理论并不能很好地解释这两种相互对照的情形。所有这些都为在真实 AI 系统中部署优化器带来了实质性的不确定性与担忧。现代训练动辄数百万美元的规模，更是把这种担忧急剧放大——在这样的规模下，由未知因素造成的哪怕很小的风险，在财务上都是无法承受的。

本文旨在为当前的 NN 优化器发展出理论根基与有原则的基础。我们主要聚焦于 Adam，同时也对 (1.1) 中 $\ell(\theta)$ 在某些类别的 NN 中所涌现的特殊 Hessian 结构给出新的理论洞见。我们的发现具有超越 Adam 的更广泛意义。例如，它们揭示了基于矩阵的非凸问题中的新局部结构；它们也有助于改进近期的 NN 优化器，例如 Muon [Jordan et al., 2024]。

<figure class="fig-block">
<img src="/images/optimizer/fig_1_1.webp" alt="Fig. 1.1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 1.1</span>论文总览。我们从一般的非凸目标出发，然后逐步收窄到在 NN 中发现的特殊结构。</figcaption>
</figure>

本文分四个阶段展开：首先重新审视 Adam 在 (1.1) 的一般非凸 $\ell(\theta)$ 上的基本收敛性保证；接着通过将 Adam 与 (1.1) 在某些类别 NN 中涌现的特殊 Hessian 结构相联系，来理解 Adam 的经验行为；再深入挖掘这种特殊结构在单隐层（1-hidden-layer）NN 上何时以及为何出现；最终，把这些洞见转化为新的优化器设计。具体而言，本文聚焦于四个问题：

(i) **安全性与保证（Safety and guarantees）**：原始的（vanilla）Adam 究竟是发散还是收敛？如果它能够收敛，我们应当如何选择其超参数以避免发散风险？

(ii) **神秘行为（Mysterious behavior）**：SGD（尽管在 CNN 上很成功）在 Transformer 上大幅落后于 Adam。是什么样的特殊问题结构驱动了这一差距？

(iii) **问题结构（Problem structure）**：NN 的特殊问题结构何时出现、为何出现？其根本原因是什么？

(iv) **设计原则（Design principles）**：我们能否利用 NN 特有的问题结构来构建更好的优化器？

通过从经验与理论两方面研究这些问题，本文使得更安全的部署、更可靠的调参、以及对当前优化器与 NN 问题结构的更深刻理解成为可能。这些结果为当前的 NN 优化器建立了理论根基与有原则的基础。我们还汇集这些洞见，提出了一个具有原则性设计的新优化器。本文的一个可借鉴的教训是：优化器的行为通常与 NN 的某种特殊内在结构相关联——而这是经典理论未能充分刻画的因素。

在技术层面，我们为 Adam 的收敛性结果发展了新的集中不等式工具（concentration tools），并为 Hessian 结构分析发展了随机矩阵理论中新的解耦方法（decoupling methods），这些方法本身可能也具有独立的研究价值。

### 1.1 预备知识

**算法 1.1 Adam**

| 步骤 | 内容 |
| --- | --- |
| 1 | 初始化 $m_0,\ v_0,\ \theta_1$。 |
| 2 | 对 $k = 1 \to \infty$ 执行： |
| 3 | 从 $\{0, 1, \dots, n-1\}$ 中均匀采样 $\tau_k$ |
| 4 | $m_k = \beta_1 m_{k-1} + (1 - \beta_1)\nabla \ell_{\tau_k}(\theta_k)$ |
| 5 | $v_k = \beta_2 v_{k-1} + (1 - \beta_2)\nabla \ell_{\tau_k}(\theta_k) \circ \nabla \ell_{\tau_k}(\theta_k)$ |
| 6 | $\theta_{k+1} = \theta_k - \dfrac{\eta_k}{\sqrt{v_k} + \epsilon} \circ m_k$ |
| 7 | 结束循环（end for） |

**记号（Notations）。** 在全文中，我们考虑问题 (1.1)。我们用 $\theta$ 表示优化变量，在深度学习场景中它指的是 NN 参数。我们用 $\nabla \ell_i$ 表示 $\ell_i$ 的梯度。Adam 的更新规则见算法 1.1。其中，$m$ 与 $v$ 分别表示一阶动量与二阶动量，分别由超参数 $\beta_1, \beta_2 \in [0, 1]$ 控制。乘积 $\circ$、除法以及平方根运算符都是按分量（component-wise）作用的。

我们用 $\theta_k, m_k, v_k \in \mathbb{R}^d$ 分别表示第 $k$ 次迭代时 $\theta, m, v$ 的取值。在实践中，$\epsilon$ 用于保证数值稳定，通常取为 $10^{-8}$。在我们的理论中，我们允许 $\epsilon$ 是任意非负常数，包括 0。

**Adam 的流行度（Popularity of Adam）。** 在深度学习中，Adam [Kingma and Ba, 2014] 是求解 (1.1) 最流行的算法之一。它已被应用于诸多机器学习领域，例如自然语言处理（NLP）与计算机视觉（CV）（例如 [Vaswani et al., 2017; Dosovitskiy et al., 2021]）。其影响力也可由超过 250,000 次引用得到佐证，并且这一数字仍在快速增长 [Scholar, 2025]。此外，随着 ChatGPT [OpenAI, 2022] 的兴起，Adam 已成为训练大语言模型（LLM）的关键算法。据报道，Adam 被用于训练主流 LLM，包括 Llama 系列 [Touvron et al., 2023]、Qwen 系列 [Bai et al., 2023] 以及 DeepSeek 系列 [Liu et al., 2024] 等。Adam 显然是推动 AI 进步的一支主要动力。它的影响力最近也获得了认可——它获得了 ICLR 2025 Test-of-Time Award [ICLR, 2025]。

然而，尽管 Adam 在工业界无处不在，它却建立在一个出人意料地脆弱的基础之上，其实际行为依然鲜被理解。我们将在后续章节中回顾主要的理论批评，并呈现新的结果与洞见。

**论文组织（Organization of the thesis）。** 第 2 节重新审视 Adam 的发散—收敛之争，并在依赖于问题的超参数下给出 Adam 的收敛性保证。第 3 节研究 Adam 何时有效，将 Transformer 上的 Adam–SGD 差距与 Hessian 块结构及块异质性联系起来，并进一步解释这种结构在简化的神经网络中从何而来。第 4 节把这些结构性洞见转化为 Adam-mini——一个在保持类 Adam 性能的同时降低 Adam 显存占用的新优化器，最后一节给出总结。

<!-- 原文 L164–L508 -->


## 2. 发散还是收敛？Adam 的故事

本节主要基于：

- **Adam Can Converge Without Any Modification On Update Rules.**
  Yushun Zhang, Congliang Chen, Naichen Shi, Ruoyu Sun, Zhi-Quan Luo.
  Advances in Neural Information Processing Systems (NeurIPS), 2022（**Spotlight**）。
- **Adam Converges Without Any Modification On Update Rules.**
  Yushun Zhang, Bingran Li, Congliang Chen, Zhi-Quan Luo, Ruoyu Sun.
  （这是该文的期刊扩展版。）
  Under Review.

对 Adam 的一个核心批评来自一篇有影响力的论文 [Reddi et al., 2018]（ICLR 2018 最佳论文奖得主 [ICLR, 2018]），其中作者给出了一个例子，表明 Adam 在相当宽的超参数范围内会发散。[Reddi et al., 2018] 中的一个主要结果表述如下：

> **[Reddi et al., 2018]**：对任意满足 $0 \le \beta_1 < \sqrt{\beta_2} < 1$ 的 $\beta_1, \beta_2$，存在一个问题使得 Adam 发散。

发散区域可视化于 Figure 2.1 (a)。这一发现对 Adam 在 AI 模型训练中的部署提出了严重关切，因为发散可能引发不可预测训练失败的警报。此后，许多新的变体被设计出来。例如，AMSGrad [Reddi et al., 2018] 强制 $v_k$（稍后在 Algorithm 1.1 中定义）单调不减；AdaBound [Luo et al., 2018] 施加约束 $v_k \in [C_l, C_u]$，以保证有效步长（effective stepsize）的有界性。

另一方面，与直觉相反，原版 Adam（vanilla Adam）仍然极其流行。在不对其更新规则做任何修改的情况下，Adam 在实践中表现良好。鉴于发散理论的存在，这一点相当令人惊讶。更神秘的是，我们发现常被报告的

<figure class="fig-block">
<img src="/images/optimizer/fig_2_1.webp" alt="Fig. 2.1" loading="lazy">
<div class="fig-sub">*(a) [Reddi et al., 2018] 声称的发散区域　(b) 我们的贡献　(c) MNIST　(d) CIFAR-10*</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 2.1</span>(a)：[Reddi et al., 2018] 声称的 Adam 发散区域。他们先固定 $(\beta_1, \beta_2)$，然后再挑选一个问题来构造发散例子。(b)：我们在 $(\beta_1, \beta_2)$ 相图（phase diagram）中的贡献示意。我们先固定问题，再挑选 $(\beta_1, \beta_2)$。注意这与 (a) 是不同的设定，因此并不矛盾。**红色区域与蓝色区域的两条边界都依赖于批大小（batch size）（稍后给出）。**该区域的形状遵循我们解析条件的解。虚线满足 $\beta_1 = \sqrt{\beta_2}$。(c), (d)：在 MNIST 和 CIFAR-10 上，对 $\beta_1$ 与 $\beta_2$ 做大规模扫描时的训练损失。Adam 的表现与我们 (b) 中的理论刻画相吻合。</figcaption>
</figure>

超参数实际上满足前面所述的发散条件。例如，Kingma and Ba [2014] 声称 $(\beta_1, \beta_2) = (0.9, 0.999)$ 是"对所测试的机器学习问题的一个好选择"，而它确实是深度学习库中的默认设置。对于 GPT-3、Llama 系列、DeepSeek 系列等 LLM [Brown et al., 2020; Touvron et al., 2023; Liu et al., 2024]，$(\beta_1, \beta_2)$ 被选为 $(0.9, 0.95)$。**所有这些超参数都落在发散区域 $\beta_1 < \sqrt{\beta_2}$ 之内。**令人惊讶的是，我们并没有观察到发散问题，这些超参数反而取得了良好的性能，并且它们实际上显示出收敛的迹象。

为什么 Adam 在存在理论发散问题的情况下仍然表现良好？深度学习问题与该发散例子之间是否存在某种不匹配？我们仔细审视了这个发散例子，发现不匹配确实存在。具体而言，[Reddi et al., 2018] 是先选定 $(\beta_1, \beta_2)$，再挑选问题（准确地说，是 mini-batch 的数量 $n$）。也就是说，为了构造发散例子，他们会针对不同的 $(\beta_1, \beta_2)$ 改变 $n$。另一方面，在上面列出的 Adam 的实际应用中，从业者是在问题（或 $n$）固定之后才去调节超参数 $(\beta_1, \beta_2)$。

鉴于 Adam 的经验成功，我们猜想：当问题固定时，Adam 是可以收敛的。为了验证这一猜想，我们在 MNIST 和 CIFAR-10 的分类任务上运行 Adam，如 Figure 2.1 (c) 和 (d) 所示。虽然 Adam 在红色区域中的表现不稳定，但我们发现它在 Figure 2.1 中上方的蓝色区域里总是表现良好。这似乎表明：当问题固定时，Adam 在适当调节 $\beta_1$ 与 $\beta_2$ 之后，无需任何修改即可收敛。

在本节的其余部分，我们从理论上量化 Adam 在不同 $(\beta_1, \beta_2)$ 下的不同行为。我们表明，原版 Adam 在不做任何算法修改的情况下，会表现出两种性质截然不同的区域（regime）：在 $(\beta_1, \beta_2)$ 的安全区域（safe region）内，它可证明收敛到临界点（critical point）的一个邻域；而在危险区域（danger region）内，它可以发散到无穷。综合起来，这些结果揭示了 $(\beta_1, \beta_2)$ 平面上的一次发散–收敛相变（phase transition）。

我们进一步指出，临界边界 $(\beta_1^*, \beta_2^*)$ 是依赖问题的，尤其依赖于批大小（batch size）。这就给出了如何调节 $\beta_1$ 和 $\beta_2$ 的建议：当 Adam 表现不佳时，我们建议将 $\beta_2$ 按批大小的倒数调大，以越过阈值 $\beta_2^*$，然后再尝试 $\beta_1 < \sqrt{\beta_2}$。我们的建议得到了若干实证研究报告的支持，这些报告观察到在采用上述做法后 LLM 的训练性能有所提升。

**问题设定（Problem Setup）。** 在我们的分析中，我们对 ERM 问题 (1.1) 中的 $\ell_i(\theta)$ 和 $\ell(\theta)$ 作如下温和的假设。

> **假设 2.1（Lipschitz 光滑）** 我们假设 $\|\nabla \ell_i(\theta_1) - \nabla \ell_i(\theta_2)\|_2 \le L\|\theta_1 - \theta_2\|_2$，$\forall \theta_1, \theta_2 \in \mathbb{R}^d$；$\ell(\theta)$ 的下界是一个有限常数 $\ell^*$。

> **假设 2.2（仿射方差条件）** 我们假设 $\sum_{i=0}^{n-1}\|\nabla \ell_i(\theta)\|_2^2 \le D_1\|\nabla \ell(\theta)\|_2^2 + D_0$，$\forall \theta \in \mathbb{R}^d$，其中 $D_1, D_0 \ge 0$ 且不同时为零。

当 $n$、$L$、$D_0$ 和 $D_1$ 事先固定时，我们定义相应的问题类

<div class="math-block">
$$
\mathcal{F}^{n,f^*}_{L,D_0,D_1}(\mathbb{R}^d) := \left\{\ell(\theta) \;\middle|\; \ell(\theta) = \frac{1}{n}\sum_{i=0}^{n-1}\ell_i(\theta),\ \theta\in\mathbb{R}^d \text{ 且假设 2.1–2.2 对 } (L,D_0,D_1) \text{ 成立}\right\}. \tag{2.1}
$$
</div>

假设 2.1 中的 Lipschitz 条件是标准的。假设 2.2 中的"仿射方差"（affine variance）条件则相当一般。它最初由 [Bertsekas and Tsitsiklis, 2000] 提出，后来被 [Bottou et al., 2018] 以如下等价形式推广开来：

<div class="math-block">
$$
\frac{1}{n}\sum_{i=0}^{n-1}\|\nabla \ell_i(\theta) - \nabla \ell(\theta)\|_2^2 = \frac{1}{n}\left(\sum_{i=0}^{n-1}\|\nabla \ell_i(\theta)\|_2^2\right) - \|\nabla \ell(\theta)\|_2^2 \le \frac{D_1 - n}{n}\|\nabla \ell(\theta)\|_2^2 + \frac{D_0}{n},\quad \forall \theta \in \mathbb{R}^d. \tag{2.2}
$$
</div>

假设 2.2 弱于常用的"有界方差条件"（bounded variance condition），后者要求 $D_1 = n$，且不允许方差随梯度 $\|\nabla \ell(\theta)\|_2^2$ 增长。请注意 $D_1 = n$ 是相当受限的。**首先**，它甚至在凸二次最小化问题上都不成立，我们在 [Zhang et al., 2026] 的 Appendix A.2 中给出了证明。**其次**，正如我们稍后将详细阐述的，它排除了一些 SignSGD 的发散反例（SignSGD 等价于 $\beta_1 = \beta_2 = 0$ 的 Adam）。因此，在 $D_1 = n$ 下的分析可能无法揭示 Adam 的完整图景。

在这里，我们允许一般的 $D_1 \ge 0$。假设 2.2 也被有影响力的综述 [Bottou et al., 2018] 所推荐，因为它"相对温和"（relatively minor），且"允许方差在任意方向上按二次方增长"。我们在 [Zhang et al., 2026] 的 Sec. 2.1 中提供了关于假设 2.2 有效性的更多细节。

最后，我们强调我们没有加入有界梯度假设 $\|\nabla \ell(\theta)\| \le G$，而该假设在随机梯度方法的文献中被广泛使用。这对于揭示相变至关重要：若梯度先验有界，Adam 就不可能发散，而我们证明了在某些 $(\beta_1, \beta_2)$ 下发散确实可能发生。

### 2.1. [Reddi et al., 2018] 简要回顾

在陈述我们的理论结果之前，我们先复述 [Reddi et al., 2018] 的反例。他们考虑如下一维凸问题：最小化 $\frac{1}{n}\sum_{i=0}^{n-1}\ell_i(\theta)$，其中 $\theta \in [-1, 1]$，$n \ge 3$：

<div class="math-block">
$$
\ell_i(\theta) = \begin{cases} n\theta, & \text{当 } i = 0, \\ -\theta, & \text{其他情况}, \end{cases} \tag{2.3}
$$
</div>

注意 (2.3) 同时满足假设 2.1 和 2.2（其中 $D_1 = n^4 + n^3 - n^2$，$D_0 = 0$），因此我们的假设并不会先验地排除这个反例。这是一个可行集为 $\theta \in [-1, 1]$ 的约束问题；最优解为 $\theta^* = -1$。我们将他们的主要论断复述如下。

> **定理 2.1（[Reddi et al., 2018] 中的 Theorem 2）** 对任意固定的 $(\beta_1, \beta_2)$，只要满足 $\beta_1 < \sqrt{\beta_2}$，就存在一个足够大的 $n$，使得将 Adam 应用于函数 (2.3)（在循环采样下）会收敛到次优点 $\theta = 1$。

我们简要讨论该定理的发散条件。如 [Reddi et al., 2018] 的 Appendix B 中 Eq. (7) 所述，对每一组固定的 $(\beta_1, \beta_2)$，他们都需要一个"依赖于 $\beta_1$ 和 $\beta_2$ 的常数 $n$"。因此，他们需要用不同的 $n$ 才能在不同的 $(\beta_1, \beta_2)$ 下引发发散，这意味着所考虑的问题类随着 $(\beta_1, \beta_2)$ 而改变。

我们注意到，当用随机更新顺序替代循环顺序时，这些发散结果同样成立，这由 [Reddi et al., 2018, Theorem 3] 证明。因此，随机化并不能阻止发散。这与多块 ADMM 中经典的发散–收敛之争不同——在那种情形下，随机化可以作为一种有效的补救手段来阻止发散 [Chen et al., 2016; Sun et al., 2020]。【译者注：原文此处作 "di-convergence"，应为 "divergence–convergence"】此外，[Reddi et al., 2018] 的证明使用 $\eta_k \propto \frac{1}{\sqrt{k}}$，因此递减步长同样无法阻止发散。这些论断由 Figure 2.2 中的数值证据所支持。

为阻止发散，Reddi et al. [2018] 建议"对每个维度使用……不同的 $\epsilon$、$\beta_1$ 和 $\beta_2$。然而，这违背了自适应方法的初衷，因为它需要调节

<figure class="fig-block">
<img src="/images/optimizer/fig_2_2.webp" alt="Fig. 2.2" loading="lazy">
<div class="fig-sub">*(a) 循环更新顺序（cyclic update order）　(b) 随机更新顺序（randomized update order）　(c) 递减步长（diminishing stepsize）*</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 2.2</span>(a, b)：我们复现了 [Reddi et al., 2018] 的 Figure 1。Adam 的发散在循环更新顺序和随机更新顺序下都会发生，因此随机化无法阻止发散。由于他们考虑的是约束问题，这里的"发散"一词指的是卡在次优解 $\theta = 1$ 处。在图中，AMSGrad 是另一种方法，不是我们关注的重点。(c)：递减步长 $\eta_k = \frac{1}{\sqrt{k}}$ 同样无法阻止发散。</figcaption>
</figure>

一大组参数。"下面我们将说明，在我们的设定下，这种发散可以在不改变算法、也不引入新超参数的情况下被避免。关键在于以依赖问题的方式选取 $(\beta_1, \beta_2)$，尤其要依赖于 mini-batch 的数量 $n$（等价地，批大小）。重要的是，这并不需要对 $(\beta_1, \beta_2)$ 做逐坐标（per-coordinate）调节——而这正是 Reddi et al. [2018] 在讨论中提到的一个方向。

### 2.2. 主要结果

首先，我们证明在适当的问题依赖超参数下 Adam 是收敛的。

> **定理 2.2（大 $\beta_2$ 下的收敛结果）** 假设 Algorithm 1.1 满足：$0 \le \beta_1 < \sqrt{\beta_2} < 1$；$\beta_2$ 满足 $\beta_2 \in [0, 1)$，$\beta_2 \ge \gamma_1(n) := 1 - O\left(\frac{1-\beta_1^n}{n^5}\right)$；且 $\eta_k = \frac{\eta_0}{\sqrt{k}}$。对任意 $\ell(\theta) \in \mathcal{F}^{n,f^*}_{L,D_0,D_1}(\mathbb{R}^d)$，当 $T \in \mathbb{N}$ 足够大时，我们有
>
> 

<div class="math-block">
$$\min_{k\in[1,T]}\ \mathbb{E}\left[\min\left\{\frac{\|\nabla \ell(\theta_k)\|_2^2}{\sqrt{D_0}},\ \frac{\|\nabla \ell(\theta_k)\|_2^2}{2\sqrt{dD_1}}\right\}\right] = O\left(\frac{\log T}{(1-\beta_2)\sqrt{T}}\right) + O\left((1-\beta_2)\sqrt{D_0}\right). \tag{2.4}$$
</div>

<figure class="fig-block">
<img src="/images/optimizer/fig_2_3.webp" alt="Fig. 2.3" loading="lazy">
<div class="fig-sub">*(a) 批大小 vs. $\beta_2$　(b) 大 $\beta_2$ 且 $D_0 > 0$　(c) 大 $\beta_2$ 且 $D_0 = 0$*</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 2.3</span>(a)：Adam 在 MNIST 上、不同批大小与 $\beta_2$ 下的训练损失。趋势与我们的理论一致：当批大小较小时，我们需要更大的 $\beta_2$。这里我们使用默认的 $\beta_1 = 0.9$。(b) (c)：大 $\beta_2$ 的 Adam 在 $D_0 > 0$ 时收敛到临界点的一个邻域，在 $D_0 = 0$ 时收敛到精确的临界点。我们按理论使用递减步长 $\eta_k = 0.1/\sqrt{k}$。(c) 中的标注表示 $[\beta_1, \beta_2]$。</figcaption>
</figure>

定理 2.2 给出了一个正面结果：在大且依赖问题的 $\beta_2$ 下，Adam 是"安全"的。其次，我们证明了一个负面结果：小 $\beta_2$ 的 Adam 可能发散，且发散区域同样是依赖问题的。小 $\beta_2$ Adam 的发散表明"大 $\beta_2$"对于定理 2.2 是必要的。值得一提的是，Sign-SGD 是 $\beta_1 = \beta_2 = 0$ 时 Adam 的特例，因此下面的发散结果同样适用于 Sign-SGD。

<!-- 原文 L509–L869 -->


> **定理 2.3（小 $\beta_2$ 下的发散结果）** 对任意满足 $n \ge 3$、$D_1 \ge 2n^2$ 且 $D_0 \ge 0$ 的问题类 $\mathcal{F}^{n,f^*}_{L,D_0,D_1}(\mathbb{R}^d)$，存在一个 $\ell(\theta) \in \mathcal{F}^{n,f^*}_{L,D_0,D_1}(\mathbb{R}^d)$，使得当 $(\beta_1,\beta_2)$ 满足我们的解析发散条件（analytic divergence conditions）时，有
>
> 

<div class="math-block">
$$\|x_{k,i}\|,\ \|\nabla f(x_{k,i})\|,\ |f(x_{k,i})| \to +\infty. \tag{2.5}$$
</div>
>
> 该区域的大小依赖于 $n$，并且随着 $n$ 增长到无穷而扩张。

<figure class="fig-block">
<img src="/images/optimizer/fig_2_4.webp" alt="Fig. 2.4" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 2.4</span>(a)：在我们的反例上取 $n = 20$ 时，Adam 在着色区域内发散到无穷。该区域是通过在 NumPy 中求解我们的解析发散条件绘制出来的。蓝色曲线满足 $\beta_1 = \sqrt{\beta_2}$。(b)：当 $\beta_2$ 较小时，Adam 发散到无穷。(b) 中的标签表示 $[\beta_1,\beta_2]$。(c, d)：在我们的反例上分别取 $n = 10$ 与 $n = 50$、运行 Adam 50k 次迭代之后的最优性间隙（optimality gap）$|\theta - \theta^*|$。</figcaption>
</figure>

我们在定理 2.3 中的反例是基于一个一维二次目标函数构造的，下面给出它的具体形式。

考虑 $f(x) = \frac{1}{n}\sum_{i=0}^{n-1} f_i(x)$，其中 $n \ge 3$、$x \in \mathbb{R}$，并把 $f_i(x)$ 定义为：

<div class="math-block">
$$f_i(x) =
\begin{cases}
\frac{1+(n-1)a}{2}\,x^2, & i = 0,\\[6pt]
-\frac{a}{2}\,x^2, & i = 1,\dots,n-1,
\end{cases} \tag{2.6}$$
</div>

其中 $a > 0$ 是任意有限正常数。把所有的 $f_i(x)$ 加起来，可以得到

<div class="math-block">
$$f(x) = \frac{x^2}{2n}. \tag{2.7}$$
</div>

因此，对任意有限正数 $a > 0$，$f(x)$ 都属于 $\mathcal{F}^{n,f^*}_{L,D_0,D_1}(\mathbb{R}^d)$。例如，当 $a = 1/(n-1)^2$ 时，我们有 $D_1 = \frac{19}{8}n^2$、$D_0 = 0$，并且 $f(x)$ 有下界，其最优点为 $x^* = 0$。进一步地，它满足假设 2.2（仿射方差条件），但不满足有界方差条件（bounded variance condition）——后者把 $D_1$ 限制为 $n$。

函数 (2.6) 是在 [Reddi et al., 2018] 的基础上修改得到的，但我们允许迭代点、梯度和函数值发散到无穷。我们注意到 Sign-SGD 是 $\beta_1 = \beta_2 = 0$ 时 Adam 的特例，因此该发散结果同样适用于 Sign-SGD。

为了把这个反例背后的直觉讲清楚，我们在图 2.5 中展示了 Adam 在反例 (2.6) 上的动力学。这里，当红色力（向右）压过绿色力（向左）时就发生发散，反之则发生收敛。当 $\beta_1$ 和 $\beta_2$ 都较小（如 (a) 中所示）时，$v_k$ 的快速变化提供了"与时俱进"的归一化（up-to-date normalization），这削弱了绿色力的强度，从而导致发散。使用更大的 $\beta_2$（如 (b) 中所示）可以避免发散，此时 $v_k$ 的变化被放缓，绿色力压过红色力。在 (c, d) 中，取正的 $\beta_1$（例如 0.5 或 0.9）会进一步帮助压缩红色力。

把正面结果（定理 2.2）与负面结果（定理 2.3）结合起来，我们确立了 Adam 在改变 $(\beta_1,\beta_2)$ 组合时从发散到收敛的一个相变（phase transition）。据我们所知，这是首个针对未修改的（unmodified）Adam 的收敛性保证，也是文献中首次报道 $(\beta_1,\beta_2)$ 二维平面上的相变，为 Adam 提供了严格的理论保证。

<figure class="fig-block">
<img src="/images/optimizer/fig_2_5.webp" alt="Fig. 2.5" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 2.5</span>(a,b,c,d)：在反例 (2.6) 上取 $a = 1$、$n = 3$ 时，Adam 在不同 $\beta_1$ 与 $\beta_2$ 下的动力学。最优点为 $x^* = 0$。(a)：Adam 发散。(b, c, d)：Adam 收敛。当红色力压过绿色力时发生发散，这发生在 $\beta_2$ 较小或等于 0 的情形，即 (a) 中所示。当 $\beta_2$ 较大时绿色力变得占主导，如 (b) 中所示。与 (b) 相比，(c, d) 中的 $\beta_1 = 0.5$ 进一步帮助压缩了红色力。</figcaption>
</figure>

> **备注 1：收敛到临界点的邻域。**
>
> 当 $D_0 > 0$ 时，Adam 收敛到临界点的一个邻域，而不是精确的临界点。我们强调，这并不是分析上的局限所致，这一现象在实践中同样被观察到：即便对于 $D_0 > 0$ 的简单凸二次函数，带递减步长（diminishing stepsize）的 Adam 也无法达到精确为零的梯度（见图 2.3 (b)）。在不可实现情形（non-realizable case，$D_0 > 0$）下，收敛到临界点邻域对于随机方法来说是普遍的，包括常步长 SGD [Luo, 1991; Bertsekas, 1997; Yan et al., 2018; Yu et al., 2019; Liu et al., 2020] 与递减步长 RMSProp [Zaheer et al., 2018; Shi et al., 2020]。
>
> 在可实现情形（realizable case，即 $D_0 = 0$）下，定理 2.2 表明 Adam 可以收敛到临界点。这与我们图 2.3 (c) 中的数值结果一致。定理 2.2 中的收敛速率与 SGD 在相同条件下的收敛速率相当。

> **备注 2：$\beta_2$ 与批大小（batch size）。**
>
> 关于 $\beta_2$ 的条件 $\beta_2 \ge \gamma_1(n) = 1 - \mathcal{O}\left(\frac{1-\beta_1^n}{n^5}\right)$ 是问题依赖的（problem-dependent），并且它随着 mini-batch 数量 $n$ 的增大而增大。这表明当 $n$ 较大时我们需要更大的 $\beta_2$，或者等价地，当批大小（batch size，即 $D/n$）较小时我们需要更大的 $\beta_2$。（$D$ 表示总样本量。）这与我们在图 2.3 (a) 中的实验一致：在 MNIST 上，更小的批大小 $D/n$（等价于更大的 $n$）需要更大的 $\beta_2$ 才能达到较小的损失。注意，我们并不声称该 $\beta_2$ 阈值是紧的（tight）。收紧 $\beta_2$ 的阈值将是一个有趣的未来方向。

> **备注 3：对 LLM 预训练的指导。**
>
> 我们的发散—收敛理论表明，当 $n$ 较大时更大的 $\beta_2$ 是必要的。这等价地表明，当批大小（即 $D/n$）较小时需要更大的 $\beta_2$。这一信息可以为 LLM 预训练中的超参数调优提供指导，并已被多篇文献所证实。我们列出如下一些数值证据。
>
> - Srećković et al. [2025]："Zhang et al. [2022] 表明更大的 $\beta_2$ 能显著改善小批量（small-batch）训练，Marek et al. [2025] 强调了在这一情形下缩放 $\beta_2$ 的重要性。"
>
> - Zhang et al. [2024a] 强调："更大的 $\beta_2$（从 0.95 增大到 0.99 或 0.999）显著改善小批大小训练……与 [Zhang et al., 2022] 中的发现一致。"
>
> - Porian et al. [2024] 报告："增大 $\beta_2$（从 0.95 到 0.999）在较低批大小下是必要的……这与理论工作 [Zhang et al., 2022] 相吻合。"

> **备注 4：$\beta_2$ 总是越大越好吗？**
>
> 为了保证收敛，定理 2.2 表明 $\beta_2$ 需要大于一个依赖于批大小的阈值 $\beta_2^*$。但在 $[\beta_2^*, 1)$ 这个范围内最优的 $\beta_2$ 是什么？我们基于当前结果给出一个初步讨论。
>
> 在定理 2.2 中，速率包含常数 $\frac{1}{1-\beta_2}$，它在 $\beta_2 \to 1$ 时被放大。我们注意到，这种依赖在某种程度上是不可避免的，因为它内嵌在 Adam 的设计之中：当 $\beta_2 = 1$ 且初始 $v_0 = 0$ 时，$v_k$ 恒等于 0，Adam 就没有良好定义（not well-defined）。因此，我们的理论界必须自然地刻画这一最坏情形下的奇异性。尽管如此，只要 $\beta_2 \in [0, 1)$，(2.4) 中的界仍然严格有界且有效。在诸如 $\beta_2 = 0.95$ 或 $0.999$ 的实际场景中，这对应于 20 或 1000 的有限乘子。
>
> 定理 2.2 表明：在收敛区间 $[\beta_2^*, 1)$ 内，更大的 $\beta_2$ 并不一定更好。这与 LLM 中的经验观察趋势一致：当 Adam 在 $\beta_2 = 0.95$ 下收敛时，更大的 $\beta_2$（例如 0.999）反而可能带来更差的性能 [Wortsman et al., 2023; Bai et al., 2025]。
>
> 在理论上，寻找最优的 $\beta_2$ 需要付出多得多的努力，我们把它留作未来方向。在经验上，[Marek et al., 2025] 给出了一个启发式策略，对实践者可能有帮助：从常用选择出发，例如 $\beta_2 = 0.95$；如果我们要把批大小从 $B_1$ 缩放到 $B_2$，就把 $\beta_2$ 改为 $\beta_2^{B_2/B_1}$。该策略与我们的理论一致。这一调参策略最近被 Marin——一个开放的 LLM 预训练项目——所采用 [Held, 2026]。

> **备注 5：对 SignSGD 与 Muon 的含义。**
>
> 定理 2.3 直接蕴含 SignSGD（即 $\beta_1 = \beta_2 = 0$ 的 Adam）在 $n \ge 3$ 时可以发散。进一步地，由于 SignSGD 是 $\beta = 0$ 且矩阵大小等于 1 的 Muon [Jordan et al., 2024]，同样的发散也适用于这一配置下的 Muon。
>
> 人们也可以很容易地用对角矩阵把反例 (2.6) 推广到矩阵变量情形。据此，我们猜想在问题依赖的 $\beta$ 下，Muon 也存在一个发散—收敛相变。
>
> 我们注意到，有界方差假设（把 $D_1$ 限制为 $n$）把我们的反例 (2.6) 排除在所考虑的函数类之外，在那种情形下 SignSGD 会以 $\eta_k = \eta_0/\sqrt{k}$ 收敛到临界点的邻域。然而，有界方差下的分析并不能揭示 SignSGD 真实的发散行为。我们的反例满足假设 2.2（其中 $D_1 \ge 2n^2$）但不满足有界方差，这为放松该假设提供了额外的动机。一个耐人寻味的开放问题是，是否存在更多满足 $D_1 \in (n, 2n^2)$ 的反例。我们把它留作未来研究。

**来自 Adam 作者的致谢。** 最后，我们的结果被 Adam 的作者在 [ICLR 2025 Test of Time speech] 中提及，用于 [grounding Adam theoretically]（为 Adam 奠定理论基础）。

<!-- 原文 L870–L979 -->


### 2.3 定理 2.2 的关键引理

这里，我们总结定理 2.2 背后的关键挑战。

<figure class="fig-block">
<img src="/images/optimizer/fig_2_6.webp" alt="Fig. 2.6" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 2.6</span>当 $\beta_2$ 变化时 Adam 更新方向变化的示意图。</figcaption>
</figure>

我们的关键洞察如图 2.6 所示：我们发现，Adam 的更新方向 $\mathbb{E}\left(\frac{m_k}{\sqrt{v_k}}\right)$ 在 $\beta_2$ 较大时接近 $\nabla\ell(\theta_k)$（从而导致收敛），而在 $\beta_2$ 较小时开始偏离到相反方向（从而导致发散）。

#### $\frac{1}{\sqrt{v_k}}$ 在 $\beta_2$ 较大时的集中性效应

在技术层面，我们发现当 $\beta_2$ 较大时，$\frac{1}{\sqrt{v_k}}$ 集中在 $\frac{1}{\sqrt{\mathbb{E}_k(v_k)}}$ 附近。特别地，我们证明：

<div class="math-block">
$$
\frac{1}{\sqrt{v_k}} \approx \frac{1}{\sqrt{\mathbb{E}_k(v_k)}}, \quad \text{w.h.p., 当 } \beta_2 \text{ 较大时。}
\tag{2.8}
$$
</div>

因此，在这种情形下，$-\frac{\nabla\ell_{\tau_k}(\theta_k)}{\sqrt{v_k}}$ 成为一个下降方向，即

<div class="math-block">
$$
\mathbb{E}_k\left(\frac{\nabla\ell_{\tau_k}(\theta_k)}{\sqrt{v_k}}\right) \approx \frac{\mathbb{E}_k\left(\nabla\ell_{\tau_k}(\theta_k)\right)}{\sqrt{\mathbb{E}_k(v_k)}} = \frac{\nabla\ell(\theta_k)}{\sqrt{\mathbb{E}_k(v_k)}},
$$
</div>

它位于梯度方向 $\nabla\ell(\theta_k)$ 的对偶锥（dual cone）中。**为什么大的 $\beta_2$ 会有帮助？** 直观上，这是因为大的 $\beta_2$ 减缓了 $v_k$ 的变化，从而其行为在很大程度上变得可预测。处理动量 $m_k$ 需要额外的工作。我们通过一个新的势函数（potential function）来处理它，为简洁起见，此处略去细节。

分析中的主要挑战在于，$v_k$ 是一个随机变量，并且它出现在分母中。这使得整个系统成为一个随机非线性动力系统，一般而言难以分析。此外，$v_k$ 有可能取到 0，这带来了额外的困难。

我们在引理 2.1 中证明 (2.8)，并且该结果无需对随机梯度施加任何有界性条件。我们通过利用 Adam 的两个特殊性质来证明这一结果：(1) 随机梯度在 $v_k$ 中具有"几何和"（geometric sum）结构。(2) 随机梯度的索引是从一个有限索引集中均匀采样得到的。借助这两个特殊性质，我们发现当 $\beta_2$ 较大时，$\frac{1}{\sqrt{v_k}}$ 的行为在很大程度上是可预测的。

> **引理 2.1（Adam 预条件子的集中性，简化版）** 考虑与定理 2.2 相同的条件。对任意 $0 < \delta \le \frac{1}{4n}$，存在充分大的 $k$，使得以至少
>
> 

<div class="math-block">
$$
> 1 - n\exp\left(-\frac{\delta^2}{(1-\beta_2)\left(\frac{28}{3n} + \frac{8}{3\delta}\right)}\right)
> $$
</div>
>
> 的概率，我们有如下集中性界（concentration bound）：
>
> 

<div class="math-block">
$$
> \frac{C_{lower}}{\sqrt{\mathbb{E}_k(v_{l,k})}} \le \frac{1}{\sqrt{v_{l,k}}} \le \frac{C_{upper}}{\sqrt{\mathbb{E}_k(v_{l,k})}},
> \tag{2.9}
> $$
</div>

> 其中 $v_{l,k}$ 表示 $v_k$ 的第 $l$ 个分量，$\mathbb{E}_k(\cdot) = \mathbb{E}(\cdot \mid \mathcal{F}_k)$ 是条件期望，$C_{lower}, C_{upper}$ 定义如下，并且二者在 $\beta_2 \to 1$ 时都趋于 1。
>
> 

<div class="math-block">
$$
> C_{lower} := 1 - (1-\beta_2)\frac{4n}{(1-2n\delta)\beta_2^n}, \qquad
> C_{upper} := \left(1 - (1-\beta_2)\frac{8n}{(1-2n\delta)\beta_2^n}\right)^{-1/2}.
> $$
</div>

#### 证明思路

在技术上，该集中性结果通过两步建立：(i) 我们将 $\frac{1}{\sqrt{v_k}}$ 的动态映射到一列独立同分布（i.i.d.）Bernoulli 随机变量的动态上，后者天然有界，因而分析起来容易得多；(ii) 我们通过若干解耦（decoupling）步骤将动态映射回来。步骤 (i) 与 (ii) 使我们能够用有界的 Bernoulli 代理（proxy）来追踪可能无界的随机变量序列的动态。该集中性结果在引理 2.1 中给出。引理 2.1 可以作为分析 Adam 类算法的通用工具。

<!-- 原文 L980–L1268 -->


## 3. Transformer 为什么需要 Adam：对 Hessian 的探究

本节主要基于：

- *Why Transformers Need Adam: A Hessian Perspective.*
  Yushun Zhang, Congliang Chen, Tian Ding, Ziniu Li, Ruoyu Sun, Zhi-Quan Luo.
  Advances in Neural Information Processing Systems (NeurIPS), 2024.
- *Towards Quantifying the Hessian Structure of Neural Networks.*
  Zhaorui Dong$^*$, Yushun Zhang$^*$, Jianfeng Yao, Ruoyu Sun
  （$^*$：同等贡献。按字母序排列。）
  IEEE Transactions on Information Theory, 2026.
- *Adam-mini: Use Fewer Learning Rates To Gain More.*
  Yushun Zhang$^*$, Congliang Chen$^*$, Ziniu Li, Tian Ding, Chenwei Wu, Diederik P. Kingma, Yinyu Ye, Zhi-Quan Luo, Ruoyu Sun.
  （$^*$：同等贡献。）
  International Conference on Learning Representations (ICLR), 2025.

收敛性结果说明了：在依赖具体问题的调参（problem-dependent tuning）下，Adam 可以是安全的，但它并没有告诉我们 Adam 何时优于 SGD。事实上，Adam 的实际优势并非普遍存在：Adam 在 Transformer 这类复杂的现代 NN 上显著优于 SGD；在 CNN 上与 SGD 表现相当；而与此同时，在简单的随机高斯二次问题上表现劣于 GD（见 Figure 3.1）。这些现象引出了这样一个问题：Transformer 中究竟有什么特殊结构使得 Adam 有用？

<figure class="fig-block">
<img src="/images/optimizer/fig_3_1.webp" alt="Fig. 3.1" loading="lazy">
<div class="fig-sub">（a）Adam 在高斯二次目标函数上的表现<br>（b）Adam 在 Transformer 上的表现</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.1</span>Adam 的实际优势并非普遍存在。(a) 在简单的随机高斯二次问题上，Adam 的表现劣于 GD。(b) 在一个具有 200M 参数的 Transformer 上，Adam 显著优于 SGD。所有方法都通过大规模的超参数搜索进行了充分调优。</figcaption>
</figure>

**Adam 作为对角预条件子（diagonal preconditioner）。** 在本节中，我们把 Algorithm 1.1 中的 Adam 优化器解释为一种对角预条件（diagonal preconditioning）方法：

<div class="math-block">
$$
\theta_{k+1} = \theta_k - \eta_k \operatorname{Diag}(v_k)^{-\frac{1}{2}} m_k := \theta_k - \eta_k D_{\mathrm{Adam}}^{-\frac{1}{2}} m_k, \tag{3.1}
$$
</div>

其中预条件子 $D_{\mathrm{Adam}} \in \mathbb{R}^{d\times d}$ 是一个对角矩阵。

在数值线性代数中，对角预条件子的效力已知依赖于 Hessian 的结构——它是对角的、三对角的、对角占优的，还是其他形态 [Forsythe and Straus, 1955; Sun and Ye, 2021; Qu et al., 2022; Das et al., 2024]。对角预条件子通常在稠密 Hessian 上表现不佳，因为它们无法刻画主导曲率的非对角耦合。Figure 3.1 (a) 中的随机高斯二次问题按其构造就具有稠密的 Hessian，我们推测这种稠密性是 Adam 在该场景下表现不佳的主要原因。

为了检验这一假设，我们在不同的高斯二次设定下，通过改变 Hessian 的结构、规模以及条件数，数值研究了 $D_{\mathrm{Adam}}$ 的有效性。Figure 3.2 中的结果揭示了一个清晰的趋势：Hessian 越接近对角，Adam 的表现就稳定地越好。这一发现进一步支持了如下观点：对角预条件子与底层 Hessian 结构之间的相互作用，是决定 Adam 表现的关键因素。

<figure class="fig-block">
<img src="/images/optimizer/fig_3_2.webp" alt="Fig. 3.2" loading="lazy">
<div class="fig-sub">（a）$r$ 随维度 $d$ 的变化（横轴：维度 $d$，Dimension $d$；纵轴：对角元与非对角元之比，Diagonal-over-off-diagonal Ratio；色标：条件数之比 $r$，Ratio of Condition Number $r$）<br>（b）$r$ 随条件数 $\kappa$ 的变化（横轴：条件数，Condition Number $(H_b)$；纵轴：对角元与非对角元之比，Diagonal-over-off-diagonal Ratio；色标：条件数之比 $r$，Ratio of Condition Number $r$）</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.2</span>Adam 的预条件子 $D_{\mathrm{Adam}}$ 在不同 Hessian 结构上的有效性。纵轴记作 $\tau \in [0, 1]$，用作 Hessian 对角性（diagonality）的度量；$\tau$ 的值越小，Hessian 越接近一个对角矩阵。在热力图中，黄色对应于 $D_{\mathrm{Adam}}$ 有效降低 Hessian 条件数的情形，而蓝色表示它无效的情形。在不同的 Hessian 规模与条件数下，我们发现当 Hessian 稠密时 $D_{\mathrm{Adam}}$ 的效果更差。</figcaption>
</figure>

那么，Transformer 中究竟是什么结构让 Adam 有用？接下来我们将表明，NN 与 Transformer 的 Hessian 具有特殊结构：随着训练的推进，它们趋近于近块对角（near-block-diagonal）结构。更进一步，Transformer 的 Hessian 不仅是块结构化的，而且是强烈块异质的（block-heterogeneous）。我们将从理论与实验两方面验证，正是这两个事实共同使得 Adam 优于 SGD。

**1 隐层 NN 的 Hessian。** 我们发现 NN 的 Hessian 远非一般的稠密矩阵。让我们从一个 1 隐层网络开始：

<div class="math-block">
$$
f(W, V; x) = V\sigma(Wx) \in \mathbb{R}^{C}, \tag{3.2}
$$
</div>

其中 $W \in \mathbb{R}^{m\times d}$ 是隐层权重矩阵，$V \in \mathbb{R}^{C\times m}$ 是输出权重矩阵，$\sigma$ 为 ReLU。这里 $d, m, C$ 分别表示输入维度、隐层维度（即神经元个数）以及输出维度（即类别数）。输出随后被送入交叉熵（Cross-Entropy, CE）损失，我们将其记作 $\ell(\theta)$，其中 $\theta = (\operatorname{vec}(W^\top)^\top, \operatorname{vec}(V^\top)^\top)^\top \in \mathbb{R}^{md+mC}$，即两个矩阵按行展开（row-wise flattening）后的拼接。

我们现在在这个简单的 1 隐层网络上考察 Hessian $\nabla^2\ell(\theta)$，其中 $m = 8$，$d = C = 500$。如 Figure 3.3 所示，该 Hessian 具有复合结构：

- **结构 1：块对角（block-diagonal）。** 层内 Hessian 子矩阵呈现近块对角形态，其中一个块对应于与某一个输出神经元相连的参数，

<figure class="fig-block">
<img src="/images/optimizer/fig_3_3.webp" alt="Fig. 3.3" loading="lazy">
<div class="fig-sub">（a）初始化时的 Hessian<br>（b）训练进行到 50% 步数时的 Hessian<br>（c）训练进行到 100% 步数时的 Hessian<br>（d）初始化时的 Hessian<br>（e）训练进行到 50% 步数时的 Hessian<br>（f）训练进行到 100% 步数时的 Hessian</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.3</span>(a-c)：在高斯合成数据、CE loss 下，1 隐层网络的 Hessian。在初始化时，我们在 $H_{wv}$ 中观察到"块循环（block-circulant）"形态，在 $H_{ww}$ 与 $H_{vv}$ 中观察到近块对角结构（共有 $m + C = 508$ 个块）。我们把它称为"块循环-块对角矩阵（block-circulant-block-diagonal matrix）"。我们注意到，$H_{wv}$ 中的"块循环"形态随训练而消失，而 $H_{ww}$ 与 $H_{vv}$ 中的近块对角形态则被保留下来。(d-f)：4 层网络的 Hessian。我们在远距离的层间（distant inter-layer）Hessian 中观察到额外的稠密块。其他结构与 1 隐层网络中的结构类似。</figcaption>
</figure>

  即 $W \in \mathbb{R}^{m\times d}$ 或 $V \in \mathbb{R}^{C\times m}$ 中的一行。该结构在训练过程中持续存在。在本例中，$m = 8$ 且 $C = 500$，因此我们在隐层与输出层分别观察到 8 个与 500 个块。

- **结构 2：块循环（block-circulant）。** 在随机初始化时，层内 Hessian 子矩阵呈现带有周期性条纹的"近块循环"形态。该结构在训练过程中消失。

**深层 NN 的 Hessian。** 类似的结构同样存在于更深的 NN 中，并且在初始化时具有更丰富的复合结构。我们现在把上述 (3.2) 扩展为一个 4 层网络：

<div class="math-block">
$$
f(W, V; x) = W_4\sigma(W_3\sigma(W_2\sigma(W_1x))) \in \mathbb{R}^{C}, \tag{3.3}
$$
</div>

其中 $W_1 \in \mathbb{R}^{m\times d}$，$W_2, W_3 \in \mathbb{R}^{m\times m}$，$W_4 \in \mathbb{R}^{C\times m}$ 是权重矩阵。当 $d = m = C = 500$ 时，我们在 Figure 3.3 中观察到以下现象：

- **结构 1：块对角（block-diagonal）。** 层内 Hessian 子矩阵呈现近块对角形态，其中一个块对应于与某一个输出神经元相关联的参数，即 $W_i$ 中的一行，$i = 1, \cdots, 4$。该结构在训练过程中持续存在。在本例中，$m = C = 500$，因此我们在每一层都观察到 500 个块。

- **结构 2：块循环（block-circulant）。** 在随机初始化时，相邻的层内 Hessian 子矩阵呈现带有周期性条纹的"近块循环"形态。该结构在训练过程中消失。

- **结构 3：稠密（dense）。** 在随机初始化时，远距离的层间（distant inter-layer）Hessian 子矩阵呈现稠密形态。该结构在训练过程中消失。

我们将关键观察总结如下。

**观察 1.** 浅层与深层 NN 的 Hessian 在初始化时分别呈现为"块循环-块对角（block-circulant-block-diagonal）"矩阵与"稠密-块循环-块对角（dense-block-circulant-block-diagonal）"矩阵。

**观察 2.** 训练倾向于把这些矩阵简化向"近块对角"矩阵，其中一个块对应权重矩阵中的一行。

**Transformer 的 Hessian。** 在 Figure 3.4 中，我们在 Transformer 中观察到类似的现象：对大多数模块（包括 MLP），每个 Hessian 块对应权重矩阵的一行；对 Query 与 Key 模块，每个块对应一个 head。这种按 head 划分的结构，是 head 之间固有的并行计算的直接结果。

<figure class="fig-block">
<img src="/images/optimizer/fig_3_4.webp" alt="Fig. 3.4" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.4</span>(a-f)：Transformer 中不同模块的 Hessian。</figcaption>
</figure>

**MSE loss 下线性网络的直觉。** 这里我们就"为何块结构会出现在 NN 的 Hessian 中"以及"为何一个块对应权重矩阵中的一行"给出简单的直觉。我们揭示其来源在于大矩阵变量的连续乘法（consecutive multiplication of large matrix variables）。

我们从无 ReLU 激活的线性 NN 中的一层开始：$y = Wx = [w_1^\top x; \cdots; w_m^\top x]$。一个线性代数事实是：第 $i$ 个神经元 $y_i$ 的变化只依赖于 $W$ 的第 $i$ 行，即 $w_i^\top$，而不依赖于其他行。这构成了块对角形态的基础：一个块对应 $W$ 的一行。

上述线性代数事实也有助于解释 1 隐层线性 NN 情形下的"块循环-块对角"形态。根据矩阵乘法的定义，有些连接（links）是连通的，而有些则不是。如 Figure 3.5 所示，任意一对连通的连接会在损失中产生一个乘性关系，这进一步给出一个非零的 Hessian 元素；而未连通的一对则给出一个趋于零（vanishing）或恰好为零的 Hessian 元素。

我们可以进一步利用这一观察来预测深层线性网络的 Hessian 结构。问题于是变成："在 NN 计算图中，任意两条相距较远的连接之间是否存在一条连通的路径。"对深层线性网络，答案基本上总是肯定的。这解释了结构 3 中观察到的稠密形态。

我们指出，上述讨论对建立直觉是有用的，但它并不是一个严格的论证。更进一步，它并未完全解释为何层内成分会在训练过程中消失。严格的

<figure class="fig-block">
<img src="/images/optimizer/fig_3_5.webp" alt="Fig. 3.5" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.5</span>NN 的 Hessian 结构可以通过其计算图来理解：任意一对连通的连接会在损失中产生一个乘性关系，这进一步给出一个非零的 Hessian 元素；而未连通的一对则给出一个趋于零或恰好为零的 Hessian 元素。</figcaption>
</figure>

理论需要推导显式的 Hessian 表达式，并在网络规模增长时分析每个 Hessian 块的渐近谱。

证明中的主要技术挑战来自 ReLU 非线性与不可分离（non-separable）的交叉熵损失。在这种情况下，我们通过实验发现，矩阵规模需要足够大才能抵消非对角信号（见下文 Figure 3.6）。我们将关键洞见总结如下。

**关键洞见.** NN 的特殊 Hessian 结构源于大矩阵变量的连续乘法。

我们指出，近块对角 Hessian 最早由 [Collobert, 2004] 在一个简单的 NN 上通过实验报道，该作者将其归因于 CE loss。我们的发现挑战了这一传统观点，并表明 CE loss 并非关键所在。相反，矩阵乘积才是主要来源。

### 3.1 严格理论（Rigorous Theory）

我们现在就 (3.2) 中 1 隐层 NN 的 Hessian 结构给出严格的理论。主要的技术挑战来自"非线性"，即 CE loss 与 ReLU 激活。我们引入随机矩阵理论（random matrix theory）中的新方法来处理它们。我们揭示：所报道的 Hessian 结构来自两种力量的混合——一种植根于矩阵乘积定义的"静态力量（static force）"，以及一种由训练产生的"动态力量（dynamic force）"。

**"静态力量"塑造层内结构。** 如上所述，静态力量源自矩阵乘法，并且在非线性 NN 中矩阵规模需要足够大。我们现在给出随机初始化下的严格结论。我们发现，块对角性的程度随输出维度 $C$ 增长。这一点在 Figure 3.6 的数值结果中也可以观察到：Hessian 中的背景噪声随 $C$ 的增大而消失。这表明较大的 $C$ 对该结构是必要的。

> **定理 3.1（单隐层网络，简化版）** 考虑 (3.2) 的 Hessian。假设输入数据矩阵 $X = (x_1, \cdots, x_N) \in \mathbb{R}^{d\times N}$ 的每个元素都独立同分布地服从 $N(0, 1)$。假设 $W$ 与 $V$ 中的模型权重由 LeCun 初始化给出。那么对任意固定的 $m \ge 3$，设 $d, N \to \infty$，$\frac{d}{N} \to \gamma \in (0, +\infty)$，则有
>
> 

<div class="math-block">
$$
> \lim_{d,N\to\infty} \frac{\mathbb{E}\!\left[\left\|\frac{\partial^2\ell(\theta)}{\partial w_i \partial w_j^\top}\right\|_F^2\right]}{\mathbb{E}\!\left[\left\|\frac{\partial^2\ell(\theta)}{\partial w_i \partial w_i^\top}\right\|_F^2\right]} = O(1/C), \qquad \lim_{d,N\to\infty} \frac{\mathbb{E}\!\left[\left\|\frac{\partial^2\ell(\theta)}{\partial v_i \partial v_j^\top}\right\|_F^2\right]}{\mathbb{E}\!\left[\left\|\frac{\partial^2\ell(\theta)}{\partial v_i \partial v_i^\top}\right\|_F^2\right]} = O(1/C^2), \tag{3.4}
> $$
</div>
>
> 其中 $C$ 表示输出维度，即类别数。

<!-- 原文 L1269–L1508 -->


<figure class="fig-block">
<img src="/images/optimizer/fig_3_6.webp" alt="Fig. 3.6" loading="lazy">
<div class="fig-sub">(a) C = 10　(b) C = 100　(c) C = 1000</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.6</span>单隐层网络的隐层 Hessian $H_{ww}$。该网络有 8 个隐层神经元。我们观察到，随着 $C$ 增大，$H_{ww}$ 中的块对角 Hessian 结构变得越来越清晰。</figcaption>
</figure>

#### “Dynamic force”（动态力）抹去层内分量

通过对 Hessian 表达式做直接计算可以看出，层内“块循环”（block-circulant）分量的量级与最优性间隙（optimality gap）成正比。即：

<div class="math-block">
$$
\frac{\partial^{2}\ell(\theta)}{\partial w_i\,\partial v_j^{\top}}
\approx
\begin{bmatrix}
0 & \cdots & a_{1,i} & 0 & \cdots & 0\\
\vdots & \ddots & \vdots & \vdots & \ddots & \vdots\\
0 & \cdots & a_{d,i} & 0 & \cdots & 0
\end{bmatrix}
\in\mathbb{R}^{d\times m},\quad
\text{and}\ \ a_{d',i}=\mathcal{O}\big(\ell(\theta)-\ell^{*}\big),\ \ d'\in[d].
\tag{3.5}
$$
</div>

因此，随着训练推进，层内分量预计会收缩。证明是直接的，这里我们省略详细计算。

上述计算表明，跨层分量的 Hessian 与最优性间隙成正比（即 $\mathcal{O}(\ell(\theta)-\ell^{*})$），而最优性间隙需要适当的训练才会消失。一旦它消失，又会反过来加速训练过程，从而形成一个正反馈回路。在经验上，近期工作 [Abreu et al., 2025] 在 LLM 预训练中比较了完整的 Gauss–Newton（GN）方法与逐层（layer-wise）GN 近似版本，发现逐层版本在最终性能上的退化可以忽略不计。这表明，当与合适的优化器配合使用时，跨层 Hessian 的影响可以被忽略。

#### Theorem 3.1 的证明思路

我们重点说明证明中的一些关键技术贡献。主要挑战在于刻画*相依*（dependent）随机矩阵乘积 $X\Lambda X^{\top}$ 的极限谱，其中 $X\in\mathbb{R}^{d\times N}$ 的每个元素都服从 i.i.d. Gaussian，而 $\Lambda\in\mathbb{R}^{N\times N}$ 是一个*相依*于 $X$ 的对角矩阵。

相依矩阵乘积是随机矩阵理论（random matrix theory）中的一个非标准问题。对于我们所关心的矩阵，我们发现了一个额外的结构：$X$ 与 $\Lambda$ 之间的相依性完全来自 ReLU 激活与 CE loss，并且它随着 $d\to\infty$ 而减弱，我们将这一现象称为“渐近独立性”（asymptotic independence）。借助这一观察，我们通过两个步骤得到了 $X\Lambda X^{\top}$ 的极限谱：第一，我们提出一个基于 *Lindeberg 插值原理*（Lindeberg interpolation principle）[Lindeberg, 1922; Pastur, 2020] 的解耦（decouple）策略来处理这种相依性；第二，在解耦之后，我们应用广义 Marcenko–Pastur（GMP）律 [Marčenko and Pastur, 1967] 来刻画其谱。

Lindeberg 原理最初是中心极限定理（CLT）的一个优美证明 [Lindeberg, 1922]，其做法是把随机变量逐步替换为 Gaussian 变量，并证明在一定条件下这种替换的影响可以忽略。Lindeberg 原理同样适用于随机矩阵 [Chatterjee, 2006; Götze et al., 2015; Pastur, 2020]。我们发现这类方法对于处理我们情形中的渐近独立性很有用。

现在我们说明我们的证明策略。我们以输出权重 $V$ 中第 $i$ 行对应的 Hessian 块（记作 $H_{ii}$）为例。对于 $H_{ii}$，在 CE loss 下它有如下表达式：

<div class="math-block">
$$
H_{ii}=\frac{1}{N}\sum_{n=1}^{N}p_{n,i}\big(1-p_{n,i}\big)x_nx_n^{\top},
\qquad
p_{n,i}:=\frac{\exp\big(v_i^{\top}x_n\big)}{\sum_{c=1}^{C}\exp\big(v_c^{\top}x_n\big)}.
\tag{3.6}
$$
</div>

目标是当 $N$ 与 $d$ 成比例增长时，求出 $\|H_{ii}\|_{F}^{2}$ 的极限。

- **Step 1.** 我们引入如下解耦矩阵

<div class="math-block">
$$
\tilde{H}_{ii}=\frac{1}{N}\sum_{n=1}^{N}\tilde{p}_{n,i}\big(1-\tilde{p}_{n,i}\big)\tilde{x}_n\tilde{x}_n^{\top},
\qquad
\tilde{p}_{n,i}:=\frac{\exp\big(v_i^{\top}\tilde{x}_n\big)}{\sum_{c=1}^{C}\exp\big(v_c^{\top}\tilde{x}_n\big)}.
\tag{3.7}
$$
</div>

  其中 $\tilde{X}=(\tilde{x}_1,\cdots,\tilde{x}_N)\in\mathbb{R}^{d\times N}$ 是 $X$ 的一个独立副本。目标是证明

<div class="math-block">
$$
\lim_{N\to\infty}\Big(s_{H_{ii}}(z)-s_{\tilde{H}_{ii}}(z)\Big)=0,\qquad \text{a.s.}\quad \forall z\in\mathbb{C}^{+},
$$
</div>

  其中 $s_{H_{ii}}(z)$ 表示 $H_{ii}$ 特征值分布的 Stieltjes 变换 [Tao, 2012]。由标准的测度集中结果可知，当 $N\to\infty$ 时，$s_{H_{ii}}(z)$、$s_{\tilde{H}_{ii}}(z)$ 都集中在各自的均值附近。因此，只需证明 $\lim_{N\to\infty}\big(\mathbb{E}[s_{H_{ii}}(z)]-\mathbb{E}[s_{\tilde{H}_{ii}}(z)]\big)=0$。

- **Step 2.** 依照 Lindeberg 原理，我们定义矩阵插值过程

<div class="math-block">
$$
X(t)=\sqrt{t}\,X+\sqrt{1-t}\,\tilde{X},\qquad t\in[0,1].
$$
</div>

  注意 $X(1)=X$ 且 $X(0)=\tilde{X}$。然后我们定义

<div class="math-block">
$$
H_{ii}(t)=\frac{1}{N}\sum_{n=1}^{N}p_{n,i}(t)\big(1-p_{n,i}(t)\big)x_nx_n^{\top},
\qquad
\text{where}\ \ p_{n,i}(t):=\frac{\exp\big(v_i^{\top}x_n(t)\big)}{\sum_{c=1}^{C}\exp\big(v_c^{\top}x_n(t)\big)}.
$$
</div>

  于是我们有

<div class="math-block">
$$
\mathbb{E}\Big[s_{H_{ii}}(z)-s_{\tilde{H}_{ii}}(z)\Big]
=\int_{0}^{1}\mathbb{E}\left[\frac{d}{dt}s_{H_{ii}(t)}(z)\right]dt.
\tag{3.8}
$$
</div>

- **Step 3.** 接着我们用 Stein 引理计算 (3.8) 中的被积项：对于 $Z\sim\mathcal{N}(0,1)$ 以及在无穷远处具有次指数衰减的可微函数 $f:\mathbb{R}\to\mathbb{C}$，有：

<div class="math-block">
$$
\mathbb{E}[Zf(Z)]=\mathbb{E}[f'(Z)].
\tag{3.9}
$$
</div>

  然后我们证明 (3.9) 的右端以 $\mathcal{O}(1/\sqrt{N})$ 的速率衰减到零，其中 $N$ 是样本量，因此 $H_{ii}$ 与 $\tilde{H}_{ii}$ 具有相同的极限特征值分布。这一步用到了 Theorem 3.1 中关于 Gaussian 数据与初始化的假设。

  我们指出，如果没有来自 ReLU 激活与 CE loss 的“渐近独立性”，Step 3 将会失效。因此，我们并不处理一般的相依随机矩阵问题；我们只解决了其中一个特定情形。

- **Step 4.** 将 GMP 律 [Marčenko and Pastur, 1967] 应用于解耦矩阵 $\tilde{H}_{ii}=X\tilde{\Lambda}X^{\top}$（其中 $\tilde{\Lambda}$ 与 $X$ 独立），得到 $\tilde{H}_{ii}$ 的极限特征值分布。然后我们对 GMP 律中的函数方程做 Taylor 展开，得到 $\mu_{\tilde{H}_{ii}}$ 的极限二阶矩，它同时也是 $\|H_{ii}\|_{F}^{2}$ 的极限。证明至此完成。

<!-- 原文 L1509–L1854 -->

### 3.2. 为什么 Transformer 需要 Adam：块异质性（Block-Heterogeneity）

基于以上发现，我们简要讨论为什么 Adam 在 Transformer 上是有效的。我们发现这是 Hessian 中*结构*与*特征值*共同作用的结果。

- 第一，如图 3.4 所示，Transformer 与 MLP 具有相似的 Hessian 结构。原因在于：(i) Transformer 同样由大矩阵变量的连续连乘构成；(ii) attention 中按头（head-wise）的并行运算引入了额外的块对角性来源。

- 第二，在图 3.7 中，我们报告了 Transformer 中不同 Hessian 块具有非常不同的特征值分布（即谱），我们将这一现象称为块异质性（block-heterogeneity）。我们稍后将讨论块异质性的来源。


<figure class="fig-block">
<img src="/images/optimizer/fig_3_7.webp" alt="Fig. 3.7" loading="lazy">
<div class="fig-sub">(a) ResNet18　(b) BERT　(c) GPT2-nano</div>
<figcaption class="fig-caption">**Fig. 3.7. (a-c)：** 初始化时各块（blockwise）Hessian 谱（spectra）之间的 Jensen-Shannon (JS) distance（JS 距离）。我们发现，CNN 中块谱的 JS 距离显著小于 Transformer 中的 JS 距离。</figcaption>
</figure>

通过在 Transformer、CNN、MLP 以及二次问题上开展大量实验，我们发现：在不存在块异质性（block-heterogeneity）的问题上（例如在 CNN 上），SGD 的表现可以与 Adam 相当；但当异质性存在时，SGD 的表现比 Adam 更差。直观地说，SGD 更差是因为它对所有块施加同一个学习率，这无法处理块之间的异质性。如果我们改用逐坐标（coordinate-wise）学习率——正如 $D_{\mathrm{Adam}}$ 中所设计的那样——这一局限可以得到改善。

#### About Adam on CNNs.（关于 Adam 在 CNN 上的表现）

Figure 3.7 显示，CNN 中的块谱相对同质（homogeneous），这或许可以解释为什么在 CNN 上 Adam ≈ SGD。然而，严格来说，我们尚未验证 CNN 是否表现出类似的近似块对角（near-block-diagonal）Hessian 结构。事实上，在给定参数预算的情况下，CNN 中矩阵的维度通常比 Transformer 中的维度小得多，因此要观察到类似的 Hessian 结构，可能需要在更大规模上训练 CNN。该验证在计算上代价过高，我们尚未开展。因此，为什么 Adam 在 CNN 上缺乏优势，这在很大程度上仍是开放问题。两种可能的解释是：同质的谱（假设块结构确实会在大规模 CNN 中出现），或者是稠密的 Hessian（如果块结构不出现）——这两者都会削弱 $D_{\mathrm{Adam}}$ 中逐坐标学习率的作用。

#### Initial theory on Adam vs. GD.（关于 Adam 与 GD 的初步理论）

在二次目标上，我们证明了 Adam 的对角预条件子 $D_{\mathrm{Adam}}$ 在块异质性下是可证明有效的。我们在 Theorem 3.2 中总结关键结果。Adam 的收敛率为 $\tilde{O}\big(\max_{l\in[L]}\kappa_l\big)$，这可以快于 GD 的收敛率 $\Omega(\kappa)$，其中 $\kappa$ 与 $\kappa_l$ 分别表示完整 Hessian 的条件数与 Hessian 中第 $l$ 个块的条件数。

> **定理 3.2（Adam vs. GD on quadratic objective, simplified：二次目标上的 Adam 与 GD，简化版）** 考虑 $\min_{\theta}\ \ell(\theta)=\frac{1}{2}\theta^{\top}H\theta-h^{\top}\theta$，其中 $H\in\mathbb{R}^{d\times d}$ 正定且块对角（block-diagonal），$h\in\mathbb{R}^{d}$。令 $\theta^{k}_{\mathrm{Adam}}$ 与 $\theta^{k}_{\mathrm{GD}}$ 分别为 GD 与 Adam 在 $k$ 步之后的输出。对于 Adam，考虑任意连续分布下的随机初始化、$\beta_1=0$、$\beta_2=1$、$v_0$ 等于初始梯度，以及常数步长 $\eta_k=\eta$，则以下结果以概率 1（w.p.1.）成立：
>
> 

<div class="math-block">
$$\ell\big(\theta^{k+1}_{\mathrm{Adam}}\big)-\ell^{*}\ \le\ \max_{l\in[L]}\left(1-\frac{1}{r\kappa_l}\right)\Big(\ell\big(\theta^{k}_{\mathrm{Adam}}\big)-\ell^{*}\Big), \tag{3.10}$$
</div>
>
> 其中 $r$ 是与初始化有关的常数，$\kappa_l$ 是 $H$ 中第 $l$ 个块的条件数。对于 GD，存在块对角矩阵 $H$、$h$ 以及初始点 $\theta^{0}$，使得对任意 $\eta$，都有：
>
> 

<div class="math-block">
$$\ell\big(\theta^{k+1}_{\mathrm{GD}}\big)-\ell^{*}\ \ge\ \left(1-\frac{2}{\kappa+1}\right)^{2}\Big(\ell\big(\theta^{k}_{\mathrm{GD}}\big)-\ell^{*}\Big), \tag{3.11}$$
</div>
>
> 其中 $\kappa$ 是 $H$ 的条件数。

在 Theorem 3.2 的证明中，我们试图界定每个块的"待优化误差"（error-yet-to-be-optimized，又称 cost-to-go）与每步改进量。这两项之比刻画了每个块的收敛率，它由预条件子与 Hessian 特征值共同决定。我们的核心发现是：中间特征值（intermediate eigenvalues）在各块之间的排布方式会影响 Adam 的
表现，但不会改变 GD 的表现。详细分析见 [Zhang et al., 2024b] 的 Appendix E。

现在我们比较 Adam 与 GD 的复杂度。由 Theorem 3.2，当 $r\cdot\max_{l\in[L]}\kappa_l\le\kappa$ 时，Adam 快于 GD。在具有异质块的二次模型中，我们在 1000 次随机试验上的模拟表明：使用标准高斯随机初始化时，$r\le 1000$ 的概率 $\ge \frac{2}{3}$。由于 $\max_{l\in[L]}\kappa_l\approx 1$，我们以高概率（w.h.p.）有 $r\cdot\max_{l\in[L]}\kappa_l\le 1000$，这比 $\kappa=5000$ 小约 5 倍。因此，在块异质性下，Adam 以高概率可以比 GD 快 5 倍。

简言之，Adam 的复杂度现在与"全局"条件数 $\kappa$ 无关，而这种变化可以带来相对 GD 的可观改进。复杂度上的这种改进归因于所考虑函数类的性质：Hessian 的块对角结构，以及它异质的块谱（blockwise spectra）。我们相信这些结果可以为现代神经网络（NN）优化问题带来新的洞见。

#### Limit cycle of constant-step-size Adam under $\beta_2 \lt 1$.（$\beta_2 \lt 1$ 时常数步长 Adam 的极限环）

Theorem 3.2 考虑的是 $\beta_2=1$。因此，它在任意步 $k>0$ 都使用 $v_0$（即初始梯度）作为固定的预条件子。我们注意到，$\beta_2=1$ 对于分析常数步长 Adam 的收敛率是必要的，因为任何 $\beta_2 \lt 1$ 都会在二次目标上导致不收敛并出现极限环（limit cycle）[Da Silva and Gazeau, 2020; Bai et al., 2026]。这种不收敛是由常数步长导致的，它与我们第 2 节中的收敛结果并不矛盾——第 2 节考虑的是递减步长（diminishing step size）。

#### Source of block-heterogeneity.（块异质性的来源）

块异质性的来源后来被部分归因于：(i) 不平衡数据（imbalanced data）[Kunstner et al., 2024]，它在输出层的 Hessian 中带来块异质性（见 [Kunstner et al., 2024] 中的 Figure 8 与 Proposition 2）；以及 (ii) 架构中的 softmax 算子 [Ormaniec et al., 2024]，它在 Attention 模块的 Hessian 中带来块异质性。

在 Figure 3.8 中，我们为上述论点 (i) 提供了更多经验性证据。我们在一个小型 Transformer 上，跟踪了其在服从 Zipf 定律（Zipf's law）[Zipf, 1949] 的标签不平衡数据上的 Hessian。我们将词表大小（vocabulary size）设为 256。我们在下方总结经验发现，并把更多理论探讨留作未来方向。

- embedding 层与输出层的 Hessian 都近似块对角，其中一个块对应一个 token embedding。块的数量为 256，等于词表大小。
- embedding 层的 Hessian 在初始化时以及整个训练过程中都表现出块异质性。每个块（即 token）的量级与该 token 在数据集中的频率相关。与此同时，输出层的 Hessian 在初始化时表现出同质性（homogeneity），而异质性在训练过程中出现。

#### Broader implications and Muon.（更广泛的含义与 Muon）

我们相信我们的结果具有广泛的含义。

**First: matrix optimization.（第一：矩阵优化）** 除了神经网络之外，我们的洞见还可以应用于一大类带有连续矩阵乘积的非凸优化，例如矩阵分解（matrix factorization）/ 补全（matrix completion）。这一联系在近期关于矩阵分解的理论工作 [Ma et al., 2026] 中有所讨论。

**Second: why Muon.（第二：为什么是 Muon）** 我们的结果也有助于理解为什么 Muon [Jordan et al., 2024] 在神经网络上表现良好。给定权重矩阵 $W\in\mathbb{R}^{m\times n}$ 及其在第 $k$ 步的动量（momentum）矩阵 $M_k\in\mathbb{R}^{m\times n}$，Muon 的更新规则如下：

<div class="math-block">
$$W_{k+1}=W_k-\eta_k\big(M_k M_k^{\top}\big)^{-\frac{1}{2}}M_k=W_k-\eta_k I_m M_k\big(M_k^{\top}M_k\big)^{-\frac{1}{2}} \tag{3.12}$$
</div>

<figure class="fig-block">
<img src="/images/optimizer/fig_3_8.webp" alt="Fig. 3.8" loading="lazy">
<div class="fig-sub">(a) 初始化时 embedding 层的 Hessian　(b) 训练 50% 步时 embedding 层的 Hessian　(c) 训练 100% 步时 embedding 层的 Hessian<br>(d) 初始化时输出层的 Hessian　(e) 训练 50% 步时输出层的 Hessian　(f) 训练 100% 步时输出层的 Hessian</div>
<figcaption class="fig-caption"><span class="fig-no">Fig. 3.8</span>一个小 Transformer 在标签不平衡数据上 (a-c) embedding 层与 (d-f) 输出层的 Hessian。红色用于表示数值超出色标（color bar）上限的像素。在每个图中，一个块对应一个 token。块的总数为 256，等于词表大小。除 (d) 之外的所有图中，每个块的量级都与数据集中相应 token 的频率相关，这带来了 Hessian 异质性。</figcaption>
</figure>

在展平的向量形式下，(3.12) 等价于如下的块对角预条件子（block-diagonal preconditioner）：

<div class="math-block">
$$
\begin{aligned}
\mathrm{vec}(W_{k+1})
&\overset{(*)}{=}\ \mathrm{vec}(W_k)-\eta_k\Big(I_m\otimes\big(M_k^{\top}M_k\big)^{-\frac{1}{2}}\Big)_{mn\times mn}\mathrm{vec}(M_k),\\
&=\ \mathrm{vec}(W_k)-\eta_k\left[\begin{array}{ccc}
M_k^{\top}M_k & \cdots & 0\\
\vdots & \ddots & \vdots\\
0 & \cdots & M_k^{\top}M_k
\end{array}\right]^{-\frac{1}{2}}_{mn\times mn}\mathrm{vec}(M_k)
\end{aligned}
\tag{3.13}
$$
</div>

其中 $(*)$ 用到了 Kronecker 积的性质 $(A\otimes B)\,\mathrm{vec}(C)=\mathrm{vec}(ACB)$。因此，Muon 可以被看作块对角预条件的 GD，其中一个块对应 $W$ 中的一行。该块划分与神经网络的 Hessian 结构是一致的。

**Third: head-wise Muon.（第三：head-wise Muon）** 我们的发现倡导"head-wise Muon"。对于 Transformer，Figure 3.4 表明我们应当先按 head 划分 Query 与 Key 权重，再施加 Muon 更新。这为每个 head 提供了单独的预条件子，从而更好地处理跨 head 的块异质性。

**Forth: about the embedding and output layer.（第四：关于 embedding 层与输出层）** 我们解释了为什么 Muon 不是 embedding 层与输出层的最佳选择：如 (3.13) 所示，Muon 对每个 token 施加相同的预条件子，这无法处理 Figure 3.8 中所示的跨 token 的 Hessian 异质性。

#### Practical adoption.（实际采用）

"head-wise Muon"的设计已被测试，随后被 DeepSeek V4.1 Flash [DeepSeek-AI et al., 2026] 采用，其中作者引用了 [Zhang et al., 2024b] 以及本脚本的早期版本作为该设计的参考。

与此同时，head-wise Muon 设计也被 Kimi K3 模型 [Team et al., 2026] 采用，在其中被称为"Per-head Muon"。正如其主要贡献者所提到的，这一设计的直觉是："每个 head 天然相对独立，不应该被耦合在一起 [Su, 2026]。"这一直觉与我们关于 head 维度块状 Hessian 结构的观察是一致的。

<!-- 原文 L1855–L2138 -->


## 4. Adam-mini：一个由 Hessian 结构启发的新优化器

本节主要基于：

- **Adam-mini: Use Fewer Learning Rates To Gain More.**
  Yushun Zhang\*，Congliang Chen\*，Ziniu Li，Tian Ding，Chenwei Wu，Diederik P. Kingma，Yinyu Ye，Zhi-Quan Luo，Ruoyu Sun。
  （\*：同等贡献。）
  International Conference on Learning Representations (ICLR), 2025.

汇总前几节积累的成果，我们在此提出 Adam-mini：一个以少 50% 的显存占用（memory footprint）取得与 Adam 持平或更好性能的新优化器。这表明我们前面的 Hessian 分析不仅有助于理解 Adam，还能直接启发新优化器的设计。

**动机（Motivation）.** Adam 需要为其"优化器状态"（optimizer states）占用显存：一阶与二阶动量 $m$ 和 $v$。二者合计至少占用模型大小 2 倍的显存。这一显存消耗给 LLM 训练带来负担：训练一个 13B 模型，仅 Adam 的 $m$ 和 $v$ 就需要约 104 GB。这对高端显卡（例如 A100-80GB）而言十分昂贵。为了支撑训练，实践中必须使用 CPU-offload 与优化器状态分片（optimizer state sharding）[Rajbhandari et al., 2020]，但这会不幸地增加延迟、拖慢训练 [Rajbhandari et al., 2021]。

### 算法 4.1 · Adam-mini 的一步（One step of Adam-mini）

| 步骤 | 内容 |
| --- | --- |
| 1 | 按 Hessian 结构把 params 划分为 param_blocks（参数块） |
| 2 | 对每个 param_block 循环执行： |
| 3 | $g$ = 取出该参数块的梯度 |
| 4 | $m = (1-\beta_1)\,g + \beta_1\,m$　（一阶动量更新） |
| 5 | $v_{\mathrm{mean}} = (1-\beta_2)\,\mathrm{mean}(g\odot g) + \beta_2\,v$　（二阶动量更新，块内取均值） |
| 6 | $\mathrm{param} = \mathrm{param} - \eta\,\dfrac{m}{\sqrt{v_{\mathrm{mean}}}+\epsilon}$　（参数更新） |
| 7 | 结束循环 |

<figure class="fig-block">
<img src="/images/optimizer/fig_4_1.webp" alt="Fig. 4.1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 4.1</span>Adam-mini 的示意图。Adam-mini 按 Hessian 结构分配学习率（learning rates, lrs）。它使用的学习率数量多于 SGD，但少于 Adam。</figcaption>
</figure>

**Adam-mini 的设计思路（Design idea of Adam-mini）.** 我们提议削减 Adam 中的学习率资源，即 $1/\sqrt{v}$。这一想法受第 3 节中两个观察的启发。

- 第一，第 3 节的发现表明，为了处理块异质性（block-heterogeneity），有必要为每个块使用定制化的学习率。然而，Adam 做得远超于此：它不仅为每个块、而且为每个参数都分配了单独的学习率。

- 第二，如图 3.2 所示，Adam 在稠密 Hessian 块中并不高效。换言之，我们发现更多的学习率并不必然带来额外收益。

我们的发现意味着，用远少于 Adam 的学习率也有可能取得良好性能。剩下的问题是如何高效地找到它们。

随后我们提出一种简单方式来寻找足以与 Adam 持平或更优的学习率：我们首先按照稠密 Hessian 子块把梯度向量划分为 $B$ 个子向量，并记每一个为 $g_b$，$b \in \{1, \cdots, B\}$。对每个 $g_b$，我们计算下面的量。

<div class="math-block">
$$v_{mean,b} = (1-\beta_2) * \mathrm{mean}(g_b \odot g_b) + \beta_2 * v_b, \qquad b = 1, \cdots, B. \tag{4.1}$$
</div>

然后我们用 $\eta/\sqrt{v_{mean,b}}$ 作为与 $g_b$ 关联的那个块中参数的学习率。我们称该方法为 Adam-mini。这样的设计把 Adam 的 $v$ 中 $\geq 99.9\%$ 的元素替换为可忽略数量的标量，从而降低显存。总体而言，它节省了约 50% 的 Adam 优化器状态显存。

**划分原则（Partition principle）.** 我们按 Hessian 结构划分参数。根据图 3.4，这在 Transformer 中对应两种情形。

- **Case 1**：我们按头（heads）划分 Query 与 Key 权重矩阵。

- **Case 2**：我们按行（rows）划分其他权重矩阵，等价地，按输出神经元划分。

用矩阵形式表述，这种划分策略简单且易于实现：给定动量矩阵


<div class="math-block">
$$M_k = \begin{bmatrix} m_{k,1}^\top \\ \vdots \\ m_{k,m}^\top \end{bmatrix} \in \mathbb{R}^{m\times n},$$
</div>
对于 **Case 2**，我们只需用 $v_{mean} \in \mathbb{R}^m$ 对 $M_k$ 做逐行归一化（row-wise normalization）：

<div class="math-block">
$$W_{k+1} = W_k - \eta_k \begin{bmatrix} v_{mean,1} & \cdots & 0 \\ \vdots & \ddots & \vdots \\ 0 & \cdots & v_{mean,m} \end{bmatrix}^{-\frac{1}{2}}_{m\times m} \begin{bmatrix} m_{k,1}^\top \\ \vdots \\ m_{k,m}^\top \end{bmatrix}_{m\times n} = \begin{bmatrix} m_{k,1}^\top / \sqrt{v_{mean,1}} \\ \vdots \\ m_{k,m}^\top / \sqrt{v_{mean,m}} \end{bmatrix}_{m\times n}. \tag{4.2}$$
</div>

【译者注：公式 (4.2) 中最后一个等号右侧按原文照录，原文此处未写出 $W_k - \eta_k$，疑为原文排印疏漏。】

类似地，对于 **Case 1**，我们用 $v_{mean} \in \mathbb{R}^h$ 对 $M_k$ 做按头归一化（head-wise normalization），每一组由对应于单个头的 $m/h$ 个连续行组成，其中 $h$ 表示头的数量。

我们注意到，**Case 1** 与 **Case 2** 都天然兼容分布式设置。由于头与行通常不会被切分到不同 GPU 上，计算 $v_{mean}$ 不需要通信开销。

**实验结果（Empirical results）.** 我们在 C4 上使用 Chinchilla 风格的 token 预算 [Hoffmann et al., 2022] 预训练参数量从 39M 到 1B 的 Llama 2 架构。图 4.2 显示，Adam-mini 在计算量与模型规模两个维度上都紧密跟随 AdamW，同时只使用一半的优化器状态显存。

<figure class="fig-block">
<img src="/images/optimizer/fig_4_2.webp" alt="Fig. 4.2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">Fig. 4.2</span>在 39M 到 1B 参数的 Llama 2 上的缩放律（scaling law）实验。Adam-mini 在计算量与模型规模两个维度上都跟随 AdamW，同时显存占用（memory footprint）减少 50%。</figcaption>
</figure>

**可复现性、开源与多样性（Reproducibility, open-source, and diversity）.** Adam-mini 的有效性被斯坦福研究者近期的一个 benchmark 独立复现 [Wen et al., 2025a]，其结论是 Adam-mini "closely tracks the performance of AdamW"（紧密跟随 AdamW 的性能），并且 "sometimes even performs better than AdamW"（有时甚至优于 AdamW）。我们在 [GitHub] 上开源了 Adam-mini，已获得 400+ star，并通过 [PyPI] 获得每月 3000+ 次下载。

Adam-mini 也被不同领域的研究者使用。例如，粒子物理学家 Buss et al. [2025] 想要训练大型扩散模型，却发现 AdamW "memory-intensive"（显存开销大），其所有实验均使用 Adam-mini 完成。也有研究者使用 Adam-mini 的代码库开展其他研究，例如架构设计 [Chen et al., 2026]。这些都表明 Adam-mini 使来自不同领域的科学家能够在有限的 GPU 资源下开展研究。

**NorMuon：Adam-mini + Muon.** Adam-mini 的思想同样可以用来改进 Muon。首先，我们在此重述 Muon 的更新形式：

<div class="math-block">
$$\begin{aligned}
\mathrm{vec}(W_{k+1}) &= \mathrm{vec}(W_k) - \eta_k \left( I_m \otimes \left(M_k^\top M_k\right)^{-\frac{1}{2}} \right)_{mn\times mn} \mathrm{vec}(M_k), \\
&= \mathrm{vec}(W_k) - \eta_k \begin{bmatrix} M_k^\top M_k & \cdots & 0 \\ \vdots & \ddots & \vdots \\ 0 & \cdots & M_k^\top M_k \end{bmatrix}^{-\frac{1}{2}}_{mn\times mn} \mathrm{vec}(M_k).
\end{aligned} \tag{4.3}$$
</div>

如 (4.3) 所示、并如前文 (3.13) 所讨论，Muon 是一个与 Hessian 结构对齐的块对角预条件子（block-diagonal preconditioner），但它对同一层内的每个神经元（即 $M_k$ 的每一行）都施加相同的预条件子 $M_k^\top M_k$。这使它无法处理神经元级别的异质性 [Zhang et al., 2024b; Dewulf et al., 2026]。

NorMuon [Li et al., 2025] 通过为 Muon 增补神经元级学习率来解决这一局限。即，给定权重 $W \in \mathbb{R}^{m\times n}$ 与动量 $M_k \in \mathbb{R}^{m\times n}$，NorMuon 把 (3.13) 中的 Muon 更新规则改写为如下形式。

<div class="math-block">
$$\mathrm{vec}(W_{k+1}) = \mathrm{vec}(W_k) - \eta_k \begin{bmatrix} v_{mean,k,1} M_k^\top M_k & \cdots & 0 \\ \vdots & \ddots & \vdots \\ 0 & \cdots & v_{mean,k,m} M_k^\top M_k \end{bmatrix}^{-\frac{1}{2}}_{mn\times mn} \mathrm{vec}(M_k), \tag{4.4}$$
</div>

其中 $v_{mean,k,j} \in \mathbb{R}$，$j \in [m]$，是新设计的神经元级学习率，它们按 (4.1) 中 Adam-mini 的块内均值方式设计。该设计不带来额外的显存与计算开销。NorMuon 目前是 NanoGPT speedrun 中的领先方法。特别地，最快的三个方法全部使用 NorMuon [Jordan, 2026]。

**逐行归一化方法（Row-wise normalized methods）.** 除 NorMuon 之外，近期还涌现出一批受 Adam-mini 启发的新的逐行归一化方法（例如 RMNP [Deng et al., 2026]、Nora [Yuan et al., 2026] 与 Sron [Wen et al., 2025b]）。这些方法为 $W$ 中的不同行分配不同的学习率，这与 Hessian 的块结构相匹配。这些学习率的具体形式与 Adam-mini 有所不同，且有一些设计被证明与 Muon 相匹配。

最后，Adam-mini 中的逐行归一化设计还可以与其他优化器结合以节省显存。例如，这类思想被用于 Apollo 与 Apollo-mini [Zhu et al., 2025]。

## 5. 结论（Conclusion）

本论文对神经网络（NN）优化器的理论根基与原理性基础建立了系统性的研究。我们从考察关于 Adam 收敛性保证的基础问题出发，进而揭示基于 Hessian 结构的 Adam-SGD 差距解释，再深入挖掘这种特殊 Hessian 结构背后的成因，最终把这些洞见转化为一个名为 Adam-mini 的新优化器设计。本论文有助于缩小优化理论与大规模实践之间的鸿沟，为更安全、更可靠、更高效、也更易理解的神经网络训练同时提供严格的保证与可落地的原则。

**未来方向（Future directions）.** 最后，我们指出一些未来方向。

- 第一，我们的 Adam 理论证明了一个发散-收敛临界边界（divergence-convergence critical boundary）的存在，但其精确形状与唯一性仍有待刻画。

- 第二，把严格的 Hessian 分析扩展到现代架构及其关键组件（例如注意力与基于 SwiGLU 的 MoE）是很有吸引力的。尽管这些架构很复杂，Hessian 结构仍可沿用第 3 节图 3.5 中基于计算图（computational graph）的分析来预测。

也就是说，Hessian 结构可以通过询问"在 NN 计算图中任意两个不同的 link（连接）之间是否存在连通路径"来预测。

- 第三，这些 Hessian 结构可能为更有效的二阶优化器提供有用的设计原则。

<!-- 原文 L2139–L2483 -->

## 参考文献与致谢

### 主要参考文献

本博士论文由以下参考文献构成。

1. **Adam Can Converge Without Any Modification On Update Rules.**
   Yushun Zhang, Congliang Chen, Naichen Shi, Ruoyu Sun, Zhi-Quan Luo.
   *Advances in Neural Information Processing Systems (NeurIPS), 2022*（Spotlight）。
   → 译名：Adam 无需修改更新规则即可收敛。对应本论文第 2 章（Adam 的发散与收敛之争），是第 2 章的两篇基础文献之一。

2. **Adam Converges Without Any Modification On Update Rules.**
   Yushun Zhang, Bingran Li, Congliang Chen, Zhi-Quan Luo, Ruoyu Sun.
   （这是文献 1 的期刊扩展版。）
   *Under Review*（审稿中）。
   → 译名：Adam 在不修改更新规则的情况下收敛。对应本论文第 2 章，为文献 1 的期刊扩展版本。

3. **Why Transformers Need Adam: A Hessian Perspective.**
   Yushun Zhang, Congliang Chen, Tian Ding, Ziniu Li, Ruoyu Sun, Zhi-Quan Luo.
   *Advances in Neural Information Processing Systems (NeurIPS), 2024*。
   → 译名：为什么 Transformer 需要 Adam：一个 Hessian 视角。对应本论文第 3 章（Hessian 结构解释 Adam–SGD 差距）。

4. **Towards Quantifying the Hessian Structure of Neural Networks.**
   Zhaorui Dong∗, Yushun Zhang∗, Jianfeng Yao, Ruoyu Sun
   （∗：共同一作，按字母顺序排列。）
   *IEEE Transactions on Information Theory, 2026*。
   → 译名：迈向神经网络 Hessian 结构的量化刻画。对应本论文第 3 章（用随机矩阵理论解释特殊 Hessian 结构的来源）。

5. **Adam-mini: Use Fewer Learning Rates To Gain More.**
   Yushun Zhang∗, Congliang Chen∗, Ziniu Li, Tian Ding, Chenwei Wu, Diederik P. Kingma, Yinyu Ye, Zhi-Quan Luo, Ruoyu Sun.
   （∗：共同一作。）
   *International Conference on Learning Representations (ICLR), 2025*。
   → 译名：Adam-mini：用更少的学习率换取更多收益。对应本论文第 3 章（设计动机）与第 4 章（新优化器 Adam-mini 的主体内容）。

### 致谢

首先，我要向我的导师 Zhi-Quan Luo 教授致以最深切的感谢，感谢他一直以来的指导与支持。六年前我刚来到 Luo 教授的课题组时，对科研一无所知。通过数百小时的每周组会和一对一讨论，他教会了我如何批判性地思考、如何发现有价值的研究问题、如何提出根本性的问题，以及如何以有原则的方式解决问题。尽管日程繁忙，Luo 教授每周仍主持三小时的组会，会上他总是提出深刻而根本的问题，推动我对问题进行更深入的思考。他鼓励我积极参与组会，学会提出好问题，并向来自不同背景的其他成员清楚地讲解问题。在我做报告时，他要求我对幻灯片上的每一个字负责，并预判听众可能提出的问题。所有这些都极大地提升了我的表达能力和逻辑思维。我从未经历过比这更有价值的组会。他经常提醒我 "Life is short, do something useful"（人生苦短，做点有用的事），这深刻影响了我的科研态度和人生观。他的指导不仅塑造了我的学术工作，也塑造了我作为一名研究者的成长。我希望有一天能成为像他一样的研究者和导师。

我要衷心感谢我的论文委员会成员 Ruoyu Sun 教授、Jim Dai 教授、Yinyu Ye 教授、Anthony So 教授和 Madeleine Udell 教授，感谢他们付出的宝贵时间与支持。特别感谢 Ruoyu Sun 教授，感谢他慷慨的支持以及对我深远的影响。这些年来，他给我的建议涵盖了职业选择、高层次的研究方向、对各种研究问题的独到见解，直到最细微的技术细节。我永远不会忘记与 Sun 教授就我研究课题的每一个细节所进行的无数次长时间深入讨论。他还花费大量时间逐字修改我的论文写作、逐页修改我的幻灯片，并且曾经花整整一周时间教我如何写 rebuttal。与 Sun 教授的这些讨论是我博士生涯中最美好的回忆。他还慷慨地在会议上安排会面、邀请我做报告，并为我创造与不同背景的研究者交流的机会。Sun 教授教给我的东西，远远超过我对一位教授的预期。

我要感谢在博士期间教过我的所有教授。特别是，Ruoyu Sun 教授在 2021 年开设的暑期课程 "Optimization for Deep Learning" 带我走进了科研的大门，并从根本上塑造了我的学术道路。我也感谢 Stark Draper 教授、Shuzhong Zhang 教授、Andre Milzarek 教授和 Yinyu Ye 教授讲授的其他优化理论课程。我研究中的许多技术工具都来自以下课程：Tsung-Hui Chang 教授和 Hongyuan Zha 教授的矩阵分析与数值线性代数、Weiming Ni 教授的实分析、Yutian Li 教授的测度论、Jeff Yao 教授的概率论与随机矩阵、Xuefeng Wang 教授的数学分析、Yong Hou 教授的拓扑学，以及 Zizhong Chen 教授的高性能计算。

我也感谢我在 SUSTech（南方科技大学）的本科教授们，他们开设的课程为我打下了数学基础：Xianke Zhang 教授，他的线性代数课程把我吸引到了数学系；Bingsheng He 教授，他讲授的数学分析、线性代数和优化的基础课程；Anyue Chen 教授和 Yong Wang 教授，他们讲授的概率论与微分方程基础课程；Jiang Yang 教授和 Liuqing Yang 教授，他们的数值分析与复分析课程在我的研究中被反复使用；Jingheng Cai 教授，他的贝叶斯统计课程，以及在 Sun Yat-sen University（中山大学）的那顿午餐；还有 Guoliang Tian 教授，他教我统计学，并指导了我最初的研究尝试。

我要特别感谢 Yinyu Ye 教授，在他访问我们校园期间，我曾在他的临时办公室里与他进行过多次一对一讨论。他的敏锐、视野和对科研的热情深深影响了我。我也衷心感谢 Mingyi Hong 教授，每次我去美国他都会请我吃晚饭。我感谢 Hong 教授及其课题组成员在我访问明尼苏达期间的悉心照顾，也感谢在他家那顿愉快的午餐。我也感谢 Zizhuo Wang 教授、Xiao Li 教授和 Benyou Wang 教授，为我提供了与不同研究者见面的各种机会。我还要感谢 Yang Yu 教授和 Jian Li 教授邀请我在南京和 Tsinghua University（清华大学）做报告。<!-- p.26 -->我深深感谢 Stephen Boyd 教授，在他访问我们校园期间，他就我的研究与我进行了富有启发性的长时间讨论。特别感谢 Madeleine Udell 教授的多次深入讨论，以及她为我提供的未来与她共事的机会。

我很幸运能与许多优秀的朋友和合作者共事。我首先要感谢我最好的朋友 Ziniu Li，他在困难时期陪伴并鼓励我，在学术和个人成长上都持续支持我。他的批判性思维、惊人的专注力和乐观的生活态度深深影响了我。我也深深感谢 Congliang Chen，多年来他一直是一位出色且至关重要的合作者。我们一起合作了三篇长论文，我从他敏锐的头脑和深入的思考中学到了很多。我也衷心感谢 Jiawei Zhang，他在我第一个关于 landscape theory（损失景观理论）的研究课题上给予我指导，并教我如何开展严谨的理论研究。我感谢 Naichen Shi 在 2021 年夏天鼓励我探索 Adam 的收敛性。我也感谢 Bohan Wang 就我证明草稿中的技术错误所进行的富有洞察力的讨论。Bohan 对理论的敏锐直觉对我影响很大。我也感谢 Dmitry Rybin 在有限时域优化项目上敏锐的理论洞察。我非常享受我们在道远楼（Daoyuan Building）六层白板前关于矩阵多项式的讨论。特别感谢 Zhaorui Dong 把我带入随机矩阵理论的奇妙世界。我还要感谢 Bingran Li、Senmiao Wang 和 Yupeng Chen 在理论和算法设计上一丝不苟、可靠的合作。

除了合作者，我还要感谢博士期间遇到的所有朋友。首先，我感谢我们团队，包括 Jiancong Xiao、Yingru Li、Hao Liang、Tianjian Zhang、Liangqi Liu、Shuyi Ren、Qingyan Meng、Kai Li、Wenqiang Pu、Ye Liu、Boyuan Wang、Zeyu Qin、Xiaopeng Li、Yeqing Qiu、Juntao Wang、Yi Feng、Runhan Yang 以及其他许多人，他们都在我的学习期间以各种方式帮助过我。特别感谢 Kai Li，我的好室友，让我的博士日常生活既愉快又难忘。我也感谢组外的许多朋友。特别感谢我最信任的朋友 Xueyao Zhang 和 Ke Xue，与我交流关于人生和科研的想法，并在困难时期鼓励我。我深深感谢 Tian Ding 和 Dawei Li 就优化景观进行的富有洞察力的讨论。Tian 还组织了关于信息论和 GPU 架构的精彩研讨会。特别感谢 Peijun Xiao 和 Zhisheng Xiao 在我访问美国期间举办晚宴。我感谢 Guiyu Hong 和 Kang Gong 就概率论进行的深入讨论。我也感谢 Yingru Li、Shuaiyu Jiang 和 Jiawei Shan 组织了多次高维统计研讨会，我在其中学到了对研究有帮助的工具。我感谢 Kaiyue Wen 在访问我们校园期间就预训练优化器进行的启发性讨论。特别感谢 Peiying Hu 精彩的钢琴讲座。我深深感谢我的 SDS 同学 Jing Zhang、Xiuwen Wang 和 Junwen Qiu 在早年的陪伴。我也感谢 Jianhao Ma、Kaifeng Lyu、Jiaye Teng、Bohan Wang、Yiping Lu 和 Jiaxiang Li 在各种会议上邀请或主办我的报告。最后，我深深感谢 Sun 教授课题组的所有成员，包括 Zhihang Lin、Ziwei Zhu、Zhuohan Wang 以及其他所有人，感谢宝贵的讨论和欢乐的聚会。

我要感谢来自工业界的朋友。我深深感谢我在 Moonshot AI 实习期间的导师 Jianlin Su，感谢他指出 MuP 这一有价值的研究方向以及所有深入的讨论。我感谢 Yunpeng Tai 开发了 AtomGPT 代码库，它使我的研究负担成倍地减轻。我感谢 Zhuorui Ye 在 MuP 项目上的出色合作，也感谢 Tong Gao、Zhengying Liu 和其他同事的日常讨论，这些讨论点亮了我的生活。我特别感谢来自 DeepSeek 的 Zhengyan Zhang 认可我的研究、进行多次深入讨论，并为我提供实习机会。我感谢来自 Google DeepMind 的 Lechao Xiao 在职业选择上的宝贵建议。特别感谢 Diederik Kingma 博士邀请我在 Google Brain 展示我的工作，以及在 Adam-mini 上的合作。我衷心感谢 Kingma 博士富有洞察力的技术建议和对论文写作的细致修改。我也衷心感谢 Kingma 博士和 Jimmy Ba 教授在 ICLR 2025 Test of Time Award 演讲中提及我的两项工作。

我感谢从童年起遇到的老师和朋友们。特别是，我衷心感谢深圳外国语学校分校（Shenzhen Foreign Languages School, Branch, SZFLSB）七班的全体老师和同学——那是我人生中最美好的三年，SZFLSB 将永远是我的第二个家。特别感谢 Junying Ma 老师、Zhenghua Li 老师、Qin Fang 老师、Yixin He 老师、Buck 老师、Miffy 老师和 Jennifer 老师，感谢他们对学生的非凡专业素养和深厚的爱。特别感谢 Tianzhe Yang、Yu Liang 和 Yifan Li 自少年时代以来一直的陪伴。我也感谢我的高中室友 Liwei Zhang、Junnian Chen 和 Mingbin Tan，感谢他们为我的生活带来的欢乐与光亮。我也感谢我在 SUSTech 的所有朋友，特别是 Yiqi Lin、Mingchen Huang 和 Meng Zhou，感谢他们一直以来的支持。我感谢我的圆号老师 Yi Lin 老师和 Hong Han 老师，感谢他们在音乐世界里六年的指导。特别感谢周杰伦（Jay Chou），他的音乐二十多年来一直是我的精神支柱，也是我在图书馆漫长研究日子里的恒久陪伴。

最后，我要向我的父母 Xiaojin Zhao 和 Meiyu Zhang、我的祖父母 Guizhen He 和 Fashun Zhao 表达最深切的感谢，感谢他们以我为荣，感谢他们无条件的爱、理解与支持。没有他们，这一切都不可能实现。

### 参考文献列表（原文 References）

- Abreu, N., Vyas, N., Kakade, S., and Morwani, D. (2025). The potential of second-order optimization for llms: A study with full gauss-newton. arXiv preprint arXiv:2510.09378.
- Achiam, J., Adler, S., Agarwal, S., Ahmad, L., Akkaya, I., Aleman, F. L., Almeida, D., Altenschmidt, J., Altman, S., Anadkat, S., et al. (2023). Gpt-4 technical report. arXiv preprint arXiv:2303.08774.
- Bai, J., Bai, S., Chu, Y., Cui, Z., Dang, K., Deng, X., Fan, Y., Ge, W., Han, Y., Huang, F., et al. (2023). Qwen technical report. arXiv preprint arXiv:2309.16609.
- Bai, Z., Zhao, J., Zhou, Z., Xu, Z.-Q. J., and Zhang, Y. (2026). Towards understanding adam convergence on highly degenerate polynomials. arXiv preprint arXiv:2603.09581.
- Bai, Z., Zhou, Z., Zhao, J., Li, X., Li, Z., Xiong, F., Yang, H., Zhang, Y., and Xu, Z.-Q. J. (2025). Adaptive preconditioners trigger loss spikes in adam. arXiv preprint arXiv:2506.04805.
- Bertsekas, D. P. (1997). Nonlinear programming. Journal of the Operational Research Society, 48(3):334–334.
- Bertsekas, D. P. and Tsitsiklis, J. N. (2000). Gradient convergence in gradient methods with errors. SIAM Journal on Optimization, 10(3):627–642.
- Bottou, L., Curtis, F. E., and Nocedal, J. (2018). Optimization methods for large-scale machine learning. SIAM review, 60(2):223–311.
- Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. arXiv preprint arXiv:2005.14165.
- Buss, T., Gaede, F., Kasieczka, G., Korol, A., Krüger, K., McKeown, P., and Mozzanica, M. (2025). Calohadronic: a diffusion model for the generation of hadronic showers. Journal of Instrumentation, 21:P01042. Also available as arXiv:2506.21720.
- Chatterjee, S. (2006). A generalization of the lindeberg principle. Annals of Probability, 34(6):2061–2076.
- Chen, C., He, B., Ye, Y., and Yuan, X. (2016). The direct extension of admm for multi-block convex minimization problems is not necessarily convergent. Mathematical Programming, 155(1):57–79.
- Chen, M., Qi, X., He, Y., Ye, J., and Xiao, R. (2026). Simplegpt: Improving gpt via a simple normalization strategy. arXiv preprint arXiv:2602.01212.
- Collobert, R. (2004). Large scale machine learning. Technical report, Université de Paris VI.
- Da Silva, A. B. and Gazeau, M. (2020). A general system of differential equations to model first-order adaptive algorithms. The Journal of Machine Learning Research, 21(1):5072–5113.
- Das, R., Agarwal, N., Sanghavi, S., and Dhillon, I. S. (2024). Towards quantifying the preconditioning effect of adam. arXiv preprint arXiv:2402.07114.
- DeepSeek-AI, Xu, A., Li, B., Lin, B., and Xue, B. (2026). Deepseek-v4.1-flash: Pushing the limits of KV cache compression. CoRR, abs/2609.19969.
- Deng, S., Ouyang, Z., Pang, T., Liu, Z., Jin, R., Yu, S., and Yang, Y. (2026). Rmnp: Row-momentum normalized preconditioning for scalable matrix-based optimization. arXiv preprint arXiv:2603.20527.
- Dewulf, A., Pai, D., Yang, L., Zhang, A., and Keigwin, B. (2026). Aurora: A leverage-aware optimizer for rectangular matrices.

- Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., and Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations.
- Forsythe, G. E. and Straus, E. G. (1955). On best conditioned matrices. Proceedings of the American Mathematical Society, 6(3):340–345.
- Götze, F., Kösters, H., and Tikhomirov, A. (2015). Asymptotic spectra of matrix-valued functions of independent random matrices and free probability. Random Matrices: Theory and Applications, 4(02):1550005.
- Held, W. (2026). Scaling Laws That Extrapolate 300× past the Fit. Open Athena Blog.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., Casas, D. d. L., Hendricks, L. A., Welbl, J., Clark, A., et al. (2022). Training compute-optimal large language models. arXiv preprint arXiv:2203.15556.
- ICLR (2018). ICLR 2018 Schedule Overview. https://iclr.cc/Conferences/2018/ScheduleOverview. Lists On the Convergence of Adam and Beyond as the Best Paper Award.
- ICLR (2025). Announcing the Test of Time Award Winners from ICLR 2015. https://blog.iclr.cc/2025/04/14/announcing-the-test-of-time-award-winners-from-iclr-2015/. Accessed 27 May 2025.
- Jordan, K. (2026). Modded-nanogpt: A speedrun to train a 124m parameter transformer efficiently. https://github.com/KellerJordan/modded-nanogpt. Accessed: 2026-06-23.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. (2024). Muon: An optimizer for hidden layers in neural networks.
- Kingma, D. P. and Ba, J. (2014). Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980.
- Kunstner, F., Yadav, R., Milligan, A., Schmidt, M., and Bietti, A. (2024). Heavy-tailed class imbalance and why adam outperforms gradient descent on language models. arXiv preprint arXiv:2402.19449.
- Li, Z., Liu, L., Liang, C., Chen, W., and Zhao, T. (2025). Normuon: Making muon more efficient and scalable. arXiv preprint arXiv:2510.05491.
- Lindeberg, J. (1922). Eine neue herleitung des exponentialgesetzes in der wahrscheinlichkeitsrechnung. Mathematische Zeitschrift, 15(1):211–225.
- Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., Lu, C., Zhao, C., Deng, C., Zhang, C., Ruan, C., et al. (2024). Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437.
- Liu, Y., Gao, Y., and Yin, W. (2020). An improved analysis of stochastic gradient descent with momentum. arXiv preprint arXiv:2007.07989.
- Luo, L., Xiong, Y., Liu, Y., and Sun, X. (2018). Adaptive gradient methods with dynamic bound of learning rate. In International Conference on Learning Representations.
- Luo, Z.-Q. (1991). On the convergence of the lms algorithm with adaptive learning rate for linear feedforward networks. Neural Computation, 3(2):226–245.
- Ma, J., Huang, Y., Chi, Y., and Chen, Y. (2026). Preconditioning benefits of spectral orthogonalization in muon. arXiv preprint arXiv:2601.13474.
- Marčenko, V. A. and Pastur, L. A. (1967). Distribution of eigenvalues for some set of random matrices. Mathematics of the USSR-Sbornik, 1(4):457.

- Marek, M., Lotfi, S., Somasundaram, A., Wilson, A. G., and Goldblum, M. (2025). Small batch size training for language models: When vanilla sgd works, and why gradient accumulation is wasteful. arXiv preprint arXiv:2507.07101.
- OpenAI (2022). Chatgpt (nov 30 version) [large language model]. Accessed: 2025-05-15.
- Ormaniec, W., Dangel, F., and Singh, S. P. (2024). What does it mean to be a transformer? insights from a theoretical hessian analysis. arXiv preprint arXiv:2410.10986.
- Pastur, L. (2020). On random matrices arising in deep neural networks: Gaussian case. Pure and Applied Functional Analysis, 5(6):1395–1424.
- Porian, T., Wortsman, M., Jitsev, J., Schmidt, L., and Carmon, Y. (2024). Resolving discrepancies in compute-optimal scaling of language models. Advances in Neural Information Processing Systems, 37:100535–100570.
- Qu, Z., Gao, W., Hinder, O., Ye, Y., and Zhou, Z. (2022). Optimal diagonal preconditioning: Theory and practice. arXiv preprint arXiv:2209.00809.
- Rajbhandari, S., Rasley, J., Ruwase, O., and He, Y. (2020). Zero: Memory optimizations toward training trillion parameter models. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, pages 1–16. IEEE.
- Rajbhandari, S., Ruwase, O., Rasley, J., Smith, S., and He, Y. (2021). Zero-infinity: Breaking the gpu memory wall for extreme scale deep learning. In Proceedings of the international conference for high performance computing, networking, storage and analysis, pages 1–14.
- Reddi, S. J., Kale, S., and Kumar, S. (2018). On the convergence of adam and beyond. In International Conference on Learning Representations.
- Scholar, G. (2025). https://scholar.google.com/scholar?oi=bibs&hl=en&cites=16194105527543080940,10561642725708924006,8776215530672338536,17607154055187750797,8498514209881222824,3931560505490345047,16226219632797774343,16111079307796299296,13264970321150126215,11869859376987161805,11430597276676453789,5669591665425275538,1944550801657937622,275207800116052367,630464762792003720,14056964711882014466,3067190135652312858,17573188221268842192,9561591289532092532,5915381407158841087. Google Scholar.
- Shi, N., Li, D., Hong, M., and Sun, R. (2020). Rmsprop converges with proper hyper-parameter. In International Conference on Learning Representations.
- Srećković, T., Geiping, J., and Orvieto, A. (2025). Is your batch size the problem? revisiting the adam-sgd gap in language modeling. arXiv preprint arXiv:2506.12543.
- Su, J. (2026). A brief look at k3's moe and attention.
- Sun, R., Luo, Z.-Q., and Ye, Y. (2020). On the efficiency of random permutation for admm and coordinate descent. Mathematics of Operations Research, 45(1):233–271.
- Sun, R. and Ye, Y. (2021). Worst-case complexity of cyclic coordinate descent: O(n²) o(n²) gap with randomized version. Mathematical Programming, 185:487–520.
- Tao, T. (2012). Topics in random matrix theory, volume 132. American Mathematical Soc.
- Team, K., Bai, T., Bai, Y., Bao, Y., Cai, J., Cai, X., Cao, P., Cao, Y., Chai, Z., Charles, Y., et al. (2026). Kimi k3: Open frontier intelligence. arXiv preprint arXiv:2607.24653.
- Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. (2023). Llama 2: Open foundation and fine-tuned chat models. arXiv preprint arXiv:2307.09288.

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. (2017). Attention is all you need. In Advances in neural information processing systems, volume 30, pages 5998–6008.
- Wen, K., Hall, D., Ma, T., and Liang, P. (2025a). Fantastic pretraining optimizers and where to find them. arXiv preprint arXiv:2509.02046.
- Wen, Z., Shi, Y., Wang, J., Luo, P., Qiao, L., Li, D., and Sun, T. (2025b). Sron: State-free llm training via row-wise gradient normalization.
- Wortsman, M., Liu, P. J., Xiao, L., Everett, K., Alemi, A., Adlam, B., Co-Reyes, J. D., Gur, I., Kumar, A., Novak, R., et al. (2023). Small-scale proxies for large-scale transformer training instabilities. arXiv preprint arXiv:2309.14322.
- Yan, Y., Yang, T., Li, Z., Lin, Q., and Yang, Y. (2018). A unified analysis of stochastic momentum methods for deep learning. arXiv preprint arXiv:1808.10396.
- Yu, H., Jin, R., and Yang, S. (2019). On the linear speedup analysis of communication efficient momentum sgd for distributed non-convex optimization. In International Conference on Machine Learning, pages 7184–7193. PMLR.
- Yuan, J., Zou, J., Wang, S., Liu, Y., and Nie, F. (2026). Nora: Normalized orthogonal row alignment for scalable matrix optimizer. arXiv preprint arXiv:2605.03769.
- Zaheer, M., Reddi, S., Sachan, D., Kale, S., and Kumar, S. (2018). Adaptive methods for non-convex optimization. In Bengio, S., Wallach, H., Larochelle, H., Grauman, K., Cesa-Bianchi, N., and Garnett, R., editors, Advances in Neural Information Processing Systems, volume 31. Curran Associates, Inc.
- Zhang, H., Morwani, D., Vyas, N., Wu, J., Zou, D., Ghai, U., Foster, D., and Kakade, S. (2024a). How does critical batch size scale in pre-training? arXiv preprint arXiv:2410.21676.
- Zhang, Y., Chen, C., Ding, T., Li, Z., Sun, R., and Luo, Z.-Q. (2024b). Why transformers need adam: A hessian perspective. Advances in Neural Information Processing Systems, 37:131786–131823.
- Zhang, Y., Chen, C., Shi, N., Sun, R., and Luo, Z.-Q. (2022). Adam can converge without any modification on update rules. Advances in neural information processing systems, 35:28386–28399.
- Zhang, Y., Li, B., Chen, C., Luo, Z.-Q., and Sun, R. (2026). Adam converges without any modification on update rules. arXiv preprint arXiv:2603.02092.
- Zhu, H., Zhang, Z., Cong, W., Liu, X., Park, S., Chandra, V., Long, B., Pan, D. Z., Wang, Z., and Lee, J. (2025). Apollo: Sgd-like memory, adamw-level performance. Proceedings of Machine Learning and Systems, 7.
- Zipf, G. K. (1949). Human Behavior and the Principle of Least Effort: An Introduction to Human Ecology. Addison-Wesley Press, Cambridge, MA.

---

## 深度解读

> 本部分按 12 环节框架撰写。信息分级标注：【文献】已有文献结论 / 【推断】基于证据的合理推断 / 【猜测】不确定的猜测。未标注者为论文原文明确声称。

---

### 环节 1 · 论文提出并解决的研究问题

训练一个 13B 模型，Adam 的两个动量缓冲区 $m$ 和 $v$ 要吃掉约 104 GB 显存，单张 A100-80GB 装不下。业界的应对是 CPU offload 和优化器状态分片，代价是延迟上升、训练变慢。这是第 4 章的出发点。整篇论文的起点比这个更靠前，也更让人不安。

Adam 是 Llama、Qwen、DeepSeek 系列的默认优化器，引用量超过 25 万，拿了 ICLR 2025 Test-of-Time Award。但它的理论基础是脆的：ICLR 2018 最佳论文（Reddi et al.）证明 Adam 在简单凸例子上会发散，条件是 $\beta_1 < \sqrt{\beta_2}$。而所有主流配置都满足这个条件：$(0.9, 0.999)$ 时 $0.9 < 0.9995$，GPT-3/Llama/DeepSeek 用的 $(0.9, 0.95)$ 时 $0.9 < 0.9747$。按定理，这些配置都该发散。实际上没人见过发散。

论文把这个裂缝拆成四个问题：

1. **安全性**：vanilla Adam 究竟发散还是收敛？如果能收敛，超参该怎么选才安全？
2. **神秘行为**：SGD 在 CNN 上打平 Adam，在 Transformer 上大幅落后。是什么特殊问题结构在驱动这个差距？
3. **问题结构**：NN 的 Hessian 特殊结构何时出现、为什么出现？根因是什么？
4. **设计原则**：能不能利用 NN 特有的问题结构造出更好的优化器？

为什么重要。作者给的理由是钱：现代训练动辄数百万美元，由未知因素造成的哪怕很小的风险在财务上都无法承受。这个理由不算修辞，它对应着一个真实的操作困境：你没法判断一次 loss spike 是偶然还是优化器正在失效。

价值。三层。理论层：给出未修改 Adam 的收敛性保证（作者称据其所知为首个），并在 $(\beta_1,\beta_2)$ 二维平面上刻画出相变。实践层：给出 $\beta_2$ 与批大小的调参准则，可直接落到 LLM 预训练。工具层：Adam-mini 省 50% 优化器显存，被独立复现并被多个领域采用。

---

### 环节 2 · 之前被解决了吗？之前研究为什么不足

**Adam 的收敛性**。Reddi et al. 2018 之后，补救方案都走“改算法”路线：AMSGrad 强制 $v_k$ 单调不减，AdaBound 把 $v_k$ 夹在 $[C_l, C_u]$ 里以保证有效步长有界。这些方案在文献里被反复讨论，在工业界几乎没人用。缺口很直接：原版 Adam 本身好不好，没人回答。

更具体的缺口在量词顺序。Reddi 的构造是“先固定 $(\beta_1,\beta_2)$，再挑一个问题（准确说是挑 mini-batch 数量 $n$）”，所以对不同的 $(\beta_1,\beta_2)$ 要用不同的 $n$，问题类随超参而变。实践中是反过来的：批大小先定，超参后调。两个设定不矛盾，但结论不能直接搬过来。

第三个缺口在假设。后续分析普遍加两条假设：有界梯度 $\|\nabla\ell\|\le G$ 和有界方差。作者指出前者直接排除了发散的可能性（梯度有界则不可能发散到无穷），后者（等价于 $D_1 = n$）则把本文的反例 (2.6) 排除在函数类之外。有界方差条件甚至在凸二次最小化问题上都不成立，论文在 [Zhang et al., 2026] Appendix A.2 给了证明。

**Hessian 结构**。近块对角 Hessian 最早由 Collobert 2004 在一个简单 NN 上通过实验报道，归因于 CE loss。这个归因此后被当作常识。论文挑战了它。

**Adam vs SGD 的差距**。此前没有从 Hessian 结构出发的解释。作者的判断是：优化器行为与 NN 内在结构的耦合，是经典理论没有充分刻画的部分。

---

### 环节 3 · 重建作者的思考路径

这一节只用论文之前的背景、失败模式与经验观察，不把论文自身的贡献当前提。

**第一条线：从“理论说 A、现实说非 A”开始**。读完 Reddi 2018 的人都会撞上那个刺眼的事实：默认超参落在它划出的发散区里，而没人见过发散。这类裂缝通常有两条出路，攻击定理本身，或者攻击定理的量词顺序。

作者走的是第二条，而且证据在原文里就摆着：Reddi 的 Appendix B Eq. (7) 需要“一个依赖于 $\beta_1$ 和 $\beta_2$ 的常数 $n$”。$n$ 跟着超参变，问题类就跟着变。实践者的操作顺序恰好相反。把量词换过来之后，命题变成：固定问题，Adam 的行为随 $(\beta_1,\beta_2)$ 怎么变？

这个问题只能先做实验。MNIST 和 CIFAR-10 上扫 $(\beta_1,\beta_2)$，看到的是平面上的一块红（不稳定）、一块蓝（稳定）。相变这个概念就是这么冒出来的，它不是先设想再验证的。

**第二条线：同一个算法，两种相反表现**。Adam 在随机高斯二次目标上不如 GD，在 Transformer 上远超 SGD。这两件事同时成立，说明决定胜负的变量不在算法里，在问题的几何里。

几何的载体是 Hessian。数值线性代数早有共识：对角预条件子的效力依赖 Hessian 的结构（对角、三对角、对角占优等），在稠密 Hessian 上表现差，因为抓不住主导曲率的非对角耦合。高斯二次问题按构造就是稠密的，这解释了 Adam 在那里为什么失手。

于是“Adam 何时有效”被翻译成“Hessian 长什么样”。这一步可以做成控制变量实验：人造二次问题，只改 Hessian 的对角性度量 $\tau$、维度 $d$、条件数 $\kappa$，看预条件后的条件数之比。Fig 3.2 的结论是 $\tau$ 越小（越接近对角）效果越好，趋势干净。

**第三条线：NN 的 Hessian 为什么近块对角**。先有线性代数的直觉：$y = Wx$ 中第 $i$ 个神经元 $y_i$ 的变化只依赖 $W$ 的第 $i$ 行 $w_i^\top$，与其他行无关。行与行不耦合，块对角就出现了。

这个直觉可以升级成计算图语言：任意一对连通的 link 在损失里产生乘性关系，从而给出非零 Hessian 元；未连通的一对给出零或趋零的元。深层网络里任意两条远距离 link 之间基本总有连通路径，这解释了远距离层间 Hessian 的稠密形态。

但这个直觉有两处不够：它解释不了训练中块循环分量为什么消失；它也不是严格论证。所以需要显式 Hessian 表达式加渐近谱分析。技术障碍是 ReLU 与 CE loss 让 $X$ 和 $\Lambda$ 相依（$X\Lambda X^\top$ 中 $\Lambda$ 依赖 $X$），而 MP 律要求独立。作者的出路是 Lindeberg 插值做解耦，配合一个他们称之为“渐近独立性”的现象：相依性随 $d\to\infty$ 减弱。

**第四条线：既然结构是块状的，学习率就不必逐坐标**。块对角说明 Hessian 的耦合被限制在块内；块异质说明块与块的谱差别很大。Adam 给每个参数一个学习率，远超必要。块内用一个标量够不够？这是 Adam-mini 的全部出发点。

这四步里，每一步都是被前一步“不够”推出来的。相变来自量词顺序的裂缝，Hessian 视角来自同一算法两种表现的反差，严格理论来自计算图直觉的两处不足，Adam-mini 来自块结构与逐坐标学习率之间的浪费。

---

### 环节 4 · 方法 Intuition

**相变的机制**。Adam 的更新方向是 $\mathbb{E}(m_k/\sqrt{v_k})$。$\beta_2$ 大时 $v_k$ 变化慢，$1/\sqrt{v_k}$ 集中在 $1/\sqrt{\mathbb{E}_k(v_k)}$ 附近，于是期望更新方向约等于 $\nabla\ell(\theta_k)/\sqrt{\mathbb{E}_k(v_k)}$，落在梯度方向的对偶锥里，是下降方向。$\beta_2$ 小时 $v_k$ 紧跟当前梯度，归一化“与时俱进”，方向可能翻到反侧。Fig 2.6 画的正是这件事：$\beta_2$ 从 1 降到 0，$\mathbb{E}(m_k/\sqrt{v_k})$ 从贴合 $\nabla f(x_k)$ 逐步偏离到反方向。

论文对 $\beta_2$ 小的情形有个更物理的说法：$v_k$ 的快速变化提供了“与时俱进”的归一化，削弱了本该占优的绿色力（收缩力），红色力（扩张力）压过去，就发散。加大 $\beta_2$ 放缓 $v_k$ 的变化，绿色力重新占优。

**Adam 有效的机制**。两个条件缺一不可。

块对角是前提：Hessian 近似块对角意味着主导曲率的耦合被限制在块内，对角预条件子不会漏掉跨块的耦合项。

块异质是关键：块与块的谱差别大时，SGD 对所有块施加同一个学习率，条件数差的块被拖住。Adam 的逐坐标学习率能分别匹配各块的尺度。这才是 Adam 赢 SGD 的原因，块对角只是让逐坐标学习率“不浪费”。

**结构的来源**。大矩阵变量的连续乘法。CE loss 不是关键，论文明确挑战了 Collobert 2004 的归因。

---

### 环节 5 · 具体方法 + 真实例子走 pipeline

以 Adam-mini 的一步为例，因为它是整篇论文里最可执行的部分。

**输入**：一个 Transformer 某一层的权重矩阵 $W \in \mathbb{R}^{m\times n}$，以及它这一步的梯度 $G$ 和一阶动量 $M$。取一个具体规模：$m = 2048$（输出神经元数），$n = 1024$（输入维度），$h = 16$ 个 attention head。

**Step 1 · 按 Hessian 结构分块**。这一层的类型决定分法：

- 若是 Query 或 Key 权重，按 head 分。16 个块，每块含 $2048/16 = 128$ 行。
- 若是其他权重（MLP 的 up/down 投影、Value、Output），按行分。2048 个块，每块是 1 行 1024 个参数。

这个规则不是拍脑袋，它直接读自 Fig 3.4：Transformer 中 MLP 等模块的 Hessian 块对应权重矩阵的一行，Query 与 Key 模块的块对应一个 head（head 之间固有的并行计算带来的额外块对角性）。

**Step 2 · 块内求二阶矩均值**。对第 $b$ 块：

<div class="math-block">
$$v_{\mathrm{mean},b} = (1-\beta_2)\,\mathrm{mean}(g_b \odot g_b) + \beta_2\,v_b$$
</div>

注意这里是块内取均值再走 EMA，Adam 是逐坐标取平方再走 EMA。

**Step 3 · 块内所有参数共用一个学习率**。第 $b$ 块的学习率是 $\eta/\sqrt{v_{\mathrm{mean},b} + \epsilon}$。

**输出**：更新后的 $W$。矩阵形式就是一次逐行（或逐 head 组）归一化：

<div class="math-block">
$$W_{k+1} = W_k - \eta_k \operatorname{Diag}(v_{\mathrm{mean}})^{-1/2} M_k$$
</div>

**显存账**。Adam 的 $v$ 是 $d$ 维（每个参数一个），Adam-mini 的 $v_{\mathrm{mean}}$ 是 $B$ 维（每个块一个）。上面的例子里，$B = 2048$ 或 $16$，而 $d = 2048 \times 1024 = 2.1\times10^6$。论文说这把 Adam 的 $v$ 中 $\ge 99.9\%$ 的元素替换成可忽略数量的标量。$m$ 仍需保留，所以总体省约 50% 优化器状态显存。回到 13B 的例子：104 GB 里 $v$ 那一半（约 52 GB）几乎归零。

**分布式兼容性**。head 与行通常不会被切分到不同 GPU 上，计算 $v_{\mathrm{mean}}$ 不需要通信开销。这是这个设计在工程上比“按任意方式分块”更占便宜的地方。

---

### 环节 6 · 核心数学推导从 0 开始

#### 6.1 麻烦在哪：分母里的随机变量

Adam 的更新是 $\theta_{k+1} = \theta_k - \eta_k m_k/(\sqrt{v_k}+\epsilon)$。$v_k$ 是随机变量，而且在分母上。这让整个系统变成一个随机非线性动力系统。两个具体困难：

1. $v_k$ 是历史梯度的加权几何和，$\nabla\ell_{\tau_k}(\theta_k)$ 在不同步之间是相依的。
2. $v_k$ 可能取到 0，$1/\sqrt{v_k}$ 在 0 处爆炸。

要证明收敛，需要控制 $\mathbb{E}_k\left(\nabla\ell_{\tau_k}(\theta_k)/\sqrt{v_k}\right)$。如果能把分母的随机性“冻住”，就有

<div class="math-block">
$$\mathbb{E}_k\left(\frac{\nabla\ell_{\tau_k}(\theta_k)}{\sqrt{v_k}}\right) \approx \frac{\mathbb{E}_k(\nabla\ell_{\tau_k}(\theta_k))}{\sqrt{\mathbb{E}_k(v_k)}} = \frac{\nabla\ell(\theta_k)}{\sqrt{\mathbb{E}_k(v_k)}}$$
</div>

右边是梯度方向的正标量倍，落在 $\nabla\ell(\theta_k)$ 的对偶锥里，是下降方向。这就是收敛的来源。

#### 6.2 大 $\beta_2$ 让分母集中

Lemma 2.1 说的就是“冻住”这件事：以至少 $1 - n\exp\left(-\frac{\delta^2}{(1-\beta_2)(28/(3n)+8/(3\delta))}\right)$ 的概率，

<div class="math-block">
$$\frac{C_{\mathrm{lower}}}{\sqrt{\mathbb{E}_k(v_{l,k})}} \le \frac{1}{\sqrt{v_{l,k}}} \le \frac{C_{\mathrm{upper}}}{\sqrt{\mathbb{E}_k(v_{l,k})}}$$
</div>

其中 $C_{\mathrm{lower}}, C_{\mathrm{upper}}$ 在 $\beta_2\to 1$ 时都趋于 1。关键是这个界不需要对随机梯度加任何有界性条件。

为什么大 $\beta_2$ 有帮助。直观上 $v_k$ 是历史平方梯度的指数加权平均，$1-\beta_2$ 越小，窗口越长，$v_k$ 被过去很多步“平均”过，波动就越小。反过来 $\beta_2$ 小则窗口短，$v_k$ 基本等于当前梯度平方，波动大。

证明技巧值得单独说。作者利用了 Adam 的两个特殊性质：随机梯度在 $v_k$ 中有“几何和”结构；随机梯度索引从一个有限索引集里均匀采样。做法是把 $1/\sqrt{v_k}$ 的动态映射到一列独立同分布 Bernoulli 随机变量的动态上（Bernoulli 天然有界，好分析），再通过若干解耦步骤映射回来。等于是用一个有界的代理过程去追踪一个可能无界的随机变量序列。

指数里的 $(1-\beta_2)$ 在分母上，这解释了为什么界要求 $\beta_2$ 靠近 1。

#### 6.3 定理 2.2 的收敛界怎么读

<div class="math-block">
$$\min_{k\in[1,T]} \mathbb{E}\left[\min\left\{\frac{\|\nabla\ell(\theta_k)\|_2^2}{\sqrt{D_0}},\ \frac{\|\nabla\ell(\theta_k)\|_2^2}{2\sqrt{dD_1}}\right\}\right] = O\left(\frac{\log T}{(1-\beta_2)\sqrt{T}}\right) + O\left((1-\beta_2)\sqrt{D_0}\right)$$
</div>

两项分开看：

- 第一项 $O(\log T/((1-\beta_2)\sqrt T))$ 随 $T$ 增大趋于 0，是收敛的部分。$\log T/\sqrt T$ 这个阶与 SGD 在同样条件下的收敛率相当。$1/(1-\beta_2)$ 是 $\beta_2$ 的代价：$\beta_2 = 0.95$ 时是 20 倍，$\beta_2 = 0.999$ 时是 1000 倍。
- 第二项 $O((1-\beta_2)\sqrt{D_0})$ 不随 $T$ 衰减，是收敛半径。$D_0$ 来自仿射方差条件的常数项。$D_0 > 0$ 时只能收敛到临界点的邻域，$D_0 = 0$（可实现情形）时第二项消失，收敛到精确临界点。

#### 6.4 块异质为什么让对角预条件子赢：条件数的两种读法

这是第 3 章最值得讲清楚的一处。设 $H$ 块对角，$H = \operatorname{diag}(H_1,\dots,H_L)$，第 $l$ 块的条件数是 $\kappa_l = \lambda_{\max}(H_l)/\lambda_{\min}(H_l)$，整体条件数是 $\kappa = \lambda_{\max}(H)/\lambda_{\min}(H)$。

关键在于这两个量的取值范围不同：

<div class="math-block">
$$\kappa = \frac{\max_l \lambda_{\max}(H_l)}{\min_l \lambda_{\min}(H_l)}, \qquad \max_l \kappa_l = \max_l \frac{\lambda_{\max}(H_l)}{\lambda_{\min}(H_l)}$$
</div>

$\kappa$ 的分子取所有块里最大的最大特征值，分母取所有块里最小的最小特征值，跨越了不同块。$\max_l\kappa_l$ 的分子分母来自同一块。

举个数。块 1 的特征值落在 $[1, 1000]$，块 2 的落在 $[0.001, 1]$：

- $\kappa_1 = 1000$，$\kappa_2 = 1000$，所以 $\max_l\kappa_l = 1000$
- $\kappa = 1000/0.001 = 10^6$

同一组矩阵，$\kappa$ 比 $\max_l\kappa_l$ 大 1000 倍。差别全部来自块与块之间的尺度差异，也就是块异质性。

定理 3.2 说的是：

<div class="math-block">
$$\ell(\theta^{k+1}_{\mathrm{Adam}}) - \ell^* \le \max_{l\in[L]}\left(1-\frac{1}{r\kappa_l}\right)\big(\ell(\theta^k_{\mathrm{Adam}}) - \ell^*\big)$$
</div>

<div class="math-block">
$$\ell(\theta^{k+1}_{\mathrm{GD}}) - \ell^* \ge \left(1-\frac{2}{\kappa+1}\right)^2\big(\ell(\theta^k_{\mathrm{GD}}) - \ell^*\big)$$
</div>

Adam 的率由 $\max_l\kappa_l$ 控制，GD 的率由 $\kappa$ 控制。块异质越强，$\kappa/\max_l\kappa_l$ 越大，Adam 的相对优势越大。

论文给的数值：在块异质的二次模型上做 1000 次随机试验，标准高斯随机初始化下 $r\le 1000$ 的概率 $\ge 2/3$。由于 $\max_l\kappa_l \approx 1$，以高概率有 $r\cdot\max_l\kappa_l \le 1000$，比 $\kappa = 5000$ 小约 5 倍。也就是说块异质下 Adam 大约快 5 倍。

这个结论的直观版本：Adam 的复杂度与“全局”条件数 $\kappa$ 无关，只与块内条件数有关。

#### 6.5 证明里的解耦（Lindeberg 插值）

3.1 节的证明要刻画相依随机矩阵乘积 $X\Lambda X^\top$ 的极限谱，$X$ 的元素 i.i.d. Gaussian，$\Lambda$ 是相依于 $X$ 的对角矩阵。相依矩阵乘积在随机矩阵理论里是非标准问题。

作者的观察：$X$ 与 $\Lambda$ 的相依性完全来自 ReLU 与 CE loss，且随 $d\to\infty$ 减弱（渐近独立性）。四步：

1. 引入解耦矩阵 $\tilde H_{ii}$，用 $X$ 的独立副本 $\tilde X$ 构造，目标是证 Stieltjes 变换之差趋于 0。
2. 定义插值 $X(t) = \sqrt{t}X + \sqrt{1-t}\tilde X$，$t\in[0,1]$。$X(1)=X$，$X(0)=\tilde X$。于是差值写成 $\int_0^1 \mathbb{E}[\frac{d}{dt}s_{H_{ii}(t)}(z)]dt$。
3. 用 Stein 引理 $\mathbb{E}[Zf(Z)] = \mathbb{E}[f'(Z)]$ 算被积项，证明它以 $O(1/\sqrt N)$ 衰减到零。
4. 解耦后 $\tilde\Lambda$ 与 $X$ 独立，直接用广义 Marčenko–Pastur 律，再对函数方程做 Taylor 展开得到极限二阶矩。

作者自己指出：没有 ReLU 与 CE loss 带来的渐近独立性，Step 3 会失效。所以它只覆盖了一个特定情形，不是一般的相依随机矩阵结果。

---

### 环节 7 · 实验设计

| 提出的问题 | 设计了什么实验 | 答案是什么 |
| --- | --- | --- |
| 固定问题后，Adam 在 $(\beta_1,\beta_2)$ 平面上是分区行为吗？ | MNIST 与 CIFAR-10 上对 $(\beta_1,\beta_2)$ 做大规模扫描，记录训练损失（Fig 2.1 c,d） | 是。上方蓝色区稳定，下方红色区不稳定，与理论相图吻合 |
| 批大小与 $\beta_2$ 阈值是什么关系？ | MNIST 上固定 $\beta_1=0.9$，扫 batch size $\times\beta_2$，看损失热力图（Fig 2.3 a） | 批越小需要越大的 $\beta_2$ |
| 大 $\beta_2$ 下收敛到临界点还是邻域？ | 二次目标，分 $D_0>0$ 与 $D_0=0$ 两种设定，递减步长 $\eta_k = 0.1/\sqrt k$（Fig 2.3 b,c） | $D_0>0$ 时梯度范数卡在非零平台（邻域），$D_0=0$ 时收敛到精确临界点 |
| 小 $\beta_2$ 下发散是真的吗？ | 在反例 (2.6) 上跑 Adam，$n=20$ 画相图，$n=10/50$ 跑 50k 步看最优性间隙（Fig 2.4）；$a=1,n=3$ 看动力学（Fig 2.5） | 是。着色区域内发散到无穷，区域随 $n$ 增大而扩张 |
| 随机化或递减步长能阻止发散吗？ | 复现 Reddi 的 Fig 1，分别用循环顺序、随机顺序、$\eta_k = 1/\sqrt k$（Fig 2.2） | 都不能。随机化无效，递减步长也无效 |
| Adam 的对角预条件子在什么 Hessian 结构下有效？ | 人造高斯二次，扫维度 $d$、条件数 $\kappa$、对角性 $\tau$，看预条件后条件数之比 $r$（Fig 3.2） | Hessian 越接近对角越有效，稠密时无效 |
| NN 的 Hessian 真的是块对角吗？ | 1 隐层网络（$m=8,d=C=500$）与 4 层网络（$d=m=C=500$），画 0%/50%/100% 三个时点的 Hessian 热力图（Fig 3.3）；Transformer 各模块（Fig 3.4） | 是。1 隐层 8+500 块，4 层每层 500 块；块循环与稠密分量随训练消失，块对角保留。Transformer 中 Q/K 按 head 分块，其余按行分块 |
| 输出维度 $C$ 如何影响块对角性？ | 1 隐层网络（8 个隐层神经元），$C = 10/100/1000$ 画 $H_{ww}$（Fig 3.6） | $C$ 越大块对角越清晰，背景噪声消失。与定理 3.1 的 $O(1/C)$、$O(1/C^2)$ 一致 |
| 块异质性是 Transformer 特有的吗？ | ResNet18 / BERT / GPT2-nano 初始化时各块 Hessian 谱之间的 JS 距离（Fig 3.7） | CNN 的块谱 JS 距离显著小于 Transformer |
| 块异质性的来源是什么？ | 小 Transformer，词表 256，服从 Zipf 定律的标签不平衡数据，跟踪 embedding 与输出层 Hessian（Fig 3.8） | embedding 层初始化即异质，块量级与 token 频率相关；输出层初始化同质，训练中出现异质 |
| Adam-mini 保持性能吗？ | Llama 2 架构 39M–1B，C4，Chinchilla 风格 token 预算，画 loss-vs-FLOPs 与 final loss-vs-params（Fig 4.2） | 两条曲线重合，同时省 50% 优化器显存 |

---

### 环节 8 · Take aways

1. **Adam 的安全性由 $(\beta_1,\beta_2)$ 与问题（主要是批大小）共同决定。** 存在相变，$\beta_2$ 越过依赖问题的阈值就收敛。
2. **调参规则：小 batch 要调大 $\beta_2$。** Marek et al. 2025 的启发式 $\beta_2 \to \beta_2^{B_2/B_1}$ 与这个理论一致，已被开放的 LLM 预训练项目 Marin 采用。
3. **越过阈值后，$\beta_2$ 再大也不一定更好。** 收敛区间 $[\beta_2^*, 1)$ 内速率含 $1/(1-\beta_2)$ 因子。LLM 实践中 $\beta_2 = 0.95$ 收敛时，换成 0.999 反而可能更差。
4. **Adam 有效的前提是 Hessian 近似块对角，而块对角来自大矩阵变量的连续乘法，不来自 CE loss。** 这直接推翻了 Collobert 2004 以来的传统归因。
5. **块对角是前提，块异质才是 Adam 赢 SGD 的关键。** Adam 的复杂度与全局条件数 $\kappa$ 无关，只与块内条件数有关。
6. **学习率不必逐坐标给。** 块级标量就够，Adam-mini 把 $v$ 中 $\ge 99.9\%$ 的元素换成可忽略数量的标量，省 50% 优化器显存。
7. **Muon 可以读成“块对角预条件的 GD”，一个块对应 $W$ 的一行。** 这解释了 Muon 为什么不适合 embedding 与输出层（跨 token 的异质性它处理不了），也解释了为什么应该做 head-wise Muon，后者已被 DeepSeek V4.1 Flash 与 Kimi K3 采用。
8. **计算图语言可以预测 Hessian 结构。** 问“任意两条 link 之间有没有连通路径”即可。这是 3.2 节之后没有被系统使用的工具。

---

### 环节 9 · 最脆弱的假设

**A1 · 定理 2.2 的 $\beta_2$ 阈值在实用 $n$ 下近乎空洞。** 阈值是 $\gamma_1(n) = 1 - O\left(\frac{1-\beta_1^n}{n^5}\right)$。取 $\beta_1 = 0.9$、$n = 1000$（对应一个相当大的 batch，$D/n$ 很小）：$\beta_1^n = 0.9^{1000} \approx 10^{-46}$，所以 $1-\beta_1^n \approx 1$，$1/n^5 = 10^{-15}$，$\gamma_1 \approx 1 - O(10^{-15})$。这要求 $\beta_2$ 几乎等于 1，而 $\beta_2 = 1$ 时 Adam 本身不适定（论文自己指出：$\beta_2=1$ 且 $v_0 = 0$ 时 $v_k$ 恒为 0）。后果是定理 2.2 作为“安全保证”，对实践中的 $(0.9, 0.95)$ 配置不提供任何覆盖。论文的实际指导价值在 $O(\cdot)$ 的方向上（$n$ 越大 $\beta_2$ 要越大），数值本身给不出可用结论。作者自己声明“不声称该 $\beta_2$ 阈值是紧的”。

**A2 · 反例 (2.6) 依赖 $D_1 \ge 2n^2$，而真实深度学习问题的 $D_1$ 未知。** 定理 2.3 的问题类要求 $D_1 \ge 2n^2$，有界方差条件是 $D_1 = n$。论文说 $D_1\in(n, 2n^2)$ 之间是否存在反例是开放问题。这留下一个缺口：真实 NN 训练中 $D_1$ 落在哪里？【推断】$D_1$ 可以在训练中直接统计（比较 $\sum_i\|\nabla\ell_i\|^2$ 与 $\|\nabla\ell\|^2$），但论文没有报告这类实测。如果实测 $D_1$ 接近 $n$，发散区在实践中就不存在，相变的“危险侧”只是理论构造。

**A3 · 定理 3.1 的数据假设是 i.i.d. 标准高斯。** 输入数据矩阵 $X$ 的每个元素独立同分布服从 $N(0,1)$。真实数据（token embedding、图像像素）严重非高斯、相关、重尾。结论 $O(1/C)$、$O(1/C^2)$ 依赖这个假设。论文自己说“我们并不处理一般的相依随机矩阵问题；我们只解决了其中一个特定情形”。

**A4 · 定理 3.2 的 $\beta_2 = 1$ 让结论与真实 Adam 脱节。** $\beta_2 = 1$ 意味着 $v$ 恒等于 $v_0$（初始梯度），预条件子在整场训练中冻结。真实 Adam 用 $\beta_2 = 0.95$ 或 $0.999$，$v$ 持续更新。作者自己承认任何 $\beta_2 < 1$ 都会在二次目标上导致不收敛并出现极限环。所以定理 3.2 证明的是“固定的对角预条件子 + 块异质 Hessian”的收益，不是“真实 Adam”的收敛率。$\beta_2 = 1$ 对分析常数步长收敛率是必要的，这个限制本身合理，但“Adam 的复杂度与全局条件数 $\kappa$ 无关”这句话容易被读成对真实 Adam 的陈述。

**A5 · 块异质性的来源只被“部分归因”。** 论文列了两条：不平衡数据（Kunstner et al. 2024，在输出层 Hessian 中带来异质性）与 softmax 算子（Ormaniec et al. 2024，在 Attention 模块 Hessian 中带来异质性）。两条都是引用别人的结论，本论文只对不平衡数据补了 Fig 3.8 的经验证据。

**A6 · Adam-mini 的块划分依赖人工先验。** Q/K 按 head、其他按行，是从 Fig 3.4 读出来的。遇到没有明显 head 结构的架构（MoE、SwiGLU）要重新设计。论文把 SwiGLU MoE 列为未来方向。

---

### 环节 10 · 一周时间能做什么最小复现实验

**最该验的一点**：$\beta_2$ 阈值随批大小单调上升这个方向性结论。这是论文里最能直接落到调参实践的部分（备注 2、3），也是最脆弱的部分（A1：阈值在实用 $n$ 下近乎空洞）。方向对不对、数值差多远，一周能给出答案。

**实验设计**：

- 任务：MNIST 或 CIFAR-10 上训练一个小 MLP / 小 CNN。不需要 LLM，一台单卡 GPU 足够。
- 网格：batch size $\in\{32, 128, 512, 2048, 8192\}$（对应 $n = D/\text{batch size}$） $\times$ $\beta_2 \in\{0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999\}$。
- 固定 $\beta_1 = 0.9$，学习率固定或按 batch size 线性缩放。
- 每个配置 3 个随机种子，跑固定 epoch 数。
- 指标：最终训练损失、是否出现 loss spike 或 NaN、梯度范数。
- 产出：一张 (batch size $\times$ $\beta_2$) 的热力图，标出每个 batch size 下“能稳定收敛的最小 $\beta_2$”。

**验证判据**：如果论文的方向正确，热力图上应该看到一条从左下到右上的边界（批越大，最小可用 $\beta_2$ 越大）。如果边界是平的或没有，备注 2、3 的实用价值就存疑。

**预算**：$5\times 7\times 3 = 105$ 次小训练，MNIST MLP 每次几分钟，一台单卡一天内跑完。

**顺手能做的两件**（都不需要 GPU）：

1. 复现 Fig 3.2：人造高斯二次，扫对角性 $\tau$ 与维度 $d$，看预条件后条件数之比。NumPy 半小时。
2. 复现定理 3.2 的数值部分：块异质二次模型上做 1000 次随机试验，检验“$r \le 1000$ 的概率 $\ge 2/3$”与“Adam 比 GD 快约 5 倍”。NumPy 几小时。

这两件能直接检验论文给出的两个具体数值断言，成本极低。

---

### 环节 11 · 如果反对它，怎么设计反例

**反对点 A · 阈值没有实用价值**（针对 A1）。

找一个真实小模型 + 小 $n$，让 $\beta_2 = 0.95$（远低于理论阈值）稳定收敛到很低的梯度范数，同时把 $\beta_2$ 调到 0.9999 反而变差。这不否证定理（定理给的是充分条件），但说明阈值作为“指导”是空的。这实际上是环节 10 的实验的一部分。

**反对点 B · 块对角不是 Adam 赢 SGD 的必要条件**（针对第 3 章核心叙事）。

构造一个 Hessian 稠密（非块对角）、但谱高度异质的问题。如果 Adam 在上面仍然大幅优于 SGD，“块对角是前提”这个论断就松了。真正起作用的可能只有“异质性”，块对角只是常见情形下的附带现象。

**反对点 C · 块异质也不是必要条件**（针对第 3.2 节）。

构造一个 Hessian 块对角、块内高度非对角（块内稠密耦合）、块间尺度一致（无异质）的二次问题。此时块对角成立、异质不成立，SGD 应该打平 Adam。如果实验显示 Adam 仍大幅领先，说明还有别的机制在起作用。

**反对点 D · Adam-mini 的收益不来自 Hessian 结构**（最锋利、最容易做）。

把 Adam-mini 的块划分换成随机划分（块数相同、块大小相同，但不看 Hessian 结构）。如果性能一样好，说明收益只来自“学习率数量减少”这个正则化效应，“按 Hessian 结构划分”这个卖点不成立。

【推断】摘要版里没看到这个消融。这是整篇论文最该补的一个对照实验，成本极低（一行代码改划分规则）。它的缺失让 Adam-mini 的因果解释留了个口子。

**反对点 E · Muon 的块对角解读**（针对 3.2 节）。

构造一个权重矩阵 $W$，其 Hessian 的行与行之间高度耦合（跨行非对角项大）。按 (3.13)，Muon 对每行施加相同预条件子 $M_k^\top M_k$。如果这个预条件子对行间耦合无效，Muon 在这个问题上应该退化。构造的矩阵优化问题可以检验。

---

### 环节 12 · 调研后的 follow-up idea

**出发点：论文自己暴露的一个时间错配。**

Fig 3.8 报告了一个具体观察：embedding 层的 Hessian 在初始化时以及整个训练过程中都表现出块异质性，而**输出层的 Hessian 在初始化时表现出同质性，异质性在训练过程中才出现**。

把这个观察和第 4 章放在一起看，矛盾就出来了。Adam-mini 的块划分是静态的：分块规则在训练前定死，之后不变。但异质性是随训练出现的。这意味着：

- 在异质性还没出现的时候（初始化后的早期），输出层的块级标量学习率粒度是“过剩”的：逐坐标学习率能带来收益，块级却把它抹平了。
- 在异质性出现之后，如果块划分本身不匹配（比如异质性出现在比“一个块”更细的粒度上），块级粒度又不够。

**Idea：自适应粒度的优化器（Adaptive-Granularity Optimizer）。**

让优化器的学习率粒度随训练中实测的块谱异质性动态调整。

具体机制：

1. 每个参数块在线维护一个廉价的“块内各向异性”统计量。一个候选是块内梯度二阶矩的峰度或变异系数。块内如果各坐标的 $\mathbb{E}[g_j^2]$ 差异大，说明逐坐标学习率有用；差异小，说明块级标量足够。
2. 定义一个异质性指数 $\eta_k$，作为块谱 JS 距离的廉价代理（Fig 3.7 用 JS 距离衡量块间异质性，但那是离线全谱计算；需要一个在线估计）。
3. 规则：$\eta_k$ 低于阈值时，该块用块级标量学习率（Adam-mini 式）；高于阈值时，自动切回逐坐标学习率（Adam 式）。可以做成软混合：$v_{\text{eff}} = (1-\lambda_k) v_{\text{mean}}\mathbf{1} + \lambda_k v$，$\lambda_k$ 由 $\eta_k$ 决定。

**为什么这不是增量研究**：

- 现有工作（Adam-mini、NorMuon、RMNP、Nora、Sron、Apollo）的划分规则全部是静态的。论文本身也把划分原则写成两条固定的 case。
- 论文的 Hessian 结构分析（Fig 3.3 的三个时点、Fig 3.7 的 JS 距离、Fig 3.8 的训练中异质性出现）全部是事后分析读数。把这些读数变成优化器的运行时探针，是从“解释工具”到“控制信号”的一步跨越，不是在第 4 章后面再加一个变体。
- 它同时消耗了论文第 3 章（结构来源 + 动态力量）与第 4 章（设计原则）的结论，而现有后续工作只用了第 4 章。

**预期收益**：显存随训练的异质性水平动态变化。早期省显存，后期在需要的块上恢复精度，在同等显存预算下应该优于静态划分。

**主要风险**：

- 在线估计块内异质性本身有计算与显存成本，必须比它省下的显存便宜。可以只在少数关键块上估计，或用低频采样。
- 需要证明它比静态划分在同显存预算下更好，而不是只在固定配置下更好。评价指标要按“同等显存下的最终 loss”来比。
- 论文的异质性来源只被部分归因（不平衡数据、softmax）。如果某架构的异质性主要来自架构结构而非数据分布，动态探测可能抓不到。

**一个更轻的验证路径**：先不做完整的自适应优化器，只做诊断实验：在训练过程中每 $K$ 步测量各块的块内各向异性，画它随训练步数的曲线。如果这条曲线在多数层上确实从低位升起并在某个时点饱和，那么“静态划分浪费早期、粒度不足后期”这个前提就成立，自适应粒度才有理由做。这个诊断实验一周内可以完成（就是环节 10 的实验加几个统计量）。

---

---

## Review

> 审稿式评审。严重程度分级：CRITICAL（影响结论成立）/ MAJOR（影响结论适用范围或实用价值）/ MINOR（局部问题）。

---

### 总体评价

这是一篇把“理论的空洞”和“实践的经验”两头接起来的论文。选题价值高，结论有可操作性，落地物有真实采用（Adam-mini 被斯坦福独立复现，被粒子物理学家用于扩散模型训练；head-wise Muon 被 DeepSeek V4.1 Flash 与 Kimi K3 采用）。

核心叙事是一条完整的链：量词顺序的错位解释了 Adam 的发散争议 → 相变给出安全边界 → Hessian 块对角加块异质解释 Adam-SGD 差距 → 矩阵连乘解释块对角的来源 → 块结构直接产出 Adam-mini。每一步都用到上一步的结论，逻辑闭合得少见。

主要问题在于两个核心理论的松紧程度不一致，而且方向相反：第 2 章的 $\beta_2$ 阈值松到在实用 $n$ 下几乎没有约束力，第 3 章的 $\beta_2=1$ 假设紧到把真实 Adam 排除在外。这两个问题都不否证论文，但它们决定了哪些结论可以当成“保证”、哪些只能当成“方向”。

---

### 优点

**P1 · 量词顺序这个观察很干净。** Reddi 的“先定超参再挑问题”与实践的“先定问题再调超参”确实不同。这个区分一旦点破就很显然，但此前没人把它当成核心。整篇论文第 2 章的合法性建立在这一点上，而证据就在 Reddi 原文的 Appendix B Eq. (7) 里（“依赖于 $\beta_1$ 和 $\beta_2$ 的常数 $n$”）。这是把已有文献读透之后才拿得到的杠杆。

**P2 · 相变的二维相图是一个好的呈现方式。** 它把“Adam 是否安全”这个二元问题，换成了“你在 $(\beta_1,\beta_2)$ 平面上站在哪里”的连续问题。Fig 2.1 (a) 与 (b) 并排放，两种设定的对比一目了然。相图本身也是可操作的：给出边界形状后，实践者能直接查自己在哪里。

**P3 · 挑战 Collobert 2004 的 CE loss 归因是有价值的证伪。** 近块对角 Hessian 自 2004 年起就被归因于 CE loss。论文指出真实来源是大矩阵变量的连续乘法，并用 Fig 3.5 的计算图语言给出了可预测的替代解释。证伪一个流传二十年的归因，比再添一个观察更有分量。

**P4 · Adam-mini 的逻辑链闭合。** 划分原则直接读自 Fig 3.4 的 Hessian 结构（Q/K 按 head，其余按行），不是事后合理化。开销上天然兼容分布式（head 与行不跨 GPU 分片，计算 $v_{\mathrm{mean}}$ 无通信开销），这是“结构对齐”带来的工程红利，不是额外妥协。

**P5 · 对 Muon 的块对角解读是漂亮的统一。** 把 (3.12) 写成展平向量形式后，Muon 就是块对角预条件的 GD，一个块对应 $W$ 的一行。这个解读让 Muon 的成功不再神秘：它与 Hessian 块结构对齐。同时它给出了两个可检验的推论：Muon 不适合 embedding 与输出层（跨 token 异质性处理不了），应该做 head-wise Muon。两个推论都被后续工作采纳。

**P6 · 技术工具的独立价值。** 定理 2.2 的证明用到的预条件子集中性工具（把 $1/\sqrt{v_k}$ 的动态映射到 i.i.d. Bernoulli 代理上），以及 3.1 节的 Lindeberg 解耦四步，作者都明确说“可能具有独立的研究价值”。这类工具性贡献在优化理论里往往比单篇结论更长寿。

---

### 主要问题

**M1 · 定理 2.2 的 $\beta_2$ 阈值在实用 $n$ 下近乎空洞。**【MAJOR】

阈值 $\gamma_1(n) = 1 - O\left(\frac{1-\beta_1^n}{n^5}\right)$。取 $\beta_1 = 0.9$、$n = 1000$：$\beta_1^n \approx 10^{-46}$，所以 $1-\beta_1^n \approx 1$，$1/n^5 = 10^{-15}$，$\gamma_1 \approx 1 - O(10^{-15})$。这要求 $\beta_2$ 几乎等于 1，而 $\beta_2 = 1$ 时 Adam 本身不适定（论文自己指出：$\beta_2=1$ 且 $v_0=0$ 时 $v_k$ 恒为 0）。

后果是：定理 2.2 作为“安全保证”，对实践中的 $(0.9, 0.95)$ 或 $(0.9, 0.999)$ 配置不提供任何覆盖。论文的实际指导（“小 batch 调大 $\beta_2$”）落在 $O(\cdot)$ 的方向性上，数值本身给不出可用结论。

作者自己声明“不声称该 $\beta_2$ 阈值是紧的”，这是诚实的。但论文摘要里“with properly chosen, batch-size-dependent hyperparameters, Adam converges”这句话，读者很容易理解成“论文给出了一个可用的安全阈值”，实际没有。

建议：给出紧的阈值，或者给出“阈值紧到何种程度”的数值证据。至少应该给一张小 $n$（$n \le 100$）下理论边界与实测边界的对照图，让读者知道这个界离实际有多远。

**M2 · 定理 3.2 的 $\beta_2 = 1$ 让结论与真实 Adam 脱节。**【MAJOR】

$\beta_2 = 1$ 意味着 $v$ 恒等于 $v_0$（初始梯度），预条件子在整场训练中冻结。真实 Adam 用 $\beta_2 = 0.95$ 或 $0.999$，$v$ 持续更新，$m$ 也持续更新（定理还取了 $\beta_1 = 0$）。

作者自己承认任何 $\beta_2 < 1$ 都会在二次目标上导致不收敛并出现极限环，所以 $\beta_2 = 1$ 对分析常数步长收敛率是必要的。这个限制本身合理，但结论的表述容易越界。“Adam 的复杂度现在与'全局'条件数 $\kappa$ 无关”这句话，按字面读是对真实 Adam 的陈述，按证明读是对“固定对角预条件子”的陈述。

建议：把定理 3.2 明确标注为“固定对角预条件子 vs GD”，并说明它支撑的是“块异质性使对角预条件有利”这个机制，而不是真实 Adam 的收敛率。在 3.2 节讨论“Adam 快 5 倍”的地方加一句适用条件。

**M3 · 反例 (2.6) 依赖 $D_1 \ge 2n^2$，真实深度学习问题的 $D_1$ 未知。**【MAJOR】

定理 2.3 的问题类要求 $D_1 \ge 2n^2$。有界方差条件对应 $D_1 = n$。作者指出 $D_1 \in (n, 2n^2)$ 之间是否存在反例是开放问题。

这留下一个缺口：真实 NN 训练中 $D_1$ 落在哪里？$D_1$ 可以在训练过程中直接统计（比较 $\sum_i\|\nabla\ell_i\|^2$ 与 $\|\nabla\ell\|^2$），成本不高。如果实测 $D_1$ 接近 $n$，发散区在实践中就不存在，相变的“危险侧”只是理论构造；如果实测 $D_1$ 远大于 $n$，发散风险就是真实的，备注 2、3 的调参准则才有了坚实基础。

建议：实测一到两个真实训练任务（哪怕是小模型）上的 $D_1$ 随训练步数和批大小的变化曲线。这个数字直接决定第 2 章的实践相关性。

**M4 · 缺少“随机分块”消融。**【MAJOR】

Adam-mini 的核心卖点是“按 Hessian 结构划分参数”。应有的对照是：相同块数、相同块大小，但随机划分（或按参数连续区间划分）。如果性能一样好，说明收益来自“学习率数量减少”这个正则化效应，Hessian 结构只是包装。

【推断】24 页摘要版里没看到这个消融。它在 ICLR 2025 完整版里可能存在，但摘要版是这篇论文的正式参赛稿，核心论证的完整性应当自洽。

建议：在摘要版补一句话说明这个消融做过没有、结果如何。这是一行代码就能改的对照实验，缺失它让 Adam-mini 的因果解释留了个口子。

---

### 次要问题

**m1 · 定理 3.1 的数据假设与真实数据差距大。**【MINOR】

假设输入数据矩阵 $X$ 的每个元素 i.i.d. 服从 $N(0,1)$。真实数据（token embedding、图像像素）严重非高斯、相关、重尾。结论 $O(1/C)$、$O(1/C^2)$ 依赖这个假设。论文自己声明“我们并不处理一般的相依随机矩阵问题；我们只解决了其中一个特定情形”，这是诚实的。可以补一个真实数据上的数值验证（哪怕是 CIFAR 像素），成本不高。

**m2 · “为什么 Adam 在 CNN 上没有优势”仍是开放问题。**【MINOR】

论文给出了两个候选解释（同质的谱、稠密的 Hessian），并说验证代价过高所以没做。这是诚实的，但它也是“解释 Adam-SGD gap”这个核心目标的一个缺口：论文解释了 Transformer 上的差距，没解释 CNN 上的差距。Fig 3.7 的 JS 距离只说明 CNN 块谱更同质，没验证 CNN 是否真有近块对角 Hessian。

**m3 · 几处疑似排印疏漏（译文中已标出）。**【MINOR】

- 式 (4.2) 最后一个等号右侧缺 $W_k - \eta_k$
- Algorithm 4.1 第 5 行右端写作 $v$ 而非 $v_{\mathrm{mean}}$
- 3.1 节 Step 2 中 $H_{ii}(t)$ 的求和项写作 $x_n x_n^\top$ 而非 $x_n(t)x_n(t)^\top$
- 3.1 节 Step 4 写作 $\tilde H_{ii} = X\tilde\Lambda X^\top$ 而非 $\tilde X\tilde\Lambda\tilde X^\top$
- 3.2 节 “adjacent intra-layer” 疑为 “adjacent inter-layer”
- 原文 L352 “di-convergence” 疑为 “divergence–convergence”

这些都不影响理解，建议在正式版修正。

**m4 · 计算图语言没有被系统使用。**【MINOR】

论文说 Fig 3.5 说明 Hessian 结构可以通过计算图连通性预测（“任意两条 link 之间是否存在连通路径”），并把它列为 future directions 的第二条。但如果这个语言真的这么强，应该能用它预测一个还没测过的架构（比如 MoE）的 Hessian 结构，作为验证。现在它只是解释已有观察的工具，没有被当作预测工具检验过。

**m5 · Fig 3.2 的横轴标签有歧义。**【MINOR】

Fig 3.2 (b) 横轴标签在渲染分辨率下无法确认是 “Condition Number” 还是 “Condition Number $\kappa$”，抽取文本为 `Condition Number (H_b)`。建议在正式版统一。

---

### 这篇论文的位置

放在优化器理论的谱系里看，这篇论文做的是一件少有人做的事：它不去改进算法，而是去刻画已有算法的行为边界。

Reddi et al. 2018 之后的五年里，Adam 的理论文献几乎都在造变体（AMSGrad、AdaBound、AdaBelief、AdamW 的各种修正）。这类工作的问题是：改出来的算法工业界不用。这篇论文反过来问“原版 Adam 到底安不安全”，得到的答案是“取决于你站在相图的哪里”，然后给出一张可查的相图。这是理论工作里少见的、能直接被实践者使用的产出形式。

Hessian 结构的分析则接上了另一条线。Sagun et al. 2017、Papyan 2018 等工作报告过深度网络 Hessian 的特征值分布特征，但都是经验观察加粗略解释。这篇论文把“近块对角”从观察变成了可证明的结论，并且推翻了流传二十年的归因（CE loss → 矩阵连乘）。这个证伪本身就有分量。

最值得学习的是论证的组织方式：每一步都用上一步的结论作为必要条件。相变需要量词顺序的观察，Adam-SGD gap 需要相变之外的另一条线，Hessian 理论需要 gap 提出的结构问题，Adam-mini 需要 Hessian 结构的块划分。读者跟着走一遍，会觉得每个结论都“不得不这样”，而不是“恰好这样”。

最大的隐患也在这里：链条越长，最弱的一环越决定整体强度。目前最弱的一环是 M1（阈值空洞）和 M3（$D_1$ 的实测缺失），两者都发生在第 2 章。如果第 2 章的“安全保证”被读者理解成比实际更强的结论，整篇论文的可信度会被连带打折。把这两个数值补上（一个紧的阈值、一条真实任务的 $D_1$ 曲线），论文会结实很多。

---

### 交付说明

- 译文：第 1–5 章 + 主要参考文献 + 致谢 + 完整 References 列表，逐段对应原文，未做删节
- 论文原图：17 张全部裁剪并内嵌（Fig 1.1、2.1–2.6、3.1–3.8、4.1、4.2），逐张人工核对无截断
- 深度解读：12 环节框架
- Review：按 CRITICAL / MAJOR / MINOR 分级
- 公式：KaTeX 构建期渲染，字体与图片全部 base64 内联，双击即可离线打开

**来源**
- [On the Convergence of Adam and Beyond (Reddi et al., ICLR 2018)](https://arxiv.org/abs/1904.09237)
- [Adam-mini: Use Fewer Learning Rates To Gain More (ICLR 2025)](https://arxiv.org/abs/2406.16793)
- [Adam-mini 官方实现 (GitHub)](https://github.com/zyushun/Adam-mini)
- [Muon: An optimizer for hidden layers in neural networks (Keller Jordan)](https://kellerjordan.github.io/posts/muon/)
- [NorMuon: Making Muon more efficient and scalable](https://arxiv.org/pdf/2510.05491)


---

## 附录 · 术语对照（全文统一）

| English | 本文译法 |
| --- | --- |
| preconditioner | 预条件子 |
| block-diagonal | 块对角 |
| block heterogeneity | 块异质性 |
| block-circulant | 块循环 |
| batch size | 批大小（batch size） |
| mini-batch | mini-batch |
| momentum | 动量 |
| critical point | 临界点 |
| affine variance condition | 仿射方差条件 |
| bounded variance condition | 有界方差条件 |
| Lipschitz smoothness | Lipschitz 光滑 |
| random matrix theory | 随机矩阵理论 |
| decoupling | 解耦 |
| asymptotic independence | 渐近独立性 |
| computation graph | 计算图 |
| memory footprint | 显存占用 |
| scaling law | 缩放律 |
| optimality gap | 最优性间隙 |
| limit cycle | 极限环 |
| row-wise normalization | 逐行归一化 |
| concentration | 集中性 |
| Stieltjes transform | Stieltjes 变换 |
| dual cone | 对偶锥 |
| potential function | 势函数 |
