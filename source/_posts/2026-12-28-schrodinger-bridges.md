---
title: "薛定谔桥基础：从最优传输到生成式建模"
date: 2026-12-28 10:00:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模", "扩散模型", "随机最优控制"]
mathjax: true
---
<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

Foundations of Schrödinger Bridges for Generative Modeling（arXiv 2603.18992）。

Sophia Tang，University of Pennsylvania。2026 年 3 月 19 日。220 页。

## 论文信息与核心数字

**一句话**：把生成式建模放回它的共同原点：在给定两个边缘分布的前提下，在所有随机路径测度里，找相对某个参考过程「熵偏离最小」的那一条随机过程。扩散模型、score-based 建模、flow matching、随机最优控制，都是同一个 Schrödinger bridge 变分问题的不同写法。

**体量**：9 章（8 章正文 + 结论），24 幅图，编号公式从 (1.1) 一路排到 (8.17)。

**定位**：这不是算法综述。作者在 Preface 里说，这本书要提供一套「从第一性原理构造 Schrödinger bridge 的工具箱」：从最优传输、随机过程、信息论的基本概念出发，把静态、动态、最优控制、构造方法一直搭到生成建模与离散状态空间。Preface 声称不要求随机微积分、Schrödinger bridge 或生成建模的前置知识；读完会发现，2.3–2.5 节的 Itô 过程、Girsanov 定理还是需要一点概率论底子。

**贯穿全书的唯一原则**（Preface 原话）：最优的随机桥，就是在满足边缘约束的前提下，相对参考过程做最小熵偏离的那一条。

**一段可背下来的结构**：第 1 章静态（耦合）→ 第 2 章动态（路径测度）→ 第 3 章最优控制 → 第 4 章六种构造 → 第 5 章六种变体 → 第 6 章生成建模 → 第 7 章离散状态空间 → 第 8 章应用。

## 全书地图

| 章 | 标题 | 页 | 一句话 |
| --- | --- | --- | --- |
| 1 | The Static Schrödinger Bridge Problem | 11–27 | 从 Monge–Kantorovich 最优传输出发，把 static SB 写成「对参考耦合的 KL projection」，给出 Schrödinger potentials 与 Sinkhorn |
| 2 | The Dynamic Schrödinger Bridge Problem | 28–61 | 把静态耦合提升到随机路径测度空间：Itô 工具链、Girsanov 把 KL 写成 drift 差、Hopf–Cole 把 HJB–FP 系统线性化 |
| 3 | Schrödinger Bridge Problem as Optimal Control | 62–81 | 换到随机最优控制（SOC）视角：Bellman → HJB → Hopf–Cole → FBSDE，SB 的终端代价写成 log-ratio |
| 4 | Building Schrödinger Bridges | 82–117 | 六种构造殊途同归：都是「对参考动力学做最小熵修正的 Markov control drift」 |
| 5 | Variations of the Schrödinger Bridge Problem | 118–151 | 六个变体：Gaussian、generalized、multi-marginal、unbalanced、branched、fractional |
| 6 | Generative Modeling with Schrödinger Bridges | 152–179 | score-based 生成模型是 SB 的特例；FBSDE 似然训练、DSBM、simulation-free 匹配、adjoint matching |
| 7 | From Continuous to Discrete State Space | 180–207 | 用 CTMC 取代 SDE，给出离散 SB 与离散 DSBM |
| 8 | Applications of Generative Modeling with Schrödinger Bridges | 208–214 | data translation、single-cell 动力学、Boltzmann 采样 |
| 9 | Conclusion | 215 | 统一视角：生成式建模就是路径测度空间上的概率输运 |

**逐章全文翻译**（每章一篇）：[前言与记号](/2026/12/29/sb-ch0-preface-notation/) · [第 1 章](/2026/12/29/sb-ch1-static-schrodinger-bridge/) · [第 2 章](/2026/12/29/sb-ch2-dynamic-schrodinger-bridge/) · [第 3 章](/2026/12/29/sb-ch3-optimal-control/) · [第 4 章](/2026/12/29/sb-ch4-building-schrodinger-bridges/) · [第 5 章](/2026/12/29/sb-ch5-variations/) · [第 6 章](/2026/12/29/sb-ch6-generative-modeling/) · [第 7 章](/2026/12/29/sb-ch7-discrete-state-space/) · [第 8 章](/2026/12/29/sb-ch8-applications/) · [第 9 章](/2026/12/29/sb-ch9-conclusion/)

## 第 1 章 静态薛定谔桥问题

第 1 章从经典的最优质量传输（optimal mass transport，OMT）讲起。Monge 的表述是找一个确定性的传输映射 @@MI4d203a205c6d61746863616c7b587d205c746f205c6d61746863616c7b597d@@，把 @@MI5c70695f30@@ 推成 @@MI5c70695f54@@，并使传输代价最小。问题在于这个映射可能根本不存在：当 @@MI5c70695f30@@ 是一个 Dirac delta、而 @@MI5c70695f54@@ 是几个带分数质量的 Dirac delta 时，质量必须被「劈开」才能到达多个目标，此时确定性映射空间是空的。Kantorovich 的补救是在耦合空间 @@MI5c5069285c70695f302c205c70695f5429@@ 上做优化，因为耦合空间总含乘积测度 @@MI5c70695f30205c6f74696d6573205c70695f54@@，不会空。代价是耦合问题的解是线性规划解：稀疏，可能不唯一，每个 @@MI78@@ 的质量集中在少数几个端点上。

引入熵正则化，就是为了拿到一个「平滑铺开」的随机耦合。

**熵与 KL。** 全书的度量工具是相对熵（Kullback–Leibler divergence）：给定两个概率测度 @@MI702c2071@@，@@MI5c6d617468726d7b4b4c7d28705c7c7129203a3d205c6d61746862627b457d5f705b5c6c6f67205c667261637b64707d7b64717d5d@@，当 @@MI71205c6c6c2070@@ 不成立时为无穷。作者强调两点：一是 KL 不对称，@@MI5c6d617468726d7b4b4c7d28705c7c7129@@ 衡量的是「用 @@MI71@@ 去建模 @@MI70@@ 生成的数据时要多付多少不匹配」；二是 KL 链式法则：联合测度的 KL 可以拆成边缘 KL 加条件 KL 的期望。再配上数据处理不等式（过同一个 Markov 核，KL 只降不升），这就是后面所有「投影」论证的发动机。

**entropic optimal transport。** EOT 在 OMT 的目标上加一项 @@MI5c616c7068615c2c5c6d617468726d7b4b4c7d285c70695f7b302c547d5c7c7129@@，其中 @@MI71@@ 是乘积空间上的参考耦合。关键一招是「指数倾斜」：把参考测度乘上 @@MI655e7b2d632f5c616c7068617d@@（再除归一化常数），代价项就被吸收进了 KL。于是 EOT 等价于在边缘约束集合 @@MI5c5069285c70695f302c205c70695f5429@@ 上、对倾斜后的参考耦合 @@MI5c74696c64652071@@ 做一次 KL projection：

<div class="math-block">
$$
\inf_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)}\left\{\int c\,d\pi_{0,T} + \alpha\,\mathrm{KL}(\pi_{0,T}\|q)\right\}
\ \longleftrightarrow\
\inf_{\pi_{0,T}\in\Pi(\pi_0,\pi_T)} \mathrm{KL}(\pi_{0,T}\|\tilde q),
\qquad \tilde q \propto e^{-c/\alpha}\,(\pi_0\otimes\pi_T)
$$
</div>

（两边差一个只依赖 @@MI5c616c706861@@ 的常数。）书里给了三条熵正则的动机：其一，stochastic coupling，解不再是集中在少数点上的确定性映射，而是随机耦合；其二，严格凸性带来唯一性，解不再依赖初始化；其三，它是 OMT 的推广，@@MI5c616c706861205c746f2030@@ 回到 OMT，@@MI5c616c706861205c746f205c696e667479@@ 解就是参考耦合 @@MI71@@。

**static Schrödinger bridge。** 把参考耦合取成 @@MI6471203d20655e7b2d637d2064285c70695f305c6f74696d65735c70695f5429@@ 的形状，EOT 就原样变成了 static SB 问题：在 @@MI5c5069285c70695f302c205c70695f5429@@ 里找与 @@MI71@@ 的 KL 最小的耦合。它的解有非常干净的乘性结构。引入两个标量函数 @@MI5c766172706869287829@@、@@MI5c6861745c766172706869287929@@（Schrödinger potentials），它们满足 Schrödinger 系统

<div class="math-block">
$$
\varphi(x) = -\log \int_Y e^{\hat\varphi(y)-c(x,y)}\,\pi_T(dy),
\qquad
\hat\varphi(y) = -\log \int_X e^{\varphi(x)-c(x,y)}\,\pi_0(dx)
$$
</div>

最优耦合则是参考测度的一次重加权：

<div class="math-block">
$$
d\pi^\star_{0,T}(dx,dy) = e^{\varphi(x)+\hat\varphi(y)-c(x,y)}\,d(\pi_0\otimes\pi_T)
$$
</div>

potentials 在相差一个加性常数的意义下唯一。之后的 Theorem 1.10 给出对偶表述（弱对偶来自 Fenchel 不等式，强对偶由 potentials 达到）：把在高维乘积空间上优化一个耦合的问题，降维成优化两个标量函数的问题。

**Sinkhorn。** static SB 的经典解法是 Sinkhorn 算法（在统计里也叫 Iterative Proportional Fitting）：固定 @@MI5c6861745c766172706869@@ 解 @@MI5c766172706869@@、固定 @@MI5c766172706869@@ 解 @@MI5c6861745c766172706869@@，交替迭代。用优化的语言说，这是对偶目标上的坐标上升。书里给出了它的收敛性：每一步迭代，与最优耦合的 KL 单调下降（Proposition 1.12）；边缘的 KL 趋于 0（Corollary 1.13）；在代价函数 @@MI63@@ 有下界、并满足指数可积条件（存在 @@MI723e31@@ 使 @@MI5c696e7420655e7b7220637d5c2c64285c70695f305c6f74696d65735c70695f5429203c205c696e667479@@）时，potentials 本身也强收敛。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_1.webp" alt="图 1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 1</span>相对熵（KL divergence）示意。左：两个一维概率分布 @@MI70@@、@@MI71@@；右：@@MI705c6c6f675c667261637b64707d7b64717d@@ 的带符号贡献，积分后得到 @@MI5c6d617468726d7b4b4c7d28705c7c7129@@</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_2.webp" alt="图 2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 2</span>Sinkhorn 算法示意。交替更新对偶 potentials @@MI5c7661727068695f6e@@、@@MI5c6861745c7661727068695f6e@@，每一步强制一个边缘约束，序列收敛到给出唯一 static Schrödinger bridge 耦合的 potentials</figcaption>
</figure>

## 第 2 章 动态薛定谔桥问题

第 1 章的耦合只说明「质量怎么配对」；要谈「一个随机系统如何从 @@MI5c70695f30@@ 演化到 @@MI5c70695f54@@」，就得把问题从耦合提升到随机路径测度量（path measures）。

**从动态 OT 说起。** Benamou–Brenier 把静态 OT 改写成一条连续的流：找一个速度场 @@MI765f74287829@@，让密度 @@MI705f74@@ 满足连续性方程，并使动能最小：

<div class="math-block">
$$
\inf_{p_t, v_t}\ \int_0^T\int \|v_t(x)\|^2\,p_t(x)\,dx\,dt
\quad \text{s.t.}\quad \partial_t p_t + \nabla\cdot(p_t v_t)=0
$$
</div>

这条流是「直线、确定」的：粒子沿直线走，没有随机性。现实系统不走直线，会走随机路径、穿过非线性流形。于是把确定性换成一类参考随机过程 @@MI51@@（由漂移 @@MI66@@ 与扩散系数 @@MI5c7369676d615f74@@ 定义的 SDE），把「动能」换成「相对 @@MI51@@ 的相对熵」：

<div class="math-block">
$$
\inf_{P\,:\,p_0=\pi_0,\ p_T=\pi_T} \mathrm{KL}(P\|Q)
$$
</div>

这就是 dynamic Schrödinger bridge（Definition 2.2）。它和动态 OT 的关系，就是「熵正则化」四个字：噪声 @@MI5c7369676d615f74205c746f2030@@ 时回到经典动态 OT；噪声为正时，若参考过程是 Brownian 运动一类，最优路径测度保持 Markov 结构，可以写成参考过程的时间依赖 drift correction。

**随机分析工具链。** 这一章的中段把后面要用的随机分析从头搭了一遍：filtration、adapted process、Brownian motion、Itô 过程与受控 Itô 过程（@@MI64585f74203d20286628585f742c74292b5c7369676d615f74207528585f742c7429295c2c6474202b205c7369676d615f745c2c64425f74@@）、Itô 公式、无穷小生成元、鞅、Fokker–Planck 方程（前向传播密度）与 Feynman–Kac 方程（反向传播函数）。作者反复强调一句话：FP 把概率质量向前传，Feynman–Kac 把 value function / potential 向后传，这个「前向–反向」的结构是 SB 理论的核心。

**Girsanov 与路径空间 KL。** Girsanov 定理说的是「改 drift 如何改路径测度」。书里先在离散时间把两个过程的联合密度相除、逐项抵消，再取时间步长极限，得到 Radon–Nikodym 导数的指数形式。有了它，两个受控路径测度之间的 KL 可以写成一条极简洁的式子：

<div class="math-block">
$$
\mathrm{KL}(P^{\tilde u}\|P^{u}) = \frac{1}{2}\,\mathbb{E}\!\left[\int_0^T \|\tilde u_t - u_t\|^2\,dt\right]
$$
</div>

换句话说，「最小化路径测度间的 KL」等价于「在采样路径上最小化 drift 差的平方的期望」。这就是 SB 里所有二次控制代价的来源。

**最优性条件与 Hopf–Cole。** 在受控路径测度族里最小化 KL，用 Lagrange 乘子 @@MI5c7073695f74@@ 处理两个边缘约束，得到一对耦合的非线性 PDE（HJB–FP 系统）：

<div class="math-block">
$$
\begin{cases}
\partial_t\psi_t+\dfrac{\sigma_t^2}{2}\|\nabla\psi_t\|^2+\langle\nabla\psi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\psi_t\\[6pt]
\partial_t p^\star_t+\nabla\cdot\big(p^\star_t(f+\sigma_t^2\nabla\psi_t)\big)=\dfrac{\sigma_t^2}{2}\Delta p^\star_t
\end{cases}
\qquad
u^\star = \sigma_t\nabla\psi_t
$$
</div>

系统中 @@MI5c667261637b5c7369676d615f745e327d7b327d5c7c5c6e61626c615c7073695c7c5e32@@ 是唯一的非线性项。Hopf–Cole 变换就是做变量替换 @@MI5c7073695f74203d205c6c6f675c7661727068695f74@@、@@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@，把非线性系统变成一对线性 PDE：

<div class="math-block">
$$
\begin{cases}
\partial_t\varphi_t+\langle\nabla\varphi_t,f\rangle=-\dfrac{\sigma_t^2}{2}\Delta\varphi_t\\[6pt]
\partial_t\hat\varphi_t+\nabla\cdot(\hat\varphi_t f)=\dfrac{\sigma_t^2}{2}\Delta\hat\varphi_t
\end{cases}
\qquad
u^\star(x,t) = \sigma_t\nabla\log\varphi_t(x)
$$
</div>

@@MI285c7661727068695f742c5c6861745c7661727068695f7429@@ 就是动态的 Schrödinger potentials；@@MI705e5c737461725f74203d205c7661727068695f745c6861745c7661727068695f74@@ 是静态乘性分解的动态类比。Corollary 2.25 进一步用参考过程 @@MI51@@ 的转移密度把两个势写成前向 / 反向的线性积分算子。

**SB 是熵正则化的动态 OT。** 最后（2.9 节）通过重参数化把受控 FP 方程改写成连续性方程，SB 的目标分解成三项：kinetic energy、Fisher information、以及交叉项。@@MI5c7369676d615f745c746f2030@@ 时后两项消失，回到经典动态 OT。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_3.webp" alt="图 3" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 3</span>静态与动态最优传输的对比。静态形式直接最小化端点间的二次代价；动态（Benamou–Brenier）形式找随时间变化的速度场，在连续把质量从 @@MI5c70695f30@@ 送到 @@MI5c70695f54@@ 的同时最小化动能</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_4.webp" alt="图 4" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 4</span>Brownian motion 与受控 Itô 过程。左：纯 Brownian motion；右：加了控制漂移 @@MI7528782c7429@@ 的受控过程，把轨迹拉向目标终点</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_5.webp" alt="图 5" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 5</span>用 Radon–Nikodym 导数做测度变换。同一批参考轨迹按 @@MI64505e752f6451@@ 重新加权：与控制一致的路径似然升高，相反的路径似然降低</figcaption>
</figure>

## 第 3 章 薛定谔桥问题的随机最优控制视角

第 2 章说「找与参考过程 KL 最小的路径测度」，第 3 章换成一种决策论的说法：从 @@MI5c70695f30@@ 采样一个粒子，优化它的路径，使它以最小代价到达目标分布、同时尽量贴近参考 SDE。这是 stochastic optimal control（SOC）。

SOC 的目标是最小化

<div class="math-block">
$$
\inf_u\ \mathbb{E}_{X^u}\!\left[\int_0^T \frac{1}{2}\|u(X^u_t,t)\|^2\,dt + \Phi(X^u_T)\right]
$$
</div>

配合 Bellman 最优性原理，引入 value function @@MI565f74287829@@，它满足 Hamilton–Jacobi–Bellman（HJB）方程；再做一次 Hopf–Cole 变换（@@MI565f74203d202d5c6c6f675c7661727068695f74@@），非线性 HJB 变成一条线性 PDE。与第 2 章 SB 的 Hopf–Cole 比起来，SOC 只有一条线性 PDE，因为 SOC 只有一个终端约束 @@MI565f54203d205c506869@@，而 dynamic SB 有 @@MI705f303d5c70695f30@@ 与 @@MI705f543d5c70695f54@@ 两个。

**Box 3.1：memoryless reference process。** 经典 SOC 的闭式解里有一个初始 value function @@MI565f3028585f3029@@，它不可算。作者给了一个「memoryless reference process」的条件（@@MI5128585f302c585f54293d715f3028585f3029715f5428585f5429@@），在此条件下 @@MI565f30@@ 只变成一个常数归一化因子；代价是参考动力学被限制在很窄的一类（线性 drift 加零均值高斯初始，或者 Brownian 加 Dirac 初始）。

**SB-SOC：把 SB 写成 SOC。** 关键一步是把 value function 与 Schrödinger 势对上：@@MI565f74203d202d5c6c6f675c7661727068695f74@@，于是 terminal cost 变成 @@MI5c6c6f67285c6861745c7661727068695f542f5c70695f5429@@ 这个 log-ratio：

<div class="math-block">
$$
\inf_u\ \mathbb{E}_{X^u}\!\left[\int_0^T \frac{1}{2}\|u(X^u_t,t)\|^2\,dt + \log\frac{\hat\varphi_T(X^u_T)}{\pi_T(X^u_T)}\right]
$$
</div>

这样写的 SB-SOC 不需要 memoryless reference process，也不再有 @@MI565f30@@ 的麻烦；在最优控制下，induced 的 @@MI505e5c73746172@@ 自动满足终端边缘 @@MI705e5c737461725f543d5c70695f54@@。最优路径密度恢复成 @@MI705e5c737461725f74203d205c7661727068695f745c6861745c7661727068695f74@@。

**求解 SOC 的目标函数。** 3.3 节给了三类目标：relative-entropy loss @@MI5c6d61746863616c7b4c7d5f7b52457d3d5c6d617468726d7b4b4c7d28505e755c7c505e5c7374617229@@、它的 REINFORCE 变体 @@MI5c6d61746863616c7b4c7d5f7b524552467d@@（不是真正的 loss，只是无偏梯度估计器）、以及 cross-entropy loss @@MI5c6d61746863616c7b4c7d5f7b43457d3d5c6d617468726d7b4b4c7d28505e5c737461725c7c505e7529@@。后者是 off-policy 的、对 @@MI505e75@@ 凸，通常取 @@MI763d5c6f70657261746f726e616d657b73746f70677261647d287529@@，实践上更稳定。作者还讨论了 variance / log-variance 目标：它们度量 importance weight 的方差，仅在 @@MI505e753d505e5c73746172@@ 时为零。

## 第 4 章 构造薛定谔桥

第 3 章讲了 SB 的变分刻画，没回答怎么构造。第 4 章给了五种（加 stochastic interpolant 共六种）互补的构造机制。

**4.1 条件桥的混合。** 把 dynamic SB 的最优路径测度写成一个两步抽样：先从最优端点耦合 @@MI5c70695e5c737461725f7b302c547d@@ 采一对端点 @@MI28785f302c785f5429@@，再在参考过程 @@MI51@@ 下、以这两个端点为条件采一条桥（Brownian bridge 一类）。推广到一般的参考过程，这就是 Föllmer（2006）结果的推广；它还给出一个可操作的两阶段流程：先估最优静态耦合，再学条件控制律 @@MI7528585f742c745c6d696420785f302c785f5429@@。

**4.2 时间反演。** 这一步给出了 score-based diffusion 与 SB 的接口。对一个前向 SDE，其时间反演过程 @@MI5c74696c646520585f73203a3d20585f7b542d737d@@ 满足

<div class="math-block">
$$
d\tilde X_s = \big[-f(\tilde X_s,T-s)+\sigma_{T-s}^2\nabla\log p(\tilde X_s,T-s)\big]\,ds + \sigma_{T-s}\,d\tilde B_s
$$
</div>

反向漂移等于 @@MI2d66@@ 加上一个与 score 成正比的修正项。取零漂移的 variance-exploding SDE，就得到 denoising diffusion 的模板；书里也显式推出了 Brownian bridge 的反向 SDE。核心结论：反向不是把轨迹的时间坐标倒过来那么简单，必须在反向时间上重新找一个能复现同一组边缘密度的漂移。

**4.3 前向–后向 SDE。** 时间反演假设前向 SDE 的漂移已知；SB 里最优前向漂移本身未知。把 Hopf–Cole 之后的线性 PDE 系统改写成一对耦合的前向–后向 SDE：前向 SDE 生成轨道 @@MI585f74@@，后向 SDE 驱动 @@MI595f743d5c6c6f675c7661727068695f7428585f7429@@、@@MI5c68617420595f743d5c6c6f675c6861745c7661727068695f7428585f7429@@ 以及梯度型辅助过程 @@MI5a5f743d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f7428585f7429@@、@@MI5c686174205a5f743d5c7369676d615f745c6e61626c615c6c6f675c6861745c7661727068695f7428585f7429@@。取 @@MI5a5f745c65717569762030@@ 时，后向系统退回时间反演公式：dynamic SB 是 score-based diffusion 的推广，FBSDE 是时间反演的推广。

**4.4 Doob 的 h-transform。** 用正的时空函数 @@MI6828782c7429@@ 对参考扩散重新加权，转移核乘上 @@MI6828792c5c746175292f6828782c7429@@，对应的 SDE 漂移多加一项 @@MI5c7369676d615f745e325c6e61626c615c6c6f67206828782c7429@@。取 @@MI6828782c7429203d205c6d61746862627b457d5f515b5c7661727068695f5428585f54295c6d696420585f743d785d@@ 时，倾斜后的路径测度正好是 @@MI505e5c73746172@@。

**4.5 Markovian 与 reciprocal 投影。** 一般桥的依赖横跨整条轨迹，难以直接模拟。先投影到 Markov 测度类 @@MI5c6d61746863616c7b4d7d@@（Markovian projection，保全部时间边缘），但它不保留参考桥；于是引入 reciprocal class @@MI5c6d61746863616c7b527d285129@@（与 @@MI51@@ 共享同一条件桥的一族测度），其投影方式是在保留桥结构的前提下调端点分布。SB 就是唯一同时 Markov、在 @@MI5c6d61746863616c7b527d285129@@ 中、且满足边缘约束的测度。交替做这两种投影就是 Iterative Markovian Fitting（IMF）：KL 单调下降（有勾股恒等式），收敛到唯一固定点 @@MI505e5c73746172@@。

**4.6 随机插值（stochastic interpolant）。** @@MI785f74203d204928785f302c785f542c74292b5c67616d6d612874297a@@，其密度满足连续性方程。插值只给「合法的输运」，SB 用「路径空间 KL 最小」把它选出来：把 SB 的密度流写成插值形式，可证明最优的 @@MI495e5c73746172@@ 与 @@MI755e5c73746172@@ 恰好满足 SB 的 HJB–FP 系统。

**Closing Remarks 的总结**：六种构造殊途同归，都是「对参考动力学做最小熵修正的 Markov control drift」，而修正项总是某个对数值势的梯度。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_6.webp" alt="图 6" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 6</span>SDE 的时间反演。前向扩散过程按 Fokker–Planck 方程演化；反向时间的过程要在漂移里加上 score 修正项 @@MI5c6e61626c615c6c6f6720705f7b542d737d287829@@，才能复现同一组边缘密度</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_7.webp" alt="图 7" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 7</span>时间反演与 FBSDE 的对比。上：反转无控前向扩散只需 score 修正；下：一般的 SB 情形，前向以 @@MI5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@ 为控制漂移演化，诱导出的后向 SDE 控制为 @@MI5c7369676d615f745c6e61626c615c6c6f675c6861745c7661727068695f74@@</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_8.webp" alt="图 8" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 8</span>IMF 与 IPF 的对比。IPF 交替投影到两个边缘约束集；IMF 做 Markovian 与 reciprocal 投影，每一步迭代都保持两条边缘约束，逐步收敛到最优桥测度</figcaption>
</figure>

## 第 5 章 薛定谔桥的变体

第 5 章把 dynamic SB 往六个方向推广。每一种都保留同一条核心原则：构造通道，让它对参考过程偏离最小，同时匹配规定的边缘。

**5.1 Gaussian SB。** 当两个边缘都是高斯时，dynamic SB 有闭式解：最优解仍是 Gaussian Markov 过程，中间边缘由有限维的均值 / 协方差 ODE 给出。几何视角把它写成协方差矩阵在 Bures–Wasserstein 流形上的 action minimization（动能项加扩散诱导的势能项）。这是高斯情形下的可解模型，也是后面变体的地基。

**5.2 Generalized SB。** 引入 mean-field interaction：粒子的动力学不仅依赖自身状态，还依赖总体分布 @@MI705f74@@。目标里多一个 interaction cost @@MI4928782c705f7429@@，最优性条件仍是 HJB–FP 耦合系统，只多这一项。作者说这是「保留 dynamic SB 基本结构、只加一个加性项」的修改，所以已有求解框架大多能改造过来。

**5.3 Multi-marginal SB。** 要求在时间轴上的多个中间时刻同时匹配边缘 @@MI5c7b5c70695f7b745f6b7d5c7d5f7b6b3d307d5e4b@@。还可以进入 phase space @@MI28782c7629@@ 定义 Momentum Multi-Marginal SB（二阶 SDE、加速度平方的代价）。扩散项被吸收进漂移后，目标成了「transport cost 加 velocity Fisher information」的形式；零噪声极限是 measure-valued spline。

**5.4 Unbalanced SB。** 允许沿轨迹创生或销毁质量：在连续性方程里加入 growth rate @@MI6728782c7429@@，目标里加入 growth penalty @@MI5c616c7068615c507369286729@@。重参数化之后，目标变成「速度场的二次代价 + Fisher information + growth 相关的熵变项」，数值上更稳定。

**5.5 Branched SB。** 当目标分布是多峰 @@MI5c70695f54203d205c70695f7b542c317d5c6f706c75735c63646f74735c6f706c75735c70695f7b542c4b7d@@ 时，标准 SB 容易 mode collapse。Branched SB 把 branching 看作质量从主支向多条分支的 unbalanced 流动：最优控制 / 生长场是 @@MI4b2b31@@ 个 unbalanced 条件 SOC 问题之和；从全局看，有效漂移是各分支 control 的概率加权平均。

**5.6 Fractional SB。** 把驱动噪声从 Brownian motion 换成 fractional Brownian motion（fBM，Hurst 指数 @@MI48@@，非 Markov）。做法是用 @@MI4b@@ 个 Ornstein–Uhlenbeck 过程的加权和做 Markov 近似（MA-fBM），把状态增广成 @@MI5a5f743d285c74696c646520585f742c595e315f742c5c646f74732c595e4b5f7429@@ 使其 Markov，再用 Doob @@MI68@@-transform 得到 fractional Brownian bridge 的 SDE。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_9.webp" alt="图 9" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 9</span>Gaussian Schrödinger bridge。中间边缘保持高斯时，问题归结为协方差轨迹在 Bures–Wasserstein 流形上的 action minimization：动能项与扩散诱导的势能项之间的平衡</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_10.webp" alt="图 10" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 10</span>Generalized Schrödinger bridge。在 dynamic SB 上加一个依赖演化边缘分布的 mean-field interaction cost @@MI4928782c705f7429@@，得到带 interaction 项的 HJB–FP 系统</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_11.webp" alt="图 11" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 11</span>Multi-marginal Schrödinger bridge。在时间轴上多个中间时刻同时施加边缘约束；最优路径测度在最小化路径空间 KL 的同时匹配这串边缘</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_12.webp" alt="图 12" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 12</span>Unbalanced Schrödinger bridge。端点总质量不同时，除 control 之外还带 growth term @@MI6728782c7429@@，允许沿轨迹创生或移除质量，并在目标中支付 growth penalty @@MI5c507369286729@@</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_13.webp" alt="图 13" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 13</span>Branched Schrödinger bridge。从 @@MI5c70695f30@@ 到多个终端模态的分叉流：主支的概率质量逐步流向次级分支，每条分支有自己的 control 与 growth 动力学</figcaption>
</figure>

## 第 6 章 生成式建模中的薛定谔桥

第 6 章把前面的理论对到现代生成模型上。总纲一句：把生成建模重述为「学习一个受控随机动力学，使它在初末分布之间插值，同时最小化相对参考过程的相对熵」。

**6.1 score-based 生成模型入门。** 前向 SDE 加噪、反向 SDE 去噪，神经网络 @@MI735f5c746865746128782c7429@@ 拟合 score @@MI5c6e61626c615c6c6f675c74696c646520705f74287829@@，用 score matching 训练。作者点出了这条路的硬约束：先验必须是简单分布（通常是标准高斯），前向动力学必须线性、可解析，所以只能处理「简单参考过程 ↔ 数据」的输运。

**6.2 FBSDE 的似然训练。** 把 FBSDE 里的 @@MI5a5f743d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@、@@MI5c686174205a5f743d5c7369676d615f745c6e61626c615c6c6f675c6861745c7661727068695f74@@ 参数化成可训练的 @@MI5a5e5c74686574615f74@@、@@MI5c686174205a5e5c7068695f74@@，写出路径似然的下界。为了不破坏前后向的对称性，用 stop-gradient 加 replay buffer 做对称的交替优化，结构与第 1 章的 Sinkhorn 算法一一对应。

**6.3 Diffusion Schrödinger Bridge Matching（DSBM）。** 把 IMF 的抽象投影换成对 SDE 控制漂移的参数化：前向 Markovian projection 用 @@MI755f5c7468657461@@ 学，反向 Markovian projection 用 @@MI755f5c706869@@ 学，每步后再做 reciprocal projection（按更新后的端点采参考桥）。加了 consistency loss 让前后向 SDE 在平衡点对齐；它的不动点就是唯一的最优 SB。代价是仍要模拟完整随机轨迹。

**6.4 Simulation-free 的 score / flow matching。** [SF]²M 把 score matching 推广到任意先验：以端点对 @@MI28785f302c785f5429@@ 为条件的 conditional 目标，其梯度与 unconditional 目标相同（Proposition 6.3），所以只要从端点对采样就能算。关键是：只有当端点耦合 @@MI5c70695f7b302c547d@@ 取二次代价下的 entropic OT 耦合时，学到的混合 Brownian bridge 才是 SB。整个目标是 simulation-free 的。局限也很明确：要同时拿到源分布与目标分布的显式样本。

**6.5 Adjoint matching。** 针对「只有未归一化密度 / 能量函数、没有目标样本」的场景。adjoint state 是 value function 的梯度；lean adjoint state 丢掉依赖控制 @@MI75@@ 的项，目标更省。把 SB 的 potentials 代进去得到 SB-AM，再与 corrector matching 交替优化，相当于在「满足初边缘的前向 half-bridge」与「满足末边缘的后向 half-bridge」之间交替：像 Sinkhorn，但换成了高效的匹配目标。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_14.webp" alt="图 14" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 14</span>score-based 生成模型。神经网络 @@MI735f5c746865746128782c7429@@ 用 score matching 拟合时变 score，学成后用反向 SDE 迭代去噪</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_15.webp" alt="图 15" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 15</span>前向–后向 Schrödinger potentials 的似然训练。参数化两个势的 log-gradient，通过最大化路径似然联合训练，学到一端分布之间一致的 Schrödinger bridge</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_16.webp" alt="图 16" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 16</span>Diffusion Schrödinger Bridge Matching。前向 Markovian projection 与反向 Markovian projection 交替，每次之后跟一次 reciprocal projection，逐步减小到最优桥的 KL</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_17.webp" alt="图 17" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 17</span>conditional score and flow matching。把轨迹按端点对 @@MI28785f302c785f5429@@ 条件化，联合学习条件控制漂移与条件 score；取 entropic OT 耦合时，学到的动力学就是 Schrödinger bridge</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_18.webp" alt="图 18" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 18</span>Schrödinger Bridge with Adjoint Matching。用 adjoint matching loss 优化前向 half-bridge 的 @@MI7528782c7429@@，用 corrector matching loss 优化反向 half-bridge 的 @@MI5c686174205a5f5428585f5429@@，两者交替</figcaption>
</figure>

## 第 7 章 从连续状态空间到离散状态空间

前六章的状态都是 @@MI5c6d617468626220525e64@@ 上的连续向量。第 7 章把整套理论搬到有限离散状态 @@MI5c6d61746863616c7b587d3d5c7b312c5c646f74732c645c7d@@：SDE 的速度场换成 transition rate matrix（生成元）@@MI515f74@@，连续时间 Markov 链（CTMC）取代扩散过程。

**7.1 CTMC。** 路径空间是 càdlàg 路径（右连续、左极限存在），概率律由时变生成元 @@MI515f74@@ 给出；Kolmogorov 前向 / 后向方程是 Fokker–Planck 与 Feynman–Kac 的离散对应。跳时刻上 @@MI585f7b745e2d7d5c6e657120585f74@@，这是后面 Radon–Nikodym 导数里「逐跳求和项」的来源。

**7.2 离散 SB。** 给参考生成元 @@MI515e305f74@@ 与受控生成元 @@MI515e755f74@@，离散 SB 是在匹配 @@MI705f303d5c70695f30@@、@@MI705f543d5c70695f54@@ 的 CTMC 路径测度里，找与参考 KL 最小者。CTMC 间的 KL 有很直观的分解：初边缘的 KL 加上「跳时刻上生成元矩阵的时间积分 KL」。参考生成元的两种常见选法：uniform generator（离散版的纯 Brownian motion）与 baseline transition generator（把自然动力或预训练模型当先验）。书里给了 CTMC 间的 Radon–Nikodym 导数与 KL 的显式公式。

**7.3–7.4 离散 SOC。** 与连续情形一一镜像：cost-to-go → Bellman → HJB（离散版 Hopf–Cole 是取指数）→ 最优生成元是参考生成元的 Doob h-transform（@@MI683d655e7b2d565f747d@@）→ @@MI705e5c737461725f742878295c70726f70746f20715f74287829655e7b2d565f742878297d@@。离散 SB-SOC 的 terminal cost 同样是一个 log-ratio。三类损失（RE / RERF / CE / log-variance）也照搬过来。

**7.5–7.6 离散的 Markovian / reciprocal 投影与 DDSBM。** 离散投影的构造与第 4.5 节同构；据此得到 Discrete Diffusion Schrödinger Bridge Matching（DDSBM，Kim et al. 2024）：在 Markov 与 reciprocal 测度序列上交替做前向 / 反向 Markovian projection，收敛性同理。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_19.webp" alt="图 19" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 19</span>连续时间 Markov 链的 càdlàg 路径。跳时刻 @@MI745f312c5c646f74732c745f35@@ 之间过程连续演化，跳跃处右连续、左极限存在</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_20.webp" alt="图 20" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 20</span>连续时间 Markov 链（CTMC）。在有限状态空间 @@MI5c7b312c5c646f74732c645c7d@@ 上由转移速率矩阵 @@MI515f74@@ 支配跳跃，概率分布的演化满足 Kolmogorov 前向方程</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_21.webp" alt="图 21" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 21</span>离散 Schrödinger bridge 问题。在匹配边缘 @@MI5c70695f30@@、@@MI5c70695f54@@ 的受控 CTMC 里，找与参考 CTMC 的 KL 最小者；上图为次优受控路径测度下的轨迹，下图为最优 SB 轨迹</figcaption>
</figure>

## 第 8 章 应用

第 8 章挑了三个应用，展示「在结构化分布之间学 entropy-regularized stochastic paths」怎么做具体问题。

**8.1 Data translation。** 目标是把样本从一个未知分布搬到另一个，代表是 image-to-image translation（deblurring、inpainting、image editing）。与「从纯噪声生成」不同：退化图像本身含有目标结构信息，SB 直接从退化图像分布 @@MI5c70695f30@@ 出发，逐步变成干净图像分布 @@MI5c70695f54@@。配对数据下 @@MI5c70695f543d5c64656c74615f78@@，中间时刻的最优密度是高斯（I2SB，Liu et al. 2023b）；@@MI5c626574615f74@@ 足够小时退化为 dynamic OT 解。轨迹因此是「渐进修复」，而不是「从噪声去噪」。

**8.2 单细胞状态动力学。** 单细胞测序是破坏性测量，只能得到离散时刻上的静态快照，底层动力直接观测不到。SB 推断把初始分布输运到后期分布的最可能随机过程。这里三个层级都派上用场：generalized SB 加 mean-field interaction、unbalanced SB 加入 growth（增殖 / 死亡）、branched SB 建模多谱系的命运分化。

**8.3 Boltzmann 分布的采样。** 目标是 @@MI5c70695f542878295c70726f70746f20655e7b2d552878297d@@ 这种只有未归一化能量函数的分布（没有显式样本）。传统 MCMC / SMC 能收敛，但 mixing 慢、容易困在局部极小。SB 的做法：从易采样的先验 @@MI5c70695f30@@ 出发，用 SOC 的框架学一个控制漂移把 @@MI5c70695f30@@ 送到 @@MI5c70695f54@@；terminal constraint 变成 @@MI5c6c6f675c6861745c7661727068695f5428585f54292b5528585f54292b5c6c6f67205a@@。作者给出 SB-AM 与 corrector matching 两个专用目标（Liu et al. 2025）。

<figure class="fig-block">
<img src="/images/sb-bridges/fig_22.webp" alt="图 22" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 22</span>用 Schrödinger bridge 做 image-to-image translation。从 corrupted / partially observed 的图像分布出发，学一个受控随机过程逐步变成干净图像，而不是从纯噪声生成</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_23.webp" alt="图 23" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 23</span>用 Schrödinger bridge 建模细胞动力学。单细胞测序只给离散时刻的静态快照，SB 推断连接初始分布与后期分布的最可能随机过程</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/sb-bridges/fig_24.webp" alt="图 24" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 24</span>用 Schrödinger bridge 采样 Boltzmann 分布。学一个受控随机过程，从易采样先验 @@MI5c70695f30@@ 输运到 @@MI5c70695f545c70726f70746f20655e7b2d557d@@</figcaption>
</figure>

## 第 9 章 结论

全书收束在一句话上：生成式建模可以理解为路径测度空间上的概率输运问题。目标不只是用确定性映射把一个分布变成另一个，而是在给定的参考过程下，找出连接两个分布的「最可能随机过程」。这个视角把 score-based 生成模型、flow matching、随机最优控制这些看似不同的范式，放进了同一个基于路径测度间相对熵的变分原理。

作者最后给了一张望远镜式的清单：scalable bridge solvers、stochastic control formulations、面向应用的算法、离散状态空间的推广。应用侧点名了四类：预测药物扰动对细胞群体的影响、细胞分化建模、分子动力学模拟、高维分子能量景观采样。

## 12 环节深度解读

### 环节 1：这本书要解决什么问题

生成式建模这几年被三套语言割成了三块：扩散模型讲 score 与反向 SDE，flow matching 讲连续性方程与速度场，随机最优控制讲 cost-to-go 与 HJB。它们各自能推出一部分结果，但彼此之间的翻译成本很高。这本书提出一个共同原点：**Schrödinger bridge**，即在给定边缘约束下、相对参考随机过程做最小熵修正的那条路径测度。全书的目的一是把这三套语言重新写成 SB 的同一套推导，二是把「怎么算」这套工具箱从第一性原理搭起来。

### 环节 2：之前被解决了吗？为什么需要一本 guide

SB 的文献并不少：静态理论（熵正则 OT、Sinkhorn）、动态理论（Girsanov、Hopf–Cole）、各种现代变体与生成建模算法都有人做。问题在于分散：作者说，相关文献「仍然是碎片化的」，不同表述之间的关系往往看不清。这本书的定位不是综述所有算法，而是给出一条自洽的推导链，把每一步从零补上（例如 Girsanov 的离散推导、Hopf–Cole 的来源）。

### 环节 3：重建作者的思考路径

只按目录看，也能把这条思路复原出来：

1. **静态**：先把最优传输写成一个「KL projection」，SB 就是「对参考耦合做熵投影」。得乘法解、对偶、Sinkhorn。
2. **动态**：把耦合提升到路径测度，用 Girsanov 把路径 KL 写成 drift 差的平方。
3. **最优性条件**：Lagrange 乘子给出 HJB–FP 系统；Hopf–Cole 把它线性化，解拆成两个势的乘积 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@。
4. **最优控制**：同一个问题可以写成 SOC；@@MI565f743d2d5c6c6f675c7661727068695f74@@，terminal cost 变成 log-ratio，@@MI565f30@@ 的麻烦被吸收。
5. **构造**：六种构造（混合桥 / 时间反演 / FBSDE / Doob h-transform / 投影 / 随机插值）最终都落到「对参考动力学做最小熵修正的 Markov control drift」。
6. **算法**：把前面的理论直接对应到四类生成建模方法（FBSDE 似然、DSBM、[SF]²M、adjoint matching）。
7. **离散**：把 SDE 换成 CTMC，看哪些结论是连续空间专属的。

### 环节 4：方法直觉

- **SB = 最小熵修正**。一句话：在满足边缘的路径测度里，挑离参考过程最近的那条。参考过程可以是 Brownian motion，也可以是 VP / VE SDE，甚至可以是预训练模型的动力学。
- **两个势与它们的乘积**。@@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@，前向势从终端约束出发反向传播，后向势从初始约束出发前向传播；最优控制 @@MI755e5c737461723d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@。
- **Hopf–Cole 是在换变量**。HJB 里唯一非线性项是 @@MI5c7c5c6e61626c615c7073695c7c5e32@@，令 @@MI5c7073693d5c6c6f675c766172706869@@ 就能用 @@MI5c44656c74615c7661727068693d5c766172706869285c7c5c6e61626c615c6c6f675c7661727068695c7c5e322b5c44656c74615c6c6f675c76617270686929@@ 把二次项吸收掉。
- **Doob h-transform 是 tilt**。给参考扩散乘一个正的时空函数，漂移只多加一个 @@MI5c7369676d615f745e325c6e61626c615c6c6f672068@@。
- **两个投影是约束的两面**。Markovian projection 管「Markov 性」，reciprocal projection 管「参考桥结构 + 端点约束」，两者交替（IMF）就成为算法。

### 环节 5：具体方法与完整流程示例

以「从标准高斯到数据分布的 SB」为例，把书中的几条路线并排走一遍：

1. **选参考过程 @@MI51@@**：取零漂移的 variance-exploding SDE，或预训练的 VP SDE。
2. **写目标**：@@MI5c696e665f7b503a5c2c705f303d5c70695f302c5c2c705f543d5c70695f547d5c6d617468726d7b4b4c7d28505c7c5129@@。
3. **解最优性条件**：Lagrange 乘子给 HJB–FP 系统，Hopf–Cole 之后解一对线性 PDE 得 @@MI285c7661727068695f742c5c6861745c7661727068695f7429@@，于是 @@MI755e5c737461723d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@。
4. **构造路径测度**：@@MI505e5c737461723d5c696e7420515f7b5c63646f745c6d696420785f302c785f547d5c70695e5c737461725f7b302c547d2864785f302c64785f5429@@（混合桥），或者用 Doob h-transform 取 @@MI683d5c7661727068695f74@@。
5. **学参数**：如果不知道 @@MI5c70695f54@@ 的密度，就用 SOC 的损失（RE / CE / variance）或 FBSDE 似然、DSBM、[SF]²M、adjoint matching 中的任意一个。
6. **换变体**：多峰目标换 branched SB，质量不守恒换 unbalanced SB，多个中间边缘换 multi-marginal SB，非 Markov 噪声换 fractional SB。

### 环节 6：核心数学推导

书里所有公式都从定义推出来，挑四条最值得回味的：

- **KL 链式法则 → EOT 的 KL projection**。@@MI5c6d617468726d7b4b4c7d285c70695c7c71293d5c6d617468726d7b4b4c7d285c70695c7c5c74696c64652071292b5c746578747be5b8b8e695b07d@@，其中 @@MI5c74696c646520715c70726f70746f20655e7b2d632f5c616c7068617d285c70695f305c6f74696d65735c70695f5429@@；于是带代价的 EOT 就是投影。
- **Girsanov → 路径 KL 的平方形式**。两测度之间的对数似然比只依赖 drift 差；取期望得到 @@MI5c6d617468726d7b4b4c7d28505e7b5c74696c646520757d5c7c505e75293d5c6672616331325c6d61746862627b457d5c696e745c7c5c74696c646520752d755c7c5e32206474@@。
- **Hopf–Cole 的恒等式**。@@MI5c44656c74615c7661727068693d5c766172706869285c7c5c6e61626c615c6c6f675c7661727068695c7c5e322b5c44656c74615c6c6f675c76617270686929@@ 把 @@MI5c7073693d5c6c6f675c766172706869@@ 之后的非线性项消掉。
- **SB-SOC 的 terminal cost**。@@MI565f743d2d5c6c6f675c7661727068695f74@@ 配上 @@MI755e5c737461723d2d5c7369676d615f745c6e61626c6120565f743d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@，终端的 cost 就成了 @@MI5c6c6f67285c6861745c7661727068695f542f5c70695f5429@@——这解释了为什么 SB-SOC 不需要初值函数 @@MI565f30@@。

### 环节 7：这本书的「实验设计」——章节之间的依赖

这不是实验科学论文，没有实验章节；它用「依赖关系」组织：第 1→2 章（静态到动态）是地基；第 3 章（SOC）是与第 2 章平行的另一种读法；第 4 章（构造）是两者的合流；第 5 章（变体）是修改设定；第 6 章（生成建模）把前面的理论落回算法；第 7 章把整条链搬到离散状态空间；第 8 章举三个应用收尾。读的时候可以按这条依赖顺序走。

### 环节 8：核心要点

- 全书只有一条主线：最优随机桥 = 相对参考过程的最小熵修正。
- static SB = 对参考耦合做 KL projection；Sinkhorn = 对偶坐标上升。
- dynamic SB 的 KL = drift 差的平方的期望（Girsanov）。
- Hopf–Cole 之后 @@MI705e5c737461725f743d5c7661727068695f745c6861745c7661727068695f74@@，@@MI755e5c737461723d5c7369676d615f745c6e61626c615c6c6f675c7661727068695f74@@。
- 六种构造殊途同归；六种变体都是在改设定。
- score-based、flow matching、SOC 都是同一变分原理的特例。
- 离散空间把 SDE 换成 CTMC，结构完全镜像。

### 环节 9：最脆弱的假设

- **「不需要前置知识」**：2.3–2.5 节对 Itô 公式、Girsanov、Novikov 条件的要求不低，跳过这些的读者后面会卡住。
- **存在性与唯一性**：静态情形要 @@MI63@@ 有下界、指数可积条件；动态情形要正则性假设。这些条件在书里散落各处，不是每一条都给出完整证明。
- **Hopf–Cole 只对二次控制代价成立**：@@MI5c7c5c6e61626c615c7073695c7c5e32@@ 这种非线性项是特定结构带来的，非二次代价就没有这条捷径。
- **「SB 统一生成建模」的适用范围**：score-based 模型只是「简单先验 + 线性前向」的特例；SB 给出的额外自由度在实践里值不值，书里没有实证。
- **变体的一致性**：unbalanced、branched、fractional 等变体各自借了新的假设（growth penalty、多分支权重、OU 近似），它们和主定理之间的理论保障并不完全对称。

### 环节 10：一周时间能做什么最小验证

- 一维高斯情形：用 numpy 实现 Gaussian SB 的闭式解，验证均值走直线、协方差求 ODE，并和 Sinkhorn 数值解对比。
- 一维 Sinkhorn：照 1.5 节实现交替更新，验证 Proposition 1.12 的 KL 单调下降。
- 用 @@MI4e3d323030@@ 个粒子的 Euler–Maruyama 模拟 4.2 节的时间反演公式，验证 score 修正项确实把反向过程的边缘接回 @@MI705f74@@。
- 用 4.1 节的混合桥在 2D 高斯上采样，验证端点耦合正确时边缘匹配。

### 环节 11：如果反对它，怎么设计反例

- **质疑「最小熵修正」的普适性**：给一个奇异参考过程，或非 Markov 参考，看 SB 是否仍能保持 Markov / 是否仍有解。
- **质疑「SB 是扩散模型的自然推广」**：扩散模型在高维图像上极有效，SB 的额外结构（可学的前向 drift 等）能不能在实测中兑现，书中没有给对照实验。
- **质疑 Hopf–Cole 的线性化**：换非二次代价，看线性化是否失效。
- **质疑离散推广的实用价值**：离散 SB 的 DDSBM 在 graph transformation 上的结果只引了 Kim et al. (2024)，书里没有自己的实验。

### 环节 12：后续研究想法

- 把 Hopf–Cole 的线性化推广到非二次控制代价（比如 @@MI5c656c6c5f31@@ 或一般凸代价）。
- 离散 SB 的可扩展算法：CTMC 的 state space 一大，生成元矩阵就变维爆炸，有没有稀疏 / 低秩参数化。
- 多边缘 / 分支 SB 的统计估计：从有限快照估计多个中间边缘时的样本复杂度。
- 用 SB 的离散版本连接大语言模型的 token 级生成（离散扩散 / 离散 flow matching）。

## 如何阅读这本书

- 想快速建立直觉：Preface → 1.4–1.5 → 2.2 → 2.7–2.8 → 4.1 → 4.5 → 6.1 → 6.4–6.5。
- 想做理论：1 → 2 → 3 → 4（每节都补全推导）→ 5。
- 想做算法 / 应用：6 → 7.6 → 8。
- 每章末尾的 Closing Remarks 都值得读，相当于该章的一页摘要。

## 参考与来源

**全书**

- Foundations of Schrödinger Bridges for Generative Modeling（Sophia Tang，arXiv 2603.18992）：https://arxiv.org/abs/2603.18992

**书中反复引用的工作（部分）**

- Optimal transport 与 entropic OT：Villani (2021)；Léonard (2013)；Nutz (2021)
- Sinkhorn / IPF：Sinkhorn (1967)；Cuturi (2013)；Fortet (1940)；Kullback (1968)
- 动态 SB 与随机最优控制：Caluya et al. (2021)；Nüsken et al. (2021)；Domingo i Enrich et al. (2024)
- 投影与 IMF / DSBM：Shi et al. (2023)；Kim et al. (2024)
- 生成建模：Song et al. (2020b)；Ho et al. (2020)；Sohl-Dickstein et al. (2015)；Tong et al. (2023b)；Chen et al. (2021)
- SB 变体：Bunne et al. (2023)；Albergo et al. (2025)；Tang et al. (2026)；Zhang et al. (2024)
- 应用：Liu et al. (2023b)；Liu et al. (2025)
