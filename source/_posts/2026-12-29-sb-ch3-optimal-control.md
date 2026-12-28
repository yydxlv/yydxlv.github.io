---
title: "薛定谔桥基础 第 3 章：随机最优控制视角"
date: 2026-12-29 10:03:00
categories: ["论文精读"]
tags: ["Schrödinger 桥", "最优传输", "生成式建模"]
mathjax: true
---

<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

> **全文翻译**：本章译自 Sophia Tang《Foundations of Schrödinger Bridges for Generative Modeling》（arXiv 2603.18992）的第 3 章。原文：[arxiv.org/abs/2603.18992](https://arxiv.org/abs/2603.18992)　·　[全书导读](/2026/12/28/schrodinger-bridges/)　·　[上一章](/2026/12/29/sb-ch2-dynamic-schrodinger-bridge/)　·　[下一章](/2026/12/29/sb-ch4-building-schrodinger-bridges/)

本章我们从随机最优控制（SOC）理论的视角重新表述 Schrödinger 桥（SB）问题，为熵正则化输运提供一个动力学的、决策论式的视角。这一视角不直接对路径测度做优化，而是把 SB 问题解释为：学习一个最优控制，该控制将参考随机过程在给定的边缘分布之间进行引导，同时最小化控制代价。

我们首先在第 3.1 节引入一般的 SOC 框架，包括 Bellman 最优性原理，以及刻画终端约束下最优策略的价值函数。在第 3.2 节中，我们通过说明最优桥对应于施加在参考动力学上的一个最优控制漂移，来建立 SB 与 SOC 之间的联系。最后，在第 3.3 节中，我们给出若干实用的训练目标，使得能够在高维设定下求解由此得到的控制问题。由于我们在带有不同控制的多个路径测度之间工作，我们用带上标的记号 @@MI585e7b757d5f7b303a547d3d28585e7b757d5f74295f7b745c696e5b302c545d7d@@ 来表示由特定控制 @@MI75@@ 生成的随机过程，以清楚地标明该过程生成所依据的路径测度 @@MI505e7b757d@@。

## 3.1 随机最优控制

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

## 3.2 带随机最优控制的 Schrödinger 桥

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

## 3.3 求解 SOC 问题的目标函数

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

## 3.4 第 3 章结束语

在本节中，我们引入了随机最优控制（SOC）问题：它定义了一个路径空间上的变分目标，最小化由受控 SDE 产生的运行代价与终端代价函数。借助动态规划理论，我们引入了价值函数 @@MI565f74@@，它求解 Hamilton-Jacobi-Bellman 方程（与第 2.7 节定义的 Lagrangian @@MI5c7073695f74@@ 类似），并把价值函数与最优控制漂移 @@MI755e7b5c737461727d@@、以及最优路径测度的 Radon-Nikodym 导数联系起来。

一个关键观察是：SOC 目标中的二次型控制代价等价于推论 2.21 中受控 Itô 过程与参考 Itô 过程之间的 KL 散度。这一联系使我们能够把动态 Schrödinger 桥问题改写为一个 SOC 目标，其中终端代价写成包含后向 Schrödinger 势 @@MI5c6861745c7661727068695f54@@ 与终端边缘约束 @@MI5c70695f54@@ 的对数比。这一改写避免了对 @@MI5c70695f30@@ 与 @@MI5c70695f54@@ 之间显式耦合的需要；并且我们证明了，后向势 @@MI5c6861745c7661727068695f54@@ 有效地吸收了经典 SOC 表述中出现的对初始值 @@MI565f3028585f3029@@ 的依赖，从而使该框架适用于任意的初始分布与参考动力学。

基于这一表述，我们引入了若干可处理的训练目标，它们都只在最优控制漂移 @@MI755e7b5c737461727d@@ 及其对应的路径测度 @@MI505e7b5c737461727d@@ 处唯一取得极小。推导这些目标的一个关键步骤是利用 Girsanov 定理，把受控路径测度与参考路径测度之间的 Radon–Nikodym 导数直接用控制漂移表达出来，从而得到闭式表达式，并提供一种利用受控 SDE 模拟的轨迹来评估与优化路径空间散度的实用方法。

既然我们已经探讨了 SB 问题的若干互补表述——从静态表述到与 SOC 相联系的动态表述——接下来我们转向 Schrödinger 桥的实际构造。虽然第 3.3 节引入的 SOC 目标已经初步展示了这类优化可以如何进行，下一节将给出在实践中构造随机桥与 Schrödinger 桥的若干具体算法与计算策略。
