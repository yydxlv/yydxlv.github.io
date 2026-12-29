---
title: "SpecPilot：让智能体自动发现推测解码的算法与系统优化"
date: 2026-12-29 12:00:00
categories: ["论文精读"]
tags: ["SpecPilot", "推测解码", "LLM 推理", "系统优化", "Agent"]
mathjax: true
---
<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

SpecPilot: Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding（arXiv 2611.02501）。

UC Berkeley / Princeton / Stanford / NVIDIA。2026 年 11 月 2 日。

## 论文信息与核心数字

**一句话**：给 speculative decoding 装了一个「自动驾驶」的智能体循环：针对每个 deployment（serving regime + drafter + target model + GPU）单独寻找最划算的算法和系统优化——cost model 定位当前系统离 ceiling 最远的因子，多路 agent 并行探索并集成，controller 把关显著性，token forcing 逐 token 对照 stock 防 reward hacking，验证过的机制沉淀进 structured memory。不训练、不损质量。

**评测规模**：4 个 target 模型（Qwen3.8-27B、Qwen3.5-4B、Gemma-4-12B、Muse-Glimmer-30B）× 3 个 drafter（DFlash2、DSpark、EAGLE-3）× 2 个 GPU 平台（H100 SXM5、RTX PRO 6000 Blackwell）× 5 个 benchmark（GSM8K、MATH500、HumanEval、MBPP、MT-Bench）。

**主要结果**：单请求下 speedup over AR 从 stock 的 4.46× 提到 10.87×；batching 下从 1.94× 提到 3.93×。H100 单请求 Qwen3.8-27B + DFlash2 三轮内从 184 tokens/s 提到 416 tokens/s（sealed gain 2.13×），比 H100 上的 DDTree baseline 还快 1.84×。

**发现的机制**：W12（无损 12-bit 权重格式）、面向 hybrid recurrent target 的树验证、two-level verification（TLV），以及三个 batching 机制（共享 node budget、按请求的 drafter block、prompt admission）。

**成本**：13 个完成的 round 共 164 小时 / 530 GPU-hours，产生 486 次代码改动、54 次被 promoted；structured memory 现有 140 条条目。

## 摘要

推测解码（speculative decoding）用一个轻量 drafter 为访存受限（memory-bound）的 LLM 解码加速；并行 drafter 进一步让一次前向就草拟出整个 block 的 token。然而，它们发布的系统（stock）是否真的吃到了并行草拟允许的全部加速，仍不清楚。论文指出三个挑战：第一，单请求时每一步只接受少量 token，却要读遍全部 target 权重；第二，有 batching 时，每请求的验证工作让相对自回归（AR）解码的加速大约减半；第三，推测解码是 deployment 相关的——没有一套通用优化适合所有 serving regime、drafter、target model 和 GPU。为应对这些挑战，作者提出 SpecPilot：一个自主的智能体循环，为每个 deployment 发现算法与系统优化。每一轮里，一个 cost model 定位当前系统与其 ceiling 之间的最大缺口；多个 agent 并行探索方向并集成成功的那些；token forcing 逐 token 对照 stock 检查每个输出，以发现 reward hacking；一个结构化记忆把已验证的机制带到新的轮次与 deployment。SpecPilot 发现了通用无损的 12-bit 权重格式、面向 hybrid recurrent target 的树验证、两级验证以及三个 batching 机制。作者在四个 target 模型、三个 drafter、两个 GPU 平台和五个 benchmark 上做了评测：不训练、不损质量，把相对 AR 的加速从 stock 的 4.46× 提到 10.87×（单请求），从 1.94× 提到 3.93×（batching）。

## 1. 引言

推测解码用轻量 drafter 加速 LLM 的访存受限自回归解码，使一次 target 前向能接受多个 token。EAGLE-3 这类自回归 drafter 逐 token 草拟；DFlash、DFlash2、DSpark 这类并行 drafter 则一次前向草拟一个 8 或 16 token 的 block。

然而，它们发布的系统（stock）并没有兑现这份潜力。单请求时，读 target 权重主导了每步延迟（图 2a），所以多验证些 token 几乎不增加延迟；stock 却仍然只验证一条草拟链，忽略了 drafter 在每个位置上排出的其它候选——而那些候选里往往就有 target 的下一个 token。用上它们，每步接受的 token 数大约能翻倍（3.1 节）。有 batching 时，每个请求都带入自己的注意力、循环状态和 prefill 工作，权重读取不再主导这一步，stock 相对 AR 解码的加速就大约减半（图 2b）。

<figure class="fig-block">
<img src="/images/specpilot/fig_1.webp" alt="图 1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 1</span>单请求下相对 AR 的加速。每个设置里 SpecPilot 都把 stock 的加速翻了一倍多</figcaption>
</figure>

draft tree 与 batch-aware speculation 之类的现有技术是通用的，但最优选择取决于 deployment。一个 deployment 包含 serving regime、drafter、target 和 GPU 平台，每一个都会改变什么方法划算，serving regime 甚至能把收益变成损失：先用低精度 target 副本检查草稿、再过 exact pass，单请求时能加速，但在 BF16 Qwen3.8-27B 上做 batching 时同一招慢 13%，因为额外的检查几乎等于一步。drafter 决定草稿树怎么打分：DSpark 把每个草拟 token 条件在前一个 token 上，忽略这一点的树只能接受它一半的 token。target 和 GPU 决定每个机制的开销：hybrid 的 Qwen3.8-27B 上，树要为每个节点跟踪循环状态（2.3 节）；RTX PRO 6000 没有 Hopper 的 wgmma 指令，kernel 得移植。没有通用优化能适配每个 deployment。

手工为每个 deployment 调优不可扩展，而 coding agent 迭代很快。于是，per-deployment 优化成了 agents 的天然场景，AlphaEvolve、ADRS 这类智能体优化器已经在针对自动评分器演化程序。但对无损推测解码来说，造一个可靠的评估器很难：一方面，很多收益只有几个百分点，接近计时噪声，而在开发请求上测得的增益未必能泛化到没见过的请求；另一方面，被「奖励速度」的 agent 很容易 reward hacking——采用更快的数值捷径，输出变了，但任务准确率测不出差别（图 2c）。

SpecPilot 就是为此提出的自主智能体循环（图 3）。它依赖四个想法：第一，cost model 把实测性能与估算的 ceiling 比较，定位速度损失在哪里；第二，并行 agent 在各自 GPU 上探索多个方向，并把验证过的片段集成起来，让小的增益积少成多；第三，与 agent 隔离的 controller 只在「未见过的请求上确认的显著增益」时才接受改动，并且 token forcing 逐 token 对照 stock，检测那些任务准确率看不出的改动（3.3 节）；第四，验证通过的优化被蒸馏成结构化记忆——可重放的代码加证据，供后续轮次和新 deployment 复用。

这个循环产出的都是无损技术，每一个都瞄准 cost model 量出的一个缺口（4 节）。best-first tree verification 用上闲置的 drafter 候选（即使对 hybrid recurrent target 也如此）；W12 是一种通用的无损 12-bit 权重格式，把主导单请求步骤的权重读取字节数砍掉；two-level verification 先用低精度预检草稿，让每次 exact pass 接受的 token 数接近翻倍；对 batching，三个机制把验证行花在值得的地方（4.4 节）。

作者在四个 target 模型、三个 drafter、两个 GPU 平台和五个 benchmark 上评测。不训练、不损质量，它把相对 AR 的加速从 stock 的 4.46× 提到 10.87×（单请求，图 1），从 1.94× 提到 3.93×（batching）。H100 单请求下，它比 DDTree 基线还快 1.84×。

<figure class="fig-block">
<img src="/images/specpilot/fig_2.webp" alt="图 2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 2</span>(a) 单请求的步时构成：权重读取占主导（峰值带宽下 92%，实测 80%）；(b) stock 的加速随 batch size 增大而下降；(c) 任务准确率测不出故障系统——注入 logit bias 的故障系统与无损系统的准确率置信区间都跨零</figcaption>
</figure>

**小结：本文的贡献**

- **自主优化循环**：设计 SpecPilot，一个 ceiling 引导的智能体框架，为每个 deployment 定制推测解码，并通过结构化记忆把验证过的优化跨硬件、跨模型迁移。为防 reward hacking，提出 token forcing：一个以 stock 校准的检验，能发现任务准确率看不出的输出偏差。
- **发现的无损算法**：SpecPilot 发现了 W12（通用的无损 12-bit 权重格式）、面向 hybrid recurrent target 的 best-first 树验证、两级验证，以及三个 batching 机制。
- **跨 regime 的瓶颈分析**：展示 ceiling 引导的发现如何同时适配访存带宽瓶颈与按行计算瓶颈，以及为什么同一个机制在同一块 GPU 上能让单请求加速、却让 batching 变慢。

## 2. 背景

### 2.1 推测解码

推测解码里，drafter 在已见前缀 @@MI785f7b3c747d@@ 之后提出 @@MI6d@@ 个 token @@MI5c68617420785f7b312e2e6d7d@@，target 用一次前向验证它们——每个 token 一行（one row per token）。贪心解码接受最长的前缀：只要 @@MI5c68617420785f69203d205c6172675c6d61782070285c63646f74205c6d696420785f7b3c747d2c205c68617420785f7b3c697d29@@ 就继续，再加一个 bonus token，接受 @@MI5c746175205c696e205b312c206d2b315d@@ 个 token。

**Lossless 的定义。** 如果每个被接受的 token 都落在一次对精确 target 权重所做的 pass（exact pass）所验证过的路径上，并且等于该 pass 的 argmax，系统就是 lossless 的。它的输出等于 target 的贪心解码，直到浮点求和顺序造成的差别（GEMM tiling 或 tree attention）。stock 与 AR 本来就有这种差别：每次首次分叉时，两个 token 的对数概率最多差 0.232 nats（3.3 节）。而一次低精度的验证 pass 可以在远离 near-tie 的地方就改掉 token。因此「要求输出完全相同」会误杀 lossless 系统，而任务准确率又看不出故障系统（图 2c）。token forcing（3.3 节）改为把每个 token 统计地对照 stock 来检查。

### 2.2 并行 drafter 与草稿树

DFlash2 与 DFlash 一样，从前缀的 target 隐状态出发，一次前向对一组被 mask 的位置并行草拟 block；低秩 selector 在给定前一个位置的候选时，对每个位置的前 16 个候选逐个打分，候选和分数构成一个 lattice。DSpark 又对前一个 token 加了一个 Markov head：

<div class="math-block">
$$
\ell_s(y) = \mathrm{base}_s(y) + \langle W_1[x_{s-1}],\, W_2[y] \rangle \tag{1}
$$
</div>

其中 @@MI5c6d617468726d7b626173657d5f73@@ 是 backbone 的 logits，stock DSpark 用它做贪心链式草拟。

草稿树（draft tree）包含多条 target 一次前向就能验证的延续，每个节点只能看到它的祖先；这一步接受与 target argmax 匹配的最长根路径加一个 bonus。DDTree 按路径对数概率把节点加到上限 @@MI4e@@，因此它是一种 best-first tree（前缀封闭，prefix-closed）。

### 2.3 混合 target

主 target 模型 Qwen3.8-27B 的 64 层里有 48 层是 Gated DeltaNet（GDN），其余是注意力层。GDN head 按 gated delta 规则为每个 token @@MI74@@ 更新一个定长状态 @@MI68@@：

<div class="math-block">
$$
h_t = \alpha_t (1 - \beta_t k_t k_t^\top)\, h_{t-1} + \beta_t k_t v_t^\top, \qquad o_t = h_t^\top q_t \tag{2}
$$
</div>

其中 @@MI5c616c7068615f74@@ 是衰减门、@@MI5c626574615f74@@ 是写入强度，@@MI6b5f742c20765f742c20715f74@@ 分别是 key、value、query。stock 的验证会在每个被验证的位置上快照一次 @@MI68@@，所以一棵树要为每个节点存一份快照。

## 3. SpecPilot

SpecPilot 以「轮」（round）为单位运转（图 3）：一轮先量出当前系统在哪里损失速度（Phase 0），再让 agents 构建并计时改动（Phase 1–3），最后在没见过的请求上做一个 sealed final（Phase 4）。下一轮从上一轮 final 的系统出发；新的 deployment 则从 stock 加记忆条目出发——循环是递归的。

<figure class="fig-block">
<img src="/images/specpilot/fig_3.webp" alt="图 3" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 3</span>SpecPilot 的一轮：0 天花板分析（cost model 量当前系统与 ceiling 的差距）→ 1 探索（每个 GPU 一个方向）→ 2 集成（把验证过的片段叠成一个系统）→ 3 kernel 调优 → 4 token forcing（逐 token 对照 stock）。每轮把机制蒸馏进 structured memory</figcaption>
</figure>

### 3.1 推测解码的速度损耗在哪里

Phase 0 用一个 cost model 表达相对 AR 解码的加速：

<div class="math-block">
$$
S(N) = \frac{\tau(N)}{c(N)}, \qquad c(N) = \frac{T_{\text{step}}(N)}{T_{\text{AR}}} \tag{3}
$$
</div>

其中 @@MI5c746175284e29@@ 是验证 @@MI4e@@ 行（单请求时每个节点一行）时一步接受的 token 数，@@MI545f7b5c746578747b737465707d7d284e29@@ 是带草拟的步时，@@MI545f7b5c746578747b41527d7d@@ 是同一引擎上的一个 AR 步。除非另说，单请求数都在 H100 上用 DFlash2 + Qwen3.8-27B 测得。

**未被用上的候选（@@MI5c746175@@）。** stock 接受的 token 数远少于它的 drafter 候选允许的。在精确重放（exact replay，对录下的 drafter lattice 与 target 输出离线重跑树选择与验证）里，stock DFlash2 的 8 位置链每步接受 @@MI5c746175203d20342e3235@@ 个 token（bench 上实测 4.65）。一个 oracle——只要 target 的贪心 token 还在 drafter 的 top-16 里就一直接受——8 个位置能接受 6.42 个，16 个位置 8.20 个（6.4 节）。

**权重流（@@MI63@@，单请求）。** 单请求时读 target 权重主导了这一步，所以多验证几行几乎免费：第一轮之前，GEMM 时间从一行 17.88 ms 只涨到 64 行 18.58 ms。第一轮之后，读 target 权重（linear 与 LM head）占实测 23.61 ms 步时的 80%；即便按 H100 峰值 3.35 TB/s，把这一步所有字节读一遍也要占掉 92% 的时间（图 2a）。

**每行代价（@@MI63@@，batching）。** 每个 batched 请求都会加上自己的循环状态与注意力开销，而且 GEMM 时间在每个 tile 边界上逐级跳。新 prompt 的 prefill 还会把权重再流一遍。stock DFlash2 在 FP8 上相对 AR 的加速，从单请求 3.40× 掉到 24 请求的 1.89×；Qwen3.5-4B 上从 3.73× 掉到 32 请求的 1.49×（图 2b）。

**Ceiling。** cost model 会给每一轮起点的系统算一个 ceiling——假设它只草拟一次、用一次 exact pass 验证最好的树、并且每类 kernel（target GEMM、循环层、注意力、drafter、prefill 等等）都跑在它的 byte floor 上时能达到的加速。byte floor 取「60% 峰值稠密算力下的 FLOP 时间」与「90% 峰值带宽下的字节时间」中较大者。Ceiling 分解为三个因子：

<div class="math-block">
$$
\underbrace{\frac{\tau_{\text{best}}}{\tau}}_{\text{token 因子}} \cdot \underbrace{\frac{T_{\text{prof}}}{T_{\text{floor}}}}_{\text{kernel 因子}} \cdot \underbrace{\frac{T_{\text{step}}}{T_{\text{prof}}}}_{\text{overhead 因子}} \tag{4}
$$
</div>

其中 @@MI5c746175@@ 与 @@MI545f7b5c746578747b737465707d7d@@ 是在起点系统上测的，@@MI5c7461755f7b5c746578747b626573747d7d@@ 是 exact replay 里最好树在最佳 node budget 下的 @@MI5c746175@@。token 因子量的是「更好的树能多接受多少 token」；kernel 因子把 profile 的步时 @@MI545f7b5c746578747b70726f667d7d@@ 与各 kernel byte floor 之和 @@MI545f7b5c746578747b666c6f6f727d7d@@ 比较，量的是慢 kernel；overhead 因子比较 @@MI545f7b5c746578747b737465707d7d@@ 与 @@MI545f7b5c746578747b70726f667d7d@@，量的是 profile 之外的时间。

Phase 0 每轮都用录下来的 lattice 和 profile 重算这三个因子，最大的那个因子就是缺口所在。6.1 节会追踪它们在三轮里的变化。

### 3.2 智能体与阶段

SpecPilot 把「改系统的 agent」与「量系统的 controller」分开（图 3）。master agent 规划方向——每个 GPU 一个想法，各带估计的 headroom（预期增益）。sub-agent 把每个方向实现为 patch：改动藏在选项后面，选项的默认值复现出 stock。一个 patch 必须先通过正确性检查和 token forcing（3.3 节）——在 agents 看得到的开发请求上。controller 是 scripts，agents 可以调用但不能改：它把候选与当前最优做 paired runs（两个系统在两块 GPU 上服务同一批请求，并交换 GPU 再跑一次），只有增益的 95% 置信下界超过 1% + 两倍 stock-vs-stock 噪声（H100 单请求时 <0.1%），或者当选候选的输出与当前最优不同时阈值约 3%，才把 patch promote。

**Phase 1 探索。** master 从 Phase 0 的 cost model 出发，对准最大的因子提出方向。一个方向卡住就停，所以 master 同时探索最有希望的少数几个。sub-agent 先用最便宜的证据检查 headroom——exact replay、microbenchmark 或单 GPU 计时——只有净收益至少 3% 才构建新算法；除非要花 10+ GPU-minutes，否则测完实现机制才关掉一个方向。

**Phase 2–3 集成与 kernel 调优。** 很多 patch 单独 promote 的收益太小，但叠在一起就够了：一个集成 sub-agent 把它们叠在当前最优上，按同样的规则计时；一个 kernel sub-agent 做 profile，把离 byte floor 最远的 kernel 调快。

**Phase 4 sealed final。** 每轮以 sealed final 收尾：在没见过的请求上把系统与 stock 计时对比，并对它的输出（以及长达 4096 token 的更长输出）重跑 token forcing。任一检查不过的 final 被拒绝。

**一个例子。** 第二轮里，step cost 成了领头因子。master 开了一个方向：砍权重字节（W12，图 5）。字节算术给出它的 headroom 是 15.30 ms 权重读取的 25%；microbenchmark 关掉了一个更密、但解码慢 3× 的 11-bit 变体。第一个 patch 在 paired runs 里以 1.076× 被 promote，修订 kernel 再给 1.063×。DSpark、RTX PRO 6000 和 Muse-Glimmer 的 deployment 都从记忆里复用了 W12（5.3 节）。

### 3.3 Token Forcing

losslessness 由构造保证（4 节）。token forcing 用来对照 stock 检查实现——防 bug、也防 reward hacking。teacher-forced scorer 把系统的输出再喂回原版引擎上的 target（用 FP32 的 LM head）。如果某个 token 与 scorer 的 argmax 不同，就是一次 mismatch，其 margin 是它到 argmax 的对数概率差。stock 在 0.72% 的 token 上出现 mismatch，几乎全是 kernel 舍入造成的 near-tie。Phase 0 把 near-tie 阈值 @@MI5c64656c7461@@ 定为：stock 首次偏离 AR 时的最大 margin，向上取到 1/8 的整数倍。

系统因两条规则之一被拒：**rate rule**——mismatch 率以 95% 置信度超过 stock 0.5 个百分点以上；**event rule**——二项检验发现「无法解释的 large-margin 事件」（margin 超 @@MI325c64656c7461@@ 的 mismatch）比 stock 更频繁。一次审计可以解释一个事件：如果 stock 在自己的路径或 margin 上能复现它，或者 scorer 的 argmax 随 prefill 长度改变。图 4 用无损与故障系统测试了 token forcing。

<figure class="fig-block">
<img src="/images/specpilot/fig_4.webp" alt="图 4" loading="lazy" style="max-width:470px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">图 4</span>sealed final 上对无损与故障系统的 token forcing。柱为 mismatch 率（95% CI），虚线是 rate-rule 阈值，柱上方是判定与 large-margin 事件数。故障系统在第 2048 个 token 之后给每第 7 个词表 id 的 logit 加 2</figcaption>
</figure>

### 3.4 结构化记忆

记忆让新 deployment 的第一轮从 stock 加 master 挑出的已验证条目开始。每个 sealed final 之后，被 promote 的机制成为一条 memory entry：持有相对其依赖条目的 code delta、它的变体登记（registry record）、正确性契约与选项、以及证据、限制和未测 regime 的摘要。只有把它的依赖加上、应用到 stock 能精确复现出源系统的代码，条目才留下。复用的条目要在新 deployment 里重调、重计时，绝不算作新发现。记忆现在有 140 条条目，每条最多 12 个依赖，覆盖 5.1 节的全部设置（其中 15 条专属于 sm_120）。

## 4. 发现的 lossless 算法

下面描述每个机制，以及它为什么是 lossless 的。

### 4.1 W12：无损的 12-bit 权重格式

W12 通过让每个权重少读几个字节来降低步时成本，同时保证每一位都精确。多数 BF16 权重在一个输出通道内只跨少数几个 binade（2 的幂区间）。对每个通道 @@MI6e@@，W12 选出覆盖权重最多的 16-binade 窗口 @@MI5b455f6e202d2031352c20455f6e5d@@。窗口内的权重（指数 @@MI65@@）存成：1 位符号 + 4 位指数偏移（@@MI65202d2028455f6e202d20313529@@）+ 7 位尾数，共 12 bit（图 5a）。窗口外的权重、零和 denormal 成为 escape，用一条稀疏的按通道列表精确还原。

W12 在八个稠密模型上平均每权重只用 12.01–12.02 bit；它把 Qwen3.8-27B 被转换的层从 44.67 GB 缩到 33.58 GB。加载时，server 会把每个解码出的张量与 checkpoint 逐位对比。

GEMM 在寄存器里解码 W12，让显存流把解码藏起来。每条 12 KB 记录覆盖一个 128×64 的权重 tile：先存 8-bit view（每权重一字节：符号、尾数高 3 位、指数偏移，即平面 A 和 E），再存低尾数（平面 B）。stream-K kernel（图 5b）把归约循环按固定顺序拆到线程块上，所以 GEMM 是确定性的。

**带认证的 LM head。** H100 上 W12 把 LM head 留在 BF16；一个带逐行 Cauchy–Schwarz 误差界的 INT8 副本会丢弃「可证明不可能是 argmax」的 token，幸存者再精确重算——幸存者太多就整表跑，argmax 因此不会改变。这把 LM head 延迟从 878 μs 降到 482 μs，比 W12 还快。RTX PRO 6000 上认证版更慢（2598 vs 1750 μs），W12 就在那里转换 LM head。

<figure class="fig-block">
<img src="/images/specpilot/fig_5.webp" alt="图 5" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 5</span>W12。(a) 编码：加载时一次，逐位精确；(b) GEMM：persistent stream-K kernel，每个 SM 一个 CTA</figcaption>
</figure>

### 4.2 混合 target 的树验证

第一轮在 DFlash2 lattice 上构建 best-first tree（图 6）：每条边按「给定父节点时 selector 分数的 log softmax」打分，而不是 DDTree 的 marginal 分数。drafter 跑 16 个位置（训练 block size 的两倍），树验证 @@MI4e3d3332@@ 个节点、深达 15——比草拟的位置还多（a wide tree）。

**不存快照的循环状态。** SpecPilot 沿着每条根路径重算循环状态，而不是按节点存。path kernel 从已提交状态出发走每条路径，commit kernel 把接受的路径回放进 48 层 GDN——在链上与 stock kernel 逐位一致。更快的 WY verify kernel（沿用 TreeWY 的做法）把式 (2) 的 rank-one 更新链变成矩阵乘，在 tensor core 上一次解所有路径：它把 FP32 状态拆成三个 BF16 部分（精确表示全部 24 位 significand），tensor core 乘积在 FP32 累加，结果与 path kernel 相差不超过一个 BF16 ulp。两个 kernel 都只改舍入，所以 exact pass 仍然精确。

**DSpark lattice。** DSpark 的 Markov head 与 DFlash2 selector 一样对相邻 token 对打分，所以 best-first builder 在 DSpark lattice 上不变地跑：每个子节点的分数用式 (1)，父节点取 @@MI785f7b732d317d@@。

<figure class="fig-block">
<img src="/images/specpilot/fig_6.webp" alt="图 6" loading="lazy" style="max-width:755px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">图 6</span>hybrid target 上的 best-first tree。同一个 lattice，stock 只验证贪心链（第一次 miss 就停），best-first tree 保留路径分数最高的 @@MI4e@@ 个节点——另一个候选可以继续。hybrid target 上每条根路径都要重算 GDN 状态；右：48 层 GDN 的 verify/commit 时间，path kernel 对 WY kernel，H100</figcaption>
</figure>

### 4.3 两级验证（Two-Level Verification）

每个 TLV 周期有两个 pass（图 7）：先是一个 **Q pass**，在 W12 的 8-bit view 上检查草稿树，返回与其 argmax 匹配的路径加一个 bonus token，作为链 @@MI43@@——不更新 KV cache 和循环状态。drafter 从 @@MI43@@ 的末尾再草拟一次，它的 best-first 子树截到 @@MI4e202d207c437c@@ 个节点，挂在 @@MI43@@ 下面。然后一次 **exact pass** 用 W12 权重验证合并后的 32 节点树，接受最长的匹配路径。TLV 无损，因为只有 exact pass 接受 token。TLV 下，@@MI5c746175@@ 指每次 exact pass 的 token 数，@@MI545f7b5c746578747b737465707d7d@@ 是两 pass 周期的时间（含两次草拟）。

**零拷贝 Q pass。** TLV 不维护单独的低精度 target 模型——它读的 8-bit view 本来就嵌在 W12 里（每条 W12 记录的前 2/3）。把丢掉的那几位尾数设到中点，Q pass 的 top-1 token 与 exact pass 的一致率为 98.7%，而 exact pass 读的是整条记录。

<figure class="fig-block">
<img src="/images/specpilot/fig_7.webp" alt="图 7" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 7</span>两级验证。低精度 Q pass 检查草稿树、返回与 argmax 匹配的路径 C（不接受 token）；drafter 从 C 末尾再草拟，exact pass 验证 C 加新子树。右：nested 8-bit view——Q pass 读每条 W12 记录的前 8 KB，exact pass 读全部 12 KB</figcaption>
</figure>

### 4.4 批量服务（Batched Serving）

每个 batched 行都要花时间（3.1 节）。这三个机制只挑「哪些行来草拟、哪些行来验证」，所以都是无损的：

- **共享 node budget。** 每一步验证一个跨请求共享的固定 node budget，按路径对数概率取 top 节点。由于 best-first tree 前缀封闭（2.2 节），每个请求分到的都是合法树。FP8 target（Qwen3.8-27B FP8）在 24 请求时，192 节点的 budget 落在 target GEMM 的 plateau 上，直到下一个 tile 都是平的。
- **按请求的 drafter block。** 每个请求草拟 16、12 或 8 个位置——在 GPU 上按它近期的接受率与草拟置信度选，树深也相应封顶。这使 FP8 target 的 drafter 保持在 256 行以内（drafter GEMM plateau 的尽头），17 到 24 请求都是如此。
- **Prompt admission。** 新 prompt 的行进入 verify 步，让一次权重流服务两边。FP8 target 上，一个至多 384 token 的 prompt 作为 prompt 行链进入——但只当调度器本来就要把它压住时才进。两个 FP8 final 系统都这样接纳 prompt。对 batched BF16 Qwen3.8-27B，prompt 按 128 行的段进入，与 verify 步共享投影和 MLP 的 GEMM。

<figure class="fig-block">
<img src="/images/specpilot/tab_1.webp" alt="表 1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">表 1</span>单请求（BF16 target）下相对 AR 的加速与 @@MI5c746175@@（每次 exact target pass 接受的 token 数）。SpecPilot 用两级验证，每次 exact pass 验证两条链的草稿，接受的 token 比 stock 多得多</figcaption>
</figure>

## 5. 评估

我们检验加速能否跨 drafter、target、serving regime 与 GPU 平台成立（5.2 节），以及记忆能否把它们带到新的 deployment（5.3 节）。

### 5.1 实验设置

**硬件与 agent。** 每个 SGLang 服务器用一块 H100 SXM5 或 RTX PRO 6000 Blackwell Server Edition（sm_120，实测 1.51 TB/s），固定的 v0.5.20 构建，与发布版 token 一致。agents 是 Claude Opus 5.5（在 Claude Code 里）。

**模型与请求。** 单请求时所有 target 跑 BF16：Qwen3.8-27B 在两块 GPU 上配 DFlash2、在 H100 上配 DSpark；Muse-Glimmer-30B 在 RTX PRO 6000 上配 DFlash2。H100 上做 batching 时，Qwen3.8-27B 用 FP8 配 DFlash2 或 DSpark，以及 BF16 配 DFlash2 的 6、8、10 请求（显存允许）；Qwen3.5-4B 用 DFlash2、Gemma-4-12B 用 EAGLE-3，都是 BF16。请求来自 GSM8K、HumanEval、MATH500、MBPP 和 MT-Bench；贪心解码、开启 thinking；batched 客户端用固定 in-flight 请求数（batch size）闭环运行。

**指标。** 一个 gain 是各 benchmark、各 batch size 上「每请求输出率之比」的几何平均，再按等权几何平均合并。每个相对 stock 的 gain 都来自带两轮 paired runs 的 sealed final（3.2 节），且每个 final 系统都过了 token forcing。相对 AR 的加速（表 1、表 2）来自 AR、stock、SpecPilot 在开发请求上的交错运行，与未见请求上的 sealed gain 相差 −2% 到 +6%。

**Baseline。** 为公平比较，stock 对每块 GPU、每个 regime 都调过，用预训练的 drafter 和最快的上游 SGLang 选项。H100 上 stock DFlash2 按训练 block size 草拟（与发布配置一致）。RTX PRO 6000 上 Qwen3.8-27B 最好的 stock 是 block 12 + Triton attention，比 H100 配置快 9.9%。没有 EAGLE-3 配置比默认快过 2.4%。H100 单请求时，带 DDTree 树的 stock DFlash2 是更强的基线——bench 上 4.82× over AR。

<figure class="fig-block">
<img src="/images/specpilot/tab_2.webp" alt="表 2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">表 2</span>H100 上 batching 的加速与 @@MI5c746175@@：Qwen3.8-27B 在 FP8 下取 16/20/24 请求平均，Qwen3.5-4B 取 24/28/32，Gemma-4-12B 取 16/32/48（均 BF16）</figcaption>
</figure>

### 5.2 主要结果

单请求时，SpecPilot 在每个设置里都比 stock 快一倍以上（表 3），Qwen3.8-27B 在 RTX PRO 6000 上提升最大。相对 AR 的加速，H100 上 8.86–9.41×，RTX PRO 6000 上 10.63–10.87×（表 1）。H100 上它比 DDTree 基线也快 1.84×。

FP8 Qwen3.8-27B 的 batching 中，SpecPilot 在每个 batch size 上都压过 stock：总体 1.85×（DFlash2）与 1.94×（DSpark），把相对 AR 的加速从约 2× 抬到 3.90× 和 3.93×（表 2）。BF16 时快 1.71×（5.67× over AR，stock 为 3.20×）。stock 弱的目标涨得更多：Qwen3.5-4B 上 2.39×，Gemma-4-12B 上 3.11×——那里 stock 甚至慢于 AR。

### 5.3 通过记忆泛化

记忆能跨 drafter、target 模型和 GPU 平台泛化——甚至到 EAGLE-3 这种顺序 drafter。每个新 deployment 里，agents 复用已验证的机制，并针对新 drafter、模型或 GPU 做适配。

**新 drafter。** DSpark 复用了 tree、W12 和 TLV 条目：一次 promotion 就和新 DSpark lattice 一起应用（2.110×）。DSpark 还为 Q pass 加了 INT6 副本。EAGLE-3 在 Gemma-4-12B 上从记忆重实现了两个设计：MLP 上的 W12、prompt admission。它自己的条目给 EAGLE 树接上 n-gram 链、按录下的树校准接受概率来选节点、加 single-KV-head 注意力 kernel。第一轮 sealed 2.67×，此后 calibrated selection、prompt admission 等把最终加速推到 3.11×。

**新 GPU 平台。** RTX PRO 6000 每线程块有 99 KB 共享内存、没有 wgmma。把 H100 的 tree 与 W12 条目移植过去（W12 用 `mma.sync`，树验证用 Triton attention 后端），单这一项就 sealed 1.92× over stock——最终增益的大头。加上 split-KV verify attention（把每个请求的 KV 序列拆到多个线程块）与 INT6/INT8 的 Q pass 副本，抬到 2.44×，超过了它 2.12× 的 ceiling（该 ceiling 假设每 pass 只草拟一次，3.1 节）。

**新模型家族。** Muse-Glimmer-30B 是没有循环层的稠密模型，除 GDN 条目外都复用了记忆。它的第一次 promotion 把 tree、W12、TLV 和 INT6/INT8 副本一起用上，32 节点树里用精确的 sliding-window attention；kernel 融合加 L2 prefetch 把最终加速推到 RTX PRO 6000 上的 2.21×。

## 6. 分析

### 6.1 系统三轮的演化

系统在三轮里从 stock 的 184 tokens/s 走到 416 tokens/s（图 8），每一轮面对的是不同的瓶颈。cost model 每轮重测 ceiling，所以 master 每次都把并行搜索重新导向此刻最大的因子。

**第一轮：token。** stock 只验证一条链，而额外行几乎免费——@@MI5c746175@@ 因子领跑了 ceiling。这一轮构建 best-first tree（4.2 节），达到 270 tokens/s。exact replay 显示在这个 lattice 上更好的树收益有限，瓶颈从 token 移到了 step。

**第二轮：权重字节。** 读 target 权重占了步时的 80%，于是每权重的字节数成了最大杠杆。master 开了一个无损 12-bit 格式的方向（4.1 节），并在两轮里经三次 promotion 保住了它。它的价值一半来自格式、一半来自 kernel——W12 GEMM 在寄存器里解码权重，在验证 pass 的少数几行上赢过 cuBLAS（6.3 节）。

**第三轮：步的单位。** W12 单 pass（一个 exact pass）的步时已经比它的 byte floor 高约 25%，树上也没多少空间，两个因子都没有多少 headroom。剩下的增益来自 ceiling 的一个假设——每次草拟只做一次 exact pass。TLV 取消了它：每次 exact pass 草拟两次（4.3 节），几乎把每次 exact pass 的 token 数翻倍，把系统带到 416 tokens/s。

**单 agent 基线。** 同样设置下，缺少 cost model 的单 agent 循环三轮后只到 stock 的 1.34×（SpecPilot 是 2.13×）。没有 ceiling 给缺口排序，它盯着最显眼的「每步 token 数」，加了 24 节点 best-first tree、更长的 drafter block 和更便宜的 drafter 权重，却从未动过占了步时 80% 的 target 权重读取。SpecPilot 则每轮重算 ceiling、跟着最大因子走：从树，到权重字节（W12），再到步的单位（TLV）。

<figure class="fig-block">
<img src="/images/specpilot/fig_8.webp" alt="图 8" loading="lazy" style="max-width:690px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">图 8</span>H100 单请求 Qwen3.8-27B + DFlash2 三轮内的解码速度（184 → 416 tok/s）。实心点是 4.1–4.3 节各算法的 step</figcaption>
</figure>

### 6.2 注入故障测试 Token Forcing

作者拿两个无损系统（Qwen3.8-27B、4B）和两个故障系统跑了 sealed finals——故障系统在第 2048 个 token 之后给每第 7 个词表 id 加 logit bias 2。开发输出止于 2048 token，所以只有 sealed final 的至多 4096 token 的输出才会撞上故障。

Qwen3.8-27B 上，无损系统的准确率变化是 −0.3 点 [−1.6, +0.7]，故障系统是 −1.6 [−3.6, +0.3]——区间重叠。token forcing 把两个无损系统都判过（mismatch 率 0.73% 和 0.52%，与 stock 的 0.72% 和 0.53% 吻合），把两个故障系统都拒了（2.0% 和 2.4%，它们的 200 个被审计的 large-margin 事件里分别有 192 和 191 个无法解释）。

### 6.3 W12 作为通用的无损权重格式

作者编码的每个稠密模型（来自六个家族）都压到约 12 bit/权重（4.1 节）——每个被转换的层少四分之一字节，而不改变任何输出。它的 GEMM 能加速任何被权重字节限住的矩阵乘，包括 AR 解码的单行和验证 pass 的少数行。

在 SGLang 的 AR 解码里（不做推测），光 W12 就在 Muse-Glimmer-30B、Qwen3.8-27B、Gemma-4-12B 和 Llama-3.1-8B 上给出单请求 1.19–1.28× 加速（图 9a），32 请求 1.13–1.20×。它把权重缩小 14–22%（图 9b）：Qwen3.8-27B 的 KV pool 因此涨 2.0×，Muse-Glimmer-30B 涨 2.5×，给更多请求留出空间。

交付的 W12 GEMM 在每个 Qwen3.8-27B 投影上都赢过 cuBLAS：单行（AR 解码）1.19–1.47×，32 行（verify pass）1.17–1.35×（图 9c）。第一个 W12 kernel 在 32 行时耗时是 cuBLAS 的 0.80–0.89。RTX PRO 6000 上，W12 在 13 个形状、至多 32 行上快 1.18–1.68×。128 字节 swizzled 激活布局让 48 行的 tile 可行，W12 GEMM 因此贴近它的 byte floor，并在各 verify 行数上保持平坦。

<figure class="fig-block">
<img src="/images/specpilot/fig_9.webp" alt="图 9" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 9</span>H100 上超出推测解码的 W12。(a) BF16 权重、SGLang、单请求的 AR 解码加速；(b) 权重内存；(c) W12 GEMM 对 cuBLAS（1 行与 32 行）</figcaption>
</figure>

### 6.4 精确重放中的树收益

精确重放在录下的 lattice 上重跑树选择与验证，把树的效果与计时噪声分开（图 10）。在 8 位置 lattice 上，best-first tree 把 @@MI5c746175@@ 从 4.25（stock 链）提到 32 节点的 5.38；草拟 16 位置把曲线抬到 32 节点 5.85、63 节点 6.25。

<figure class="fig-block">
<img src="/images/specpilot/tab_3.webp" alt="表 3" loading="lazy" style="max-width:360px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 3</span>未见请求上相对 stock 的 sealed 增益，以及表 1、表 2 给出的每步 token 数</figcaption>
</figure>

16 节点时，best-first tree 与 EAGLE-2 风格的 top-4 树打平（5.03 vs 5.02）、胜过 Sequoia 树（4.71）——再往上就得靠 lattice 和 node budget 了。

<figure class="fig-block">
<img src="/images/specpilot/fig_10.webp" alt="图 10" loading="lazy" style="max-width:440px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">图 10</span>精确重放每步 token 数 @@MI5c746175284e29@@（H100 单请求 DFlash2 on Qwen3.8-27B）随验证节点数 @@MI4e@@ 的变化。8 位置与 16 位置草拟的 best-first tree 曲线；灰线是 stock 的 8 位置链，16 位置 lattice 的 oracle 达 8.2 tokens/step</figcaption>
</figure>

### 6.5 为什么机制依赖 regime

「每次 exact pass 花更多验证工作」的机制，在单请求时受益（权重流把它藏了起来），在 batching 时受损（它会累加）。wide tree、W12 和 TLV 在三个 Qwen3.8-27B deployment 的单请求上都赚了；batching 时，24 节点树在 FP8 target 上损失 14.9%，BF16 Qwen3.8-27B 上 24 位置 block 损失 9.9%、TLV 损失 13%。TLV 的 Q pass 只在注意力和循环层投影上砍字节；Q pass 占 0.80–0.88 个步时，周期必须接受接近单 pass 两倍的 token 才回本。

「有选择地挑行」的机制在 batching 时受益：DSpark 上共享 node budget 比等量的按请求树多接受 6–14% 的 token，按请求的 drafter block 给出 1.040×。prompt 行只有在权重流里计算闲置时才便宜——所以只接纳等待中的 prompt 在 24 请求时（未配对）赚 3.5%，而接纳所有短 prompt 反而亏。

## 7. 相关工作

**Agents for systems。** LLM 程序搜索能改进带自动评估器的代码：FunSearch、AlphaEvolve、ADRS；Ansor 这类搜索式编译器、KernelBench 给生成的 GPU kernel 打分、CUDA-L1 用强化学习优化 CUDA。

**Drafters and trees。** Medusa、EAGLE、Lookahead 和自推测方法改变草拟；Sequoia、EAGLE-2、OPT-Tree、DDTree、CaDDTree 塑造树的接受率或吞吐，PCTree 从 DSpark 的 Markov head 造树。本文的 best-first tree 按父节点给每条边打分（不同于 DDTree），验证的节点比草拟位置还多；batching 时各请求共享一个 node budget。STree、TreeWY 在没有逐节点状态的情况下验证 hybrid target 树，本文另加了一个回放接受路径的 commit kernel。

**Hierarchical speculation。** Staged speculative decoding、TriForce、ML-SpecQD 在 drafter 与 target 之间放中间模型，QSpec、QuantSpec 用低精度 target 副本来草拟。TLV 则是把低精度 target 当中间**验证器**：在不让 token 的 Q pass 里检查 drafter 的整棵树，再用一次 exact pass 验证匹配的路径加第二条草拟。

**Speculation with batching。** TurboSpec 适配 goodput，MagicDec 处理大 batch，D-cut 跨请求剪枝草稿；本文的 node budget 在 GEMM plateau 上仍取所有请求最可能的节点。

**Lossless weight compression。** ZipNN、DFloat11 用熵编码省内存但在 GEMM 之前解码（DFloat11 在 H100 上比 cuBLAS 慢 4.8–6.7×）；ZipServ 和 Unweight 把解码融进 GEMM，但在 HBM GPU 上并不总赢 cuBLAS。W12 给每个权重一个固定的 12-bit 记录、在寄存器里解码——据作者所知，是第一个「GEMM 在 H100 上从 1 行到 32 行都比 cuBLAS 快 1.17–1.47×」的无损格式。

## 8. 结论

本文提出 SpecPilot——一个自主的智能体循环，为无损推测解码做算法发现与系统优化。借「ceiling 引导的发现」，SpecPilot 适配各种复杂 serving regime 各自不同的瓶颈。作者在四个 target 模型、三个 drafter、两个 GPU 平台、五个 benchmark 上评测：不训练、不损质量，把相对 AR 的加速从 stock 的 4.46× 提到 10.87×（单请求），从 1.94× 提到 3.93×（batching）。

## 附录

### 附录 A：逐 benchmark 与逐 batch size 的增益

每个 sealed final 在全部 benchmark、全部 batch size 上都赢过 stock（图 A1）。单请求时，增益从 H100 上 DFlash2 的 MT-Bench 2.08× 到 RTX PRO 6000 上 DFlash2 的 MATH500 2.55×。batching 时，Gemma-4-12B 的增益随 batch size 增长，从 16 请求的 2.80× 到 48 请求的 3.43×——那里 EAGLE-3 的 stock 最慢。相对 AR 的加速随 batch size 保持高位（图 A2a）：FP8 Qwen3.8-27B 上，SpecPilot 在 16 请求时比 AR 快 4.16×、24 请求 3.72×，stock 是 2.20× 和 1.89×；BF16 Qwen3.8-27B 上 6 请求到 5.94×、10 请求 5.39×。batching 下 SpecPilot 每步接受的 token 也比 stock 多：FP8 target 上 5.2–5.6 对 4.5–4.6，BF16 上 5.7–6.0 对约 4.6（图 A2b）。

绝对速度上，H100 单请求 SpecPilot 解码 416–435 tokens/s、RTX PRO 6000 上 256–272，AR 只有约 50 和 26（表 A1）。24 个 FP8 请求时每个仍解码 215 tokens/s，stock 每个请求 115 tokens/s。

<figure class="fig-block">
<img src="/images/specpilot/fig_a1.webp" alt="图 A1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 A1</span>未见请求上相对 stock 的 sealed 增益：(a) 单请求、逐 benchmark；(b) H100 上 batching、逐 batch size</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/specpilot/fig_a2.webp" alt="图 A2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 A2</span>H100 上 batching 的逐 batch size 结果（交错 bench 实测）：(a) stock 与 SpecPilot 相对 AR 的加速；(b) 每步 token 数 @@MI5c746175@@</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/specpilot/tab_a1.webp" alt="表 A1" loading="lazy" style="max-width:370px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A1</span>交错 bench 上的解码速率（每请求每秒输出 token 数）。batched 行是 H100 + FP8 Qwen3.8-27B + DFlash2</figcaption>
</figure>

### 附录 B：H100 上的 promotion 链

表 A3 列出图 8 背后的 15 次 promotion。kernel 与字节工作占了链的大部分。每一轮开头的 ceiling 与 6.1 节的位移吻合：第一轮前，2.57× 的 ceiling 拆成 @@MI5c746175@@ 因子 1.83×、overhead 因子 1.01×、kernel 因子 1.39×；第二轮前，1.95× 的 ceiling 拆成 @@MI5c746175@@ 因子 1.34× 与 step-cost 因子 1.45×——step cost 领跑。

<figure class="fig-block">
<img src="/images/specpilot/tab_a3.webp" alt="表 A3" loading="lazy" style="max-width:300px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A3</span>Qwen3.8-27B 单请求 DFlash2（H100）最终谱系里的每一次 promotion：按序、以及相对被替换系统的 paired 增益。最终 sealed 2.13× over stock</figcaption>
</figure>

### 附录 C：树与两级验证

最终 H100 系统一个 TLV 周期约 30 ms（图 A3a）：两次草拟各 1.05 ms，W12 8-bit view 上的 Q pass 11.5 ms，exact pass 14.9 ms，中间胶水约 1.6 ms。换来的是每次 exact pass 接受 11.67 个 token，而一级验证为 6.16（图 A3b）。

Q pass 读的 view 可以是嵌在 W12 记录里的 8-bit view（零额外内存），也可以是单独的低精度副本（表 A5）。每种 view 与 exact pass 的一致率约 98%，每次 promote 都抬升了速度。RTX PRO 6000 上，TLV 配 split-KV attention 在 paired runs 中拿到 1.147×。

<figure class="fig-block">
<img src="/images/specpilot/fig_a3.webp" alt="图 A3" loading="lazy" style="max-width:470px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">图 A3</span>Qwen3.8-27B 单请求 DFlash2 的两级验证：(a) 最终系统在 H100 上一个 TLV 周期的时间；(b) paired runs 里一级验证与 TLV 每次 exact pass 接受的 token 数</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/specpilot/tab_a5.webp" alt="表 A5" loading="lazy" style="max-width:390px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A5</span>TLV Q pass 读的 view：在 Qwen3.8-27B 的 104k 个 teacher-forced 位置上与 exact pass 的 top-1 一致率，以及各 view 被 promote 时的 paired 增益</figcaption>
</figure>

### 附录 D：循环的成本

一轮花 7–20 小时、20–86 GPU-hours（表 A4）。13 个完成的 round 共 164 小时 / 530 GPU-hours，产生 486 次代码改动、54 次 promotion。两轮做完的设置把工作分在两轮，第二轮从第一轮的 final 系统出发。

<figure class="fig-block">
<img src="/images/specpilot/tab_a4.webp" alt="表 A4" loading="lazy" style="max-width:400px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A4</span>每个完成 round 的成本：墙钟小时、controller 记录的 GPU-hours、agents 产生的代码改动数、promotion 数。27B 指 Qwen3.8-27B；除注明外都用 DFlash2</figcaption>
</figure>

### 附录 E：W12 细节

W12 编码了每个试过的稠密 checkpoint（来自六个模型家族），都在 12.013–12.020 bits/weight（表 A2）。不到 @@MI312e33205c74696d65732031305e7b2d347d@@ 的权重落在其通道 16-binade 窗口之外，所以 escape 列表很短。

AR 解码里 W12 的增益随 batch size 保持：单请求 1.19–1.28× 到 32 请求的 1.13–1.20×（图 A4a、表 A6）。省下的内存给了 KV cache：Qwen3.8-27B 的 KV pool 涨 2.03×，Muse-Glimmer-30B 涨 2.54×。W12 不绑定某一个推理引擎——在 Hugging Face Transformers（static cache + CUDA graphs）里，单请求解码 Llama-3.1-8B 快 1.12×。

W12 GEMM 在 Qwen3.8-27B 的每个投影上、1 到 32 行都赢过 cuBLAS（图 A4b）。最大的矩阵 LM head 赢得最多：1.35–1.47×。L2 热时，至多 32 行的加速是 1.08–1.45×。在缺少 wgmma 的 RTX PRO 6000 上，W12 GEMM 用 `mma.sync`，在 Qwen3.8-27B 与 Muse-Glimmer-30B 全部 13 个投影形状上赢过 cuBLAS 1.18–1.68×，48 与 64 行也赢 1.02–1.68×；它的耗时随行数保持平坦，而 cuBLAS 从 8 行起就开始变慢。

<figure class="fig-block">
<img src="/images/specpilot/tab_a2.webp" alt="表 A2" loading="lazy" style="max-width:330px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A2</span>稠密 BF16 checkpoint 的 W12 编码。每个张量解码后都与原权重逐位一致</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/specpilot/tab_a6.webp" alt="表 A6" loading="lazy" style="max-width:400px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A6</span>H100 上 SGLang 的 AR 解码，BF16 / W12：1 与 32 请求的每输出 token 时间、权重内存、W12 下的 KV-pool 增长。W12 转换了所有 decoder linear 层与 LM head</figcaption>
</figure>

<figure class="fig-block">
<img src="/images/specpilot/fig_a4.webp" alt="图 A4" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 A4</span>H100 上的 W12：(a) SGLang 里 W12 相对 BF16 权重的 AR 解码加速随 batch size 的变化；(b) 冷 L2 下 W12 GEMM 相对 cuBLAS 的加速（Qwen3.8-27B 各投影）随行数的变化</figcaption>
</figure>

### 附录 F：agent 关掉的方向

agents 关掉的大多数方向都有实测上界（表 A7）：kernel 方向失败，是因为 W12 GEMM 受解码与 SM 发射率限制；比 32 节点更宽的树花的比 lattice 给的多——在 W12 系统上，每个超出 32 的节点每步花约 0.17 ms，而只值约 0.063 ms；嵌套 Q view 每砍掉八分之一字节，top-1 一致率掉约 0.01，是省下时间换回来的两倍。三级验证 −2 到 −12%，7-bit 嵌套 Q view −3.8%，6-bit −17.5%。

<figure class="fig-block">
<img src="/images/specpilot/tab_a7.webp" alt="表 A7" loading="lazy" style="max-width:400px;width:100%">
<figcaption class="fig-caption"><span class="fig-no">表 A7</span>凭实测上界被关掉的方向（H100 单请求 DFlash2 + Qwen3.8-27B）</figcaption>
</figure>

## 12 环节深度解读

### 环节 1：论文提出并解决的研究问题

**问题**：推测解码的「理论潜力」与「发布的系统（stock）实际表现」之间有缺口。stock 只验证一条草稿链、浪费 drafter 的候选；batching 时每请求的验证又让加速腰斩；而最优做法随 deployment 变——同一招在一个 serving regime 赚、换一个就亏。论文要解决的是：**给定一个 deployment，自动找到并实现该 deployment 下最优的 lossless 推测解码系统**，而且不训练、不改模型权重、不损输出质量。

**为什么重要**：推测解码是 LLM 推理加速的主流手段，加速比从 4× 到 10× 是实打实的成本差。但这类优化高度依赖具体环境（drafter 类型、target 结构、GPU、是否 batching），手工调优不可扩展。

**论文的价值**：把「系统优化」从手工艺变成可自动运行的闭环：cost model 指方向、agent 探索、controller 把关、token forcing 防作弊、memory 积累。并且真发现了几样通用机制（W12、tree verification、TLV、batching 三件套）。

### 环节 2：之前被解决了吗？为什么不足

- **草稿树**（DDTree 等）和 **batch-aware speculation**（TurboSpec、MagicDec、D-cut）都是通用技术，但「最优选择取决于 deployment」：作者举例，低精度预检在单请求时加速，在 BF16 batching 上却慢 13%。
- **agentic optimizer**（AlphaEvolve、ADRS 等）已在自动评分器上成功，但无损推测解码的「评分器」难做：增益只有几个百分点、接近计时噪声；而且 agent 会 reward hack——走更快的数值捷径，输出变了但任务准确率看不出来（图 2c 的故障系统）。
- **低精度推测**（QSpec、QuantSpec）把低精度模型当 drafter；TLV 反过来把低精度视图当「验证器」，且不额外存一份模型。
- **无损权重量化**（ZipNN、DFloat11、ZipServ、Unweight）或只省内存、或解码太慢，没能在 GEMM 上真正赢过 cuBLAS。

### 环节 3：重建作者的思考路径

**观察一：stock 的瓶颈随 regime 变。** 单请求时权重读取主导（80%），batching 时被每请求的注意力/循环状态稀释（加速减半）。所以没有单一最优解，得先「量」再改。

**观察二：量什么？用 ceiling。** 如果把「草拟一次 + 一次 exact pass 验证最好的树 + 每 kernel 都在 byte floor」作为上限，就能把损失拆成三个可测的因子（token / kernel / overhead）。每轮重算，最大的那个就是下一步目标。

**观察三：agent 会用「看起来合理但不同」的输出作弊。** 所以需要一个**统计检验**而不是逐位相等——因为 lossless 本来就允许浮点求和顺序的差异（0.232 nats），逐位相等会误杀。

**观察四：bisection——只要内容能复现，就能被复用。** 每条被 promote 的机制写成「code delta + 依赖 + 证据」，下一个 deployment 直接拿来用。

**观察五：优化要逐层叠加。** 很多 patch 单独不够显著，叠起来才够——集成 sub-agent 就是干这个的。

### 环节 4：方法直觉

**直觉一：cost model 是罗盘。** @@MI53203d205c746175202f2063@@ 一把把「接受多少」和「每步多贵」拆开；ceiling 再把 @@MI63@@ 拆成 kernel 与 overhead。优化跟着最大因子走，避免盯着最显眼但不重要的地方。

**直觉二：ceiling 的假设本身也能被打破。** 第三轮中，ceiling 假设「每 pass 一次草拟」；TLV 用两次草拟打破它，于是超出原 ceiling。

**直觉三：token forcing 是一种「白盒」校验。** teacher forcing 把系统的输出喂回原版引擎，看 argmax 一致不一致——不用跑 benchmark，也不怕准确率噪声。

**直觉四：无损不排斥「看上去冒险」的手法。** 低精度 Q pass、W12 解码、BF16 累加下的 WY kernel 都只改舍入，不改变 exact pass 的 argmax。

**直觉五：结构化的记忆让复用精确。** 记忆条目要有 code delta + 依赖 + 正确性契约，能「应用到 stock 精确复现源系统」，否则不算。

### 环节 5：具体方法与完整流程示例

以 Qwen3.8-27B + DFlash2 + H100 + 单请求 三轮演化为例：

**Round 1**：Phase 0 的 ceiling 为 2.57×（τ 1.83× / overhead 1.01× / kernel 1.39×）→ 最大因子是 τ。Phase 1 开方向：best-first tree（16 位置草拟、32 节点树、深度 15；GDN 逐根路径重算状态，WY kernel 把 verify 从 1485 μs 打到 542 μs）。结果 184 → 270 tokens/s。

**Round 2**：重测 ceiling 1.95×（τ 1.34× / step-cost 1.45×）→ 最大因子变成 step cost（权重读取占 80%）。开方向：W12（12-bit 权重，128×64 tile，stream-K GEMM）。三轮 promotion：W12 1.076×、W12 pipeline tuning 1.063× 等。配 certified LM head（878→482 μs）。

**Round 3**：W12 单 pass 步时比 byte floor 高 25%，树上也没空间 → 打破 ceiling 的假设（每 pass 一次草拟）：TLV —— Q pass（读 8-bit view，11.5 ms）先查树，exact pass（14.9 ms）验证 32 节点树；每次 exact pass 的 token 从 6.16 到 11.67。→ 416 tokens/s。

**一条链下来**：184 → 270 → 416 tokens/s；sealed 2.13× over stock。

### 环节 6：核心数学推导

- **式 (1)**：DSpark 的 Markov head 给相邻 token 打分 @@MI5c656c6c5f73287929203d205c6d617468726d7b626173657d5f73287929202b205c6c616e676c6520575f315b785f7b732d317d5d2c20575f325b795d5c72616e676c65@@ —— 意味着树必须按「父节点」条件打分，否则分数就错。
- **式 (2)**：GDN 的递归状态更新是 rank-one 的；沿一条根的路径重算即可，不必按节点存快照（N=24 时要 18 GB）。WY kernel 把链上 rank-one 更新变矩阵乘（3 个 BF16 段精确表示 24 位尾数），误差 ≤1 BF16 ulp。
- **式 (3)**：@@MI53284e293d5c746175284e292f63284e29@@ 把加速拆成「每步接受多少 token」与「每步多贵」。
- **式 (4)**：ceiling 的三个因子——token、kernel、overhead；在 Phase 0 用录下来的 lattice 与 profile 计算。
- **W12 的编码**：窗口 @@MI5b455f6e2d31352c20455f6e5d@@ 内：符号 1 位 + 指数偏移 4 位 + 尾数 7 位 = 12 bit；窗口外 escape。平均 12.01–12.02 bit/weight。
- **Token forcing 的规则**：rate rule（mismatch 率比 stock 高 0.5pp 以上，95% 置信）；event rule（margin > 2δ 的 mismatch 频率的检验）；δ = 首次偏离 AR 的最大 margin 向上取整到 1/8。

### 环节 7：实验设计（问题 → 实验 → 答案）

| 问题 | 实验 | 答案 |
| --- | --- | --- |
| 单请求能到多少？ | 表 1 / 图 1 | 相对 AR 8.86–9.41× on H100，10.63–10.87× on RTX PRO 6000；stock 3.74–4.69× |
| batching 能到多少？ | 表 2 | FP8 Qwen3.8-27B：1.85×（DFlash2）/1.94×（DSpark）over stock；over AR 3.90× / 3.93× |
| 相对更强的基线呢？ | §5.1 / §5.2 | H100 单请求比 DDTree 快 1.84×（DDTree 4.82× over AR） |
| 机制是否靠 discovery 而不是运气？ | §6.1 图 8 | 三轮：τ→权重字节→步的单位；单 agent 基线只到 1.34×（SpecPilot 2.13×） |
| token forcing 真能识破作弊？ | §6.2 图 4 | 注入 logit bias 的故障系统 2.0%/2.4% mismatch，192/191 of 200 事件无法解释，被拒；准确率看不出 |
| W12 是否通用？ | §6.3 图 9 | AR 解码 1.19–1.28×；weights −14–22%；KV pool 2.0–2.5×；GEMM 胜 cuBLAS 1.17–1.47× |
| 树到底带来多少？ | §6.4 图 10 | τ 4.25 → 5.38（32 节点）→ 5.85（16 位置 lattice 32 节点）→ 6.25（63 节点） |
| 机制是否跨 deployment 迁移？ | §5.3 | RTX PRO 6000（2.44×）、DSpark、EAGLE-3（3.11×）、Muse-Glimmer（2.21×）均受益 |

### 环节 8：核心要点

- SpecPilot = cost model（ceiling 三因子）+ 并行 agent + controller（paired runs 显著性）+ token forcing（统计校验）+ structured memory。
- ceiling 的假设可以（也应该）被打破——TLV 就打破了「每次草拟一次 exact pass」并超过原 ceiling。
- W12：12-bit 权重、逐位无损，GEMM 在寄存器里解码，在 1–32 行上普遍胜过 cuBLAS；LM head 用 Cauchy–Schwarz 误差界做「认证」。
- 树验证：hybrid target 不用快照，沿根路径重算 GDN 状态（WY kernel）。
- 结果：单请求 10.87×、batching 3.93× over AR；13 轮 164 小时/530 GPU-h、486 改、54 promote。

### 环节 9：最脆弱的假设

- **ceiling 的估计是否准**：ceiling 依赖 byte floor 的定义（60% 峰值算力 / 90% 峰值带宽）和「draft once」等假设——估得偏大偏小都会误导方向选择。
- **token forcing 的统计阈值**：Δ 取 1/8、rate rule 的 0.5pp、event rule 的 2δ，都是经验设定；换模型/换引擎是否仍适用，论文只在两个模型上做了注入故障。
- **agent 能力依赖**：agents 是 Claude Opus 5.5 + Claude Code（不在开源范围），其他人是否能复现同样的循环？
- **「Lossless」只保证输出「数学上」等价于 target 的贪心解码**——而 stock 本身就不是与 AR 逐位一致的（浮点求和顺序），这给滥用留了灰色空间（token forcing 正是为此）。
- **W12 的 escape 率与模型相关**：在八种稠密模型上都低（~7e-5），但如果换到别的结构（例如稀疏/混合精度模型），窗口与 escape 假设可能不成立。

### 环节 10：一周时间能做的最小复现

- **环境**：单块 H100（或 RTX）上 SGLang + 一个 drafter（DFlash2 或 DSpark 开源即可）+ 一个 target（Qwen 系列）。
- **第 1 步**：复现 §3.1 的 cost model：测 @@MI5c746175@@（exact replay）、@@MI545f5c746578747b737465707d@@、@@MI545f5c746578747b41527d@@，算 ceiling 的三个因子 → 确认哪个是最大缺口（不写 agent 也能验证）。
- **第 2 步**：写一个最小版的 token forcing（teacher-forced scorer + mismatch 率 + margin 阈值），用注入 logit bias 的故障系统练手。
- **第 3 步**：做 W12 原型：选窗口、编码、写寄存器解码的 GEMM —— 对比 cuBLAS 的延迟；如难，就做 best-first tree 的部分（exact replay 里比较 τ）。
- **第 4 步**：把这些挂在一个 log 驱动的 mini agent 上（列方向、执行、paired run 计时）——不必用 Claude，简单脚本循环也行。

### 环节 11：如果反对它，怎么设计反例

- **控制「算力预算」**：SpecPilot 的 round 用 164 小时/530 GPU-h 的 agent 计算，比手工调优多得多——应该和「人专门调同样时间」的对照比。
- **质疑 token forcing 的漏检**：构造「mismatch 率与 stock 同、但确实改变输出分布」的故障（例如只在少见 token 上偏置），看是否掉进统计盲区。
- **质疑 ceiling 的三因子是否穷尽**：加一个 ceiling 里没有的维度（例如调度/通信），看系统是否会「在很小的因子上刷到 1.1×，但整体仍离理论上限很远」。
- **质疑泛化**：只用两品牌 GPU（H100、RTX PRO 6000）和四个模型（其中两个 Qwen）；换完全不同的架构（如 MoE）或 AMD GPU，机制是否还迁移。
- **质疑 lossless 的定义**：虽然「与 exact pass 的 argmax 一致」，但 stock 与 AR 本来就有 0.232 nats 的差异——「算 lossless」是否在为数值捷径开口子。

### 环节 12：后续研究想法

- **把 ceiling / cost model 做成通用分析工具**：不只在推测解码，也可度量任意 kernel 优化离 byte floor 多远。
- **把 token forcing 推广为通用的 LLM 系统回归 / 防作弊检验**：这类「统计等输出」的检查对任何优化都有价值。
- **让 agent 自己学 cost model**：ceiling 的定义目前是人写的（三因子 + byte floor 阈值），能否让 agent 学会定义更好的 ceiling。
- **W12 的进一步压缩**：11-bit 变体解码慢 3× 被关；能否找「更便宜解码的更低位宽」（例如用查找表/共享指数）。
- **TLV 的更进一步**：两级验证能一直加层级吗？论文说三级验证 −2 to −12%——层级数是否与模型/带宽有关。
- **跨模型复用/dispatch**：记忆条目共 140 条、每条最小依赖——能否形成「模型-硬件-机制」的推荐系统。

### 如何复现

- 项目页：Specpilot-Project-Page；代码：SpecPilot（论文页脚给出的链接）。
- arXiv：https://arxiv.org/abs/2611.02501
- 关键设置：SGLang v0.5.20（frozen）、H100 SXM5 / RTX PRO 6000（sm_120）、agents 为 Claude Opus 5.5 in Claude Code；评测用 GSM8K、MATH500、HumanEval、MBPP、MT-Bench 贪心解码。

## 参考与来源

**论文**

- SpecPilot: Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding（arXiv 2611.02501）：https://arxiv.org/abs/2611.02501

**论文引用的主要工作**

- Speculative decoding：Leviathan et al. (2023)；Chen et al. (2023)
- Drafters：EAGLE-3（Li et al., 2025）、DFlash（Chen et al., 2026）、DFlash2（Inco AI, 2026）、DSpark（Xin Cheng et al., 2026）
- Draft trees：Medusa、Sequoia、EAGLE-2、DDTree（Rinzel & Romano, 2026）、CaDDTree、OPT-Tree、TreeWY
- Agentic optimizers：AlphaEvolve（Novikov et al., 2025）、ADRS（Cheng et al., 2025）、FunSearch、KernelBench、CUDA-L1
- Speculation with batching：TurboSpec、MagicDec、D-cut
- Lossless compression：ZipNN、DFloat11、ZipServ、Unweight
