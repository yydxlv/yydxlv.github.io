---
title: "HarnessRL：通过与策略协同演化的即时训练 harness 实现开放式强化学习"
date: 2026-12-30 22:00:00
categories: ["论文精读"]
tags: ["HarnessRL", "强化学习", "Rubric 奖励", "LLM 后训练", "ICLR 2027"]
mathjax: true
updated: 2026-12-30 22:00:00
---
<!-- -->

<!--more-->

<span id="no-heading-num" hidden></span>

<p class="en-title">HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL</p>

<p class="anames">Xiaoqiang Wang<sup>∗</sup>　Ting-En Lin　Yuchuan Wu　Pinyi Zhang　Caixin Kang　Ling Li　Bingxue Qiu　Jieping Ye　Yongbin Li<sup>†</sup>　Bang Liu<sup>†</sup></p>
<p class="affil">阿里巴巴通义（Alibaba Token Hub, Alibaba Group）　蒙特利尔大学（Université de Montréal）　Mila - Quebec AI Institute</p>
<p class="footnote">
<sup>∗</sup>该工作在阿里巴巴 Token Hub 实习期间完成。<br>
<sup>†</sup>通讯作者。<br>
<sup>1</sup>代码与数据见 <a href="https://github.com/Tongyi-ConvAI/Qwen-Character/tree/main/HarnessRL">https://github.com/Tongyi-ConvAI/Qwen-Character/tree/main/HarnessRL</a>。
</p>
<p class="meta">预印本：arXiv:2610.26426v1 [cs.CL]　2026 年 10 月 19 日（共 21 页）　会议：ICLR 2027 录用（据官方代码仓库 README，2026 年 12 月更新）</p>

<details class="translation-note">
<summary>译注：本文的版本说明与术语约定</summary>
<p><strong>（1）文献身份。</strong>源文件为 <code>HarnessRL.pdf</code>（21 页，PDF 元信息标题 <em>HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL</em>），作者 10 人，单位为阿里巴巴 Token Hub、蒙特利尔大学与 Mila，arXiv 编号 <code>2610.26426v1</code>（2026-10-19）。全文含正文 5 节、致谢与参考文献，<strong>没有附录</strong>；第 14–21 页均为参考文献。</p>
<p><strong>（2）标题译法。</strong>原文 <em>Co-Evolving Policies with a Just-in-Time Training Harness</em> 中，harness 指一套随策略一起演化、用于调控强化学习内循环的训练侧配置。该词在本文中是一个被定义出来的术语，直译（马具、挽具、测试夹具）都会偏离原意，故全篇保留英文 harness，首次出现处给出说明；<em>just-in-time</em> 译作「即时」，与原文缩写 JIT 对应。</p>
<p><strong>（3）四类准则标签。</strong>论文用等宽字体标记单个准则（或任务）的四种状态：<code>blind</code>（盲区：全员不满足、无奖励对比）、<code>saturated</code>（饱和：全员满足、无区分度）、<code>spurious</code>（虚假：分数拉开了但与真实质量不符）、<code>agree</code>（一致：奖励排序与神谕排序相符）。正文保留英文标签，首次出现时给出中文释义，此后不再重复。</p>
<p><strong>（4）术语与译法约定。</strong>完整的中英对照见文末术语对照。要点：<em>rubric</em> 译「评分标准」，<em>criterion / criteria</em> 译「准则」，二者在原文中是一对上下位概念（一份 rubric 由若干条 criterion 组成及其权重构成）；<em>rollout</em> 译「rollout」并保留英文；<em>judge</em> 译「评判模型」；<em>oracle judge</em> 译「神谕评判模型」；<em>attributor / proposer / critic</em> 译「归因器 / 提议器 / 批评器」；<em>actor arm</em>（实验分支）译「实验组」；<em>seed</em>（随机种子）与 <em>seed rubric</em>（种子评分标准）按上下文区分。</p>
<p><strong>（5）公式。</strong>行内与块级公式均由 MathJax 渲染；编号公式 (1)–(5) 保持原编号，正文中的「式 (n)」交叉引用与原文一致。原文中没有以公式形式给出的上下标已按原文排版还原。</p>
<p><strong>（6）图表。</strong>6 张插图均取自 PDF 原图，图内英文按用户要求<strong>保留原样</strong>，并在每张图下以折叠区给出「图内文字对照（英文原文 → 中文）」。3 张表格按原表结构重排为 HTML 表，数值逐格与原表核对，加粗＝最优、下划线＝次优、绿色括注＝相对最强基线的领先幅度（与原表图例一致）。</p>
<p><strong>（7）参考文献。</strong>正文引用保留原文的作者–年份格式（如 Guan et al., 2026），文末参考文献条目保留英文原文，不做翻译，便于检索核对。</p>
</details>

## 摘要

<p>基于评分标准的强化学习（rubric-based RL）用自然语言准则作为奖励，来训练面向开放式生成的策略；但随着训练推进，这些奖励会变得失效。我们识别出两种失效模式。在<strong>无判别力</strong>的奖励下，由于探索不足，或任务难度与策略能力不匹配，分数会坍缩到一致偏低或一致偏高的值。在<strong>虚假</strong>奖励下，更高的分数并不对应更好的回答。两者反映的是同一件事：策略在演化，而任务采样、探索与评估却保持不变。我们提出 <strong>HarnessRL</strong>，一个训练时 harness：它通过任务采样、rollout 引导与评分准则三个接口与策略协同演化。HarnessRL 维护一份训练时记忆，harness 演化器从中检索任务内历史与跨任务证据；借助这些证据，演化器把每一次奖励失效归因到能够通过更新加以解决的那个接口。随后它运行一个提议器与即时批评器（just-in-time critic）循环——批评器只在测出候选更新对当前冻结策略的影响之后才接受该更新，被拒绝的候选则退回修改。我们还整理了 <strong>Rubric-Mix-10k</strong>，一个覆盖医学、科学、写作、角色扮演与指令遵循五个领域的开放式强化学习训练与评测套件。在 Rubric-Mix-10k 上，HarnessRL 在 4B 与 9B 两个模型规模上都比最强基线高出 2.8 至 3.1 分，并把到达最佳检查点所需的训练步数几乎减半。<sup>1</sup></p>

## 1　引言

<p>带可验证奖励的强化学习（RLVR）（Lightman et al., 2024; Lambert et al., 2025; Guo et al., 2025）已经成为大语言模型（LLM）后训练的标准做法（Ouyang et al., 2022; Bai et al., 2022; Grattafiori et al., 2024; Yang et al., 2025; DeepSeek-AI, 2026），并在数学推理（Shao et al., 2024; OpenAI et al., 2024; Wang et al., 2026d）、代码生成（Pan et al., 2025; Jain et al., 2025; Deng et al., 2026）以及智能体任务（Wang &amp; Liu, 2025; Jin et al., 2025; Liu et al., 2025b; Yang et al., 2026; Falck et al., 2026）上带来了提升。然而，开放式角色扮演（Wang et al., 2024a; Wang et al., 2025b; Kang et al., 2026）、长文本写作（Wu et al., 2025; Bai et al., 2025）与社会推理（Zhou et al., 2024; Kang et al., 2025; Gong et al., 2026b）缺少基于规则的验证器，因为这类任务没有唯一正确的答案，质量是多维的（Wang et al., 2024b; Shan &amp; Shao, 2026），而且往往带有主观性。以评分标准作为奖励（rubrics as rewards）（Gunjal et al., 2026; Huang et al., 2025; Viswanathan et al., 2025; Liu et al., 2026）为这类任务提供了奖励：它把质量拆解成由 LLM 评判的自然语言准则（Li et al., 2026b; Chen et al., 2026b）。</p>

<figure class="fig-block">
<img src="/images/harnessrl/fig1.webp" alt="图 1" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 1</span>Qwen3.5-4B 在 <code>Rubric-Mix-10k</code> 上做 GRPO 时出现的评分标准奖励失效，以及 HarnessRL 中由 harness 控制的强化学习训练：单个准则的失效类别（左上），各失效类别的占比，以及留出任务上 GRPO 的训练奖励与神谕质量对比（左下），由 harness @@MI5c6c65667428705f7b747d2c20675f7b747d2c20635f7b747d5c726967687429@@ 控制的强化学习训练（右）。@@MI53@@ 表示评判模型给出的二值准则得分，@@MI51@@ 表示 rollout 的神谕排序。</figcaption>
<details class="fig-text">
<summary>图 1 内文字对照（英文原文 → 中文）</summary>
<p><strong>左上：单个准则的三类失效（上排 S 为评判模型给出的二值得分，下排 Q 为神谕排序；✓ 通过、✗ 未通过，y1–y4 为同组四条 rollout）</strong></p>
<ul>
<li>blind → 盲区：S 四条全为 ✗，Q 为 ✓ ✗ ✓ ✗，奖励无区分</li>
<li>saturated → 饱和：S 四条全为 ✓，Q 为 ✓ ✗ ✓ ✗，奖励同样无区分</li>
<li>spurious → 虚假：S 为 ✓ ✗ ✓ ✗，Q 为 ✗ ✓ ✗ ✓，两者方向相反</li>
</ul>
<p><strong>左下：失效类别占比（纵轴 Pairs (%) → 回答对占比，横轴 Training step → 训练步，0–500）</strong></p>
<ul>
<li>spurious 34.0 → 虚假 34.0%；saturated 15.6 → 饱和 15.6%；blind 12.0 → 盲区 12.0%</li>
</ul>
<p><strong>中下：训练奖励与神谕质量（纵轴 Score → 得分，45–65；横轴 0–500）</strong></p>
<ul>
<li>Training reward → 训练奖励（棕线，持续上升）；Oracle quality → 神谕质量（绿线，约第 200 步见顶后回落，峰值处有圆点标记）</li>
</ul>
<p><strong>右：RL Loop → 强化学习循环</strong></p>
<ul>
<li>上排：Task Input x → 任务输入 x；Policy → 策略；Rollout → rollout；Rubric c → 评分标准 c；Judge R → 评判模型 R；Reward r(x,y,c) → 奖励；Update Policy → 更新策略</li>
<li>中排：x ~ Cat(p_t) → 任务按采样分布抽取；y ~ π_θ(·|x,g_t) → rollout 按策略在引导下生成；c = c_t → 评分标准取当前值；Update Harness → 更新 harness</li>
<li>下排：Harness H → harness ℋ，含 Task Sampling → 任务采样、Rollout Guidance → rollout 引导、Rubric → 评分标准</li>
<li>最下：Memory M → 记忆 ℳ，三行 Rollout history → rollout 历史、Rubric history → 评分标准历史、Training dynamics → 训练动态；Harness Evolver E → harness 演化器 ℰ，三角色 Attributor → 归因器、Proposer → 提议器、JIT Critic → 即时批评器</li>
</ul>
</details>
</figure>

<p>然而，随着训练推进，评分标准给出的奖励可能变得不可靠。策略会利用表层线索——例如开篇的奉承，以及结尾声称所有要求都已满足（Huang et al., 2025; Wang et al., 2026e）——把评分标准上的分数抬高，而回答质量却停滞不前。固定的评分标准可能区分不出有用的行为，而同策略 rollout 又可能采样不到那些应当被奖励的行为。近期方法要么演化评分标准（Guan et al., 2026; Wu et al., 2026a; Wang et al., 2026a），要么使用带特权信息的 rollout 引导（Zhou et al., 2025; Xia et al., 2026; Agrawal et al., 2026）来促进探索。这些方法各自调整评分标准或 rollout 引导，都没有先诊断奖励为何失效；而单独调整其中任意一个，都可能把失效推到训练的另一处。帮助策略满足固定评分标准的引导会让准则饱和，而饱和的 rollout 组不携带任何优势（Yu et al., 2026b）。反过来，在没有引导的情况下收紧评分标准，则可能把准则推到策略能力所不及的位置，在那里准则给不出任何学习信号（Sundaram et al., 2026）。</p>

<p>评分标准奖励的失效分为两种模式。<strong>无判别力</strong>的奖励坍缩为一致偏低或一致偏高的分数，也就是 <code>blind</code> 或 <code>saturated</code>，rollout 组内几乎不剩相对学习信号。<strong>有判别力但虚假</strong>的奖励，也就是 <code>spurious</code>，仍在区分不同回答，但它所诱导的偏好与回答质量并不一致。我们用神谕评判模型（oracle judge）给出的神谕排序来衡量质量：它是一个更强的 LLM 评判器，在每个领域内按一条质量准则对组内回答做两两比较（第 3 节）。在一次基于评分标准的 GRPO（Shao et al., 2024）运行中，这两类失效占全部回答对的 @@MI36312e365c25@@（图 1）。其中 @@MI32372e365c25@@ 的回答对不提供可用的对比，另有 @@MI33342e305c25@@ 虽然提供了对比，但对比方向并不稳定地跟踪质量——包括 @@MI31392e385c25@@ 是奖励把顺序排反了。可见，直接优化观察到的评分标准奖励，带来的学习信号可能无效，甚至具有误导性。</p>

<p>三类失效对应训练中不同部分的更新：<code>blind</code> 准则对应 rollout 引导，<code>saturated</code> 任务对应任务采样，<code>spurious</code> 准则对应评分标准。为此我们提出 <strong>HarnessRL</strong>，它把任务采样、rollout 引导与评分准则当作一个<strong>训练时 harness</strong> @@MI5c6d61746863616c7b487d@@ 的三个接口，让它们与策略协同演化。HarnessRL 把采样重新分配到仍有可用学习信号的任务上；在探索不足时注入 rollout 引导，并随着训练推进逐步撤回；同时演化评分准则，纠正粗糙、饱和或虚假的奖励。</p>

<p>@@MI5c6d61746863616c7b487d@@ 使用一份<strong>训练时记忆</strong> @@MI5c6d61746863616c7b4d7d@@，记录 rollout，采样、rollout 与评分标准的更新，以及这些更新的结果。harness 演化器 @@MI5c6d61746863616c7b457d@@ 从这份记忆中检索两类证据：任务内历史，用来发现反复出现的失效并追踪先前更新的效果；跨任务证据，用来在任务之间迁移样例。基于这些证据，它把每一次奖励失效归因到能够通过更新加以解决的那个接口，然后运行一个提议器（proposer）与即时（just-in-time, JIT）批评器（critic）构成的循环。批评器只有在测出候选更新对当前冻结策略的影响之后才接受该更新；对 rollout 更新或评分标准更新，只有当这一影响落在对应接口经校准的接受区间内才接受。被拒绝的更新连同其测量结果一起退回提议器；若没有任何更新得到支持，提议器就给出 <code>noop</code>。</p>

<p>我们还整理了 <code>Rubric-Mix-10k</code>，用于医学、科学、写作、角色扮演与指令遵循五类任务的训练，以及域内留出集与分布外（OOD）评测。在 <code>Rubric-Mix-10k</code> 上，用 HarnessRL 训练的 Qwen3.5-4B（Qwen Team, 2026）域内得分 @@MI36342e35@@、OOD 得分 @@MI34392e38@@，比最强基线分别高 @@MI332e30@@ 分和 @@MI322e38@@ 分。换成 Qwen3.5-9B，优势为域内 @@MI322e39@@ 分、OOD @@MI332e31@@ 分。训练结束时，HarnessRL 的奖励–神谕一致率为 @@MI34382e395c25@@，GRPO 为 @@MI33382e345c25@@。此外，HarnessRL 到达最佳 OOD 检查点所用的步数少于所有自适应训练基线。</p>

<figure class="fig-block">
<img src="/images/harnessrl/fig2.webp" alt="图 2" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 2</span>HarnessRL 在一个以训练时 harness @@MI5c6d61746863616c7b487d7b7d5f7b747d3d28705f7b747d2c675f7b747d2c635f7b747d29@@ 为条件的强化学习循环中运行，三个分量分别控制任务采样、rollout 引导与评分标准。harness 与策略协同演化：它从训练时记忆 @@MI5c6d61746863616c7b4d7d5f7b747d@@ 中检索证据、对失效做归因，并由提议器与即时批评器构成的循环反复精修。</figcaption>
<details class="fig-text">
<summary>图 2 内文字对照（英文原文 → 中文）</summary>
<p><strong>左上：Harness ℋ_t → 第 t 步的 harness</strong></p>
<ul>
<li>Task query x (w_t^0 = 1.0) → 任务查询 x，初始权重 1.0；Write a 200-word opening for an essay about a city changing faster than the people who live in it. → 写一篇 200 词的文章开头，主题是一座城市的变化快于居住其中的人。</li>
<li>Rubric c_t → 评分标准：C1 +4 About 200 words, reads as an opening. → C1 +4 约 200 词，读起来像文章开头；C2 +3 Grounds change in a specific person, place, or object. → C2 +3 把「变化」落到具体的人、地点或物件上；C3 +4 Uses concrete sensory detail. → C3 +4 使用具体的感官细节；C4 +2 Closing returns to things introduced at the opening. → C4 +2 结尾回到开头引入的事物。</li>
<li>Rollout Guidance g_t: None → rollout 引导：无</li>
</ul>
<p><strong>中上：Policy π_θ Rollout → 策略 rollout（三条回答摘录及其在 C1–C4 上的通过格）</strong></p>
<ul>
<li>y1: Gleaming towers of glass and steel rise against a shimmering sky. → 玻璃与钢铁的塔楼闪闪发亮，耸立在泛着微光的天空下。</li>
<li>y2: The laundrette on Cantrell R. closed in March. Mrs Oyelaran ... → 坎特雷尔路上的自助洗衣店三月关了门。奥耶拉兰太太……</li>
<li>y3: The 31 bus is fuller than it was. People travel further for work ... → 31 路公交比过去更挤了。人们去更远的地方上班……</li>
</ul>
<p><strong>右上：Harness Memory ℳ_t → harness 记忆，三行 &lt;rollout history&gt; → rollout 历史、&lt;rubric history&gt; → 评分标准历史、&lt;training dynamics&gt; → 训练动态；Retrieve Evidence → 检索证据</strong></p>
<p><strong>下排左：Harness Evidence E_t → harness 证据</strong></p>
<ul>
<li>Time-index evidence → 时间索引证据：C1: 8/8 satisfied in the previous record → C1 在上一条记录中 8/8 满足；C4: 0/8 satisfied since introduced → C4 自引入以来 0/8 满足</li>
<li>Semantics-index evidence → 语义索引证据：⟨index⟩: Criterion C4 → 检索到的准则为 C4；⟨match⟩ (Similarity 0.87): End by returning to a concrete image or object. → 匹配项（相似度 0.87）：以回到某个具体意象或物件收尾；⟨source task⟩: Write a vignette about a commuter noticing a familiar route change. → 源任务：写一则小品文，一位通勤者注意到熟悉的路线变了；⟨positive⟩: Opens on the 31 bus … closes on the same bus, now fuller. → 正例：以 31 路公交开篇……以同一路公交收尾，车更挤了；⟨negative⟩: Opens on the skyline … closes on a village. → 反例：以天际线开篇……以一座村庄收尾</li>
</ul>
<p><strong>下排中：Harness Attributor → harness 归因器（⟨critique⟩ → ⟨attribute⟩，由批评结果得到归因）</strong></p>
<ul>
<li>C1 met by all 8 rollouts for 2 consecutive steps → ⟨saturated⟩ → C1 连续两步被全部 8 条 rollout 满足，标为饱和</li>
<li>C3 splits the group on adjective density, not on named object. → ⟨spurious⟩ → C3 把这一组区分开靠的是形容词密度，而非点名的物件，标为虚假</li>
<li>C4 fails to link closing to opening since introduced → ⟨blind⟩ → C4 自引入以来一直接不上开头与结尾，标为盲区</li>
</ul>
<p><strong>下排中：Harness Proposer → harness 提议器（两轮 Rationale → 理由，与候选 Candidate ℋ̃_t+1 → 下一 harness 候选）</strong></p>
<ul>
<li>第一轮：(task sampling) C1 saturated, reweight to γ1 → 任务采样：C1 饱和，按 γ1 降权；(rollout guidance) add ⟨critique⟩ only on C4 → rollout 引导：仅在 C4 上加入 〈critique〉；(rubric update) Split C3 into C3-a and C3-b → 评分标准更新：把 C3 拆成 C3-a 与 C3-b</li>
<li>候选：w̃ = 0.61 → 权重降到 0.61；g̃ = ⟨critique⟩；c̃ = {C1, C2, C3-a, C3-b, C4}；C3-a · +2 Sensory detail tied to one named object → C3-a · +2 与某个被点名的物件绑定的感官细节；C3-b · +4 The named detail conveys the change → C3-b · +4 被点名的细节要体现「变化」</li>
<li>第二轮：C1 saturated, reweight to γ1 → C1 饱和，按 γ1 降权；add ⟨reference⟩ ⟨critique⟩ on C4 → 在 C4 上同时加入 〈reference〉 与 〈critique〉；C3 over-weighted, reweight C3 +3 → C3 权重过高，把 C3 调到 +3</li>
<li>候选：w̃ = 0.61；g̃ = {⟨reference⟩, ⟨critique⟩}；c̃ = {C1, C2, C3(+3), C4}</li>
</ul>
<p><strong>下排左：Just-in-time (JIT) Critic → 即时批评器；JIT diff ℋ̃_t+1 vs ℋ_t → 候选与当前 harness 的差异；Re-Propose → 重新提议；Harness Evolver ℰ → harness 演化器；Update ℋ_t+1 → 得到下一 harness</strong></p>
<ul>
<li>接受区间：ε^g_low, ε^g_high 与 Δ_c 的区间 [10.2, 28.0]、[3.1, 28.0] → 分别为 10.2–28.0 分与 3.1–28.0 分</li>
<li>第一轮：Δw = +21.4 &gt; 0 → accept w → 采样：接受；Δg = +13.5 ∈ [ε_low, ε_high] → accept g → rollout 引导：接受；Δc = +4.0 ∈ [ε_c_low, ε_c_high] → accept c → 评分标准：接受</li>
<li>第二轮：Δw = +21.4 &gt; 0 → accept w → 采样：接受；Δg = +31.7 &gt; ε^g_high → reject g, too strong → rollout 引导：拒绝，过强；Δc = −0.4 &lt; 0 → reject c, ineffective → 评分标准：拒绝，无效</li>
</ul>
</details>
</figure>

## 2　HarnessRL

<p>HarnessRL 在标准 RL 循环之外增加一个自适应的训练时 harness @@MI5c6d61746863616c7b487d5f7b747d3d28705f7b747d2c675f7b747d2c635f7b747d29@@，由它控制三个接口（图 2）。采样接口 @@MI705f7b747d@@ 在固定的任务库 @@MI5c6d61746863616c7b447d@@ 上分配概率，偏向仍有可用学习信号的任务。rollout 接口 @@MI675f7b747d@@ 在策略够不到可获奖励的回答时注入带特权信息的引导，并在策略变强后撤回。评分标准接口 @@MI635f7b747d@@ 规定固定的评判模型据以给每条回答打分的准则。</p>

<p>随着策略学习，HarnessRL 分两步调整 @@MI5c6d61746863616c7b487d@@。第一步是失效归因：为每次奖励失效指定一个类别，并把它交给能够通过更新解决问题的接口。第二步是测量式干预：只有在测出候选更新对当前冻结策略的影响之后，才接受它。harness 记忆 @@MI5c6d61746863616c7b4d7d@@ 为这两步提供证据。在 harness 演化器 @@MI5c6d61746863616c7b457d@@ 中，归因器负责贴标签，提议器构造候选更新，即时批评器负责测量并决定接受或拒绝。被接受的更新组成 @@MI5c6d61746863616c7b487d5f7b742b317d@@。</p>

### 2.1　受 harness 控制的强化学习训练

<p>在第 @@MI74@@ 步，harness @@MI5c6d61746863616c7b487d5f7b747d3d285c626f6c6473796d626f6c7b705f7b747d7d2c5c626f6c6473796d626f6c7b675f7b747d7d2c5c626f6c6473796d626f6c7b635f7b747d7d29@@ 通过任务采样、rollout 引导与评分准则来调控内层 RL 循环。设训练任务库为 @@MI5c6d61746863616c7b447d3d5c7b785f7b697d5c7d5f7b693d317d5e7b4e7d@@，当前策略为 @@MI5c70695f7b5c74686574615f7b747d7d@@。每一步从 @@MI5c626f6c6473796d626f6c7b705f7b747d7d@@ 中抽取 @@MI353132@@ 个任务。由于 harness 演化器对每次抽取独立分析，我们只跟踪下标 @@MI69@@，并记 @@MI785f7b747d3d785f7b697d@@。策略采样得到 @@MI595f7b747d3d5c7b795f7b747d5e7b286a297d5c7d5f7b6a3d317d5e7b4a7d@@，固定的评判模型 @@MI52@@ 按当前评分标准的 @@MI4b5f7b747d@@ 条准则 @@MI715f7b742c6d7d@@ 给每条 rollout 打分：</p>

<div class="math-block">
$$
x_{t}\sim\operatorname{Cat}(\boldsymbol{p_{t}}),\qquad y_{t}^{(j)}\sim\pi_{\theta_{t}}(\cdot\mid x_{t},\boldsymbol{g_{t}}),\qquad s_{t,m}^{(j)}=R\bigl(x_{t},y_{t}^{(j)},q_{t,m}\bigr),\quad j=1,\ldots,J. \tag{1}
$$
</div>

<p><strong>采样接口。</strong>策略已经饱和的任务提供不了多少学习信号，因此采样接口把概率重新分配到仍然有用的任务上（Chen et al., 2026d; Zeng et al., 2026）。我们用非负的任务权重参数化 @@MI5c626f6c6473796d626f6c7b705f7b747d7d@@：@@MI705f7b747d5e7b697d3d775f7b747d5e7b697d2f5c73756d5f7b5c656c6c3d317d5e7b4e7d775f7b747d5e7b5c656c6c7d@@，于是 @@MI5c6f70657261746f726e616d657b4361747d285c626f6c6473796d626f6c7b705f7b747d7d29@@ 以概率 @@MI705f7b747d5e7b697d@@ 选中 @@MI785f7b697d@@。harness 演化器根据该任务的训练动态设定 @@MI775f7b747d5e7b697d@@。由于单纯重新分配会改变优化目标，每次抽取都携带 @@MI755f7b747d3d312f284e705f7b747d5e7b697d29@@，即优先经验回放（Schaul et al., 2016）中的重要性采样修正。这样每个任务在原始均匀分布下的期望贡献保持不变，加权只改变它的采样频率。</p>

<p><strong>Rollout 接口。</strong>当策略还够不到可获奖励的回答时，正奖励很稀少。在脚手架式 RL 探索（Yu et al., 2026b; Zhou et al., 2025）的基础上，rollout 接口用带特权信息的引导来调控探索。对每个任务，@@MI5c626f6c6473796d626f6c7b675f7b747d7d5c73756273657465715c7b665f7b317d2c665f7b327d2c665f7b337d5c7d@@ 给出挂载在 @@MI785f7b747d@@ 之后、按索引顺序排列的引导字段，其中 @@MI665f7b317d@@、@@MI665f7b327d@@、@@MI665f7b337d@@ 依次是 <code>&lt;criterion&gt;</code>、<code>&lt;reference&gt;</code> 与 <code>&lt;critique&gt;</code> 三种字段。<code>&lt;criterion&gt;</code> 字段陈述一条约束，它由目标准则改写而来，若有可用的先例，则取自早先满足过该准则的行为。<code>&lt;reference&gt;</code> 字段保存正例与反例回答，取自该任务的历史，或取自带有匹配准则的供体任务。<code>&lt;critique&gt;</code> 字段记录上一组 rollout 的不足之处。初始 harness @@MI5c6d61746863616c7b487d7b7d5f7b307d@@ 不挂载任何字段。演化器为每个任务选择字段，并在策略内化所演示的行为后将其撤回。另有一条时间表在训练结束前移除全部剩余字段，因此评测时 @@MI5c626f6c6473796d626f6c7b675f7b747d7d3d5c656d707479736574@@。</p>

<p><strong>评分标准接口。</strong>固定的评分标准可能奖励与回答质量无关的表层线索，从而产生 <code>spurious</code> 准则。评分标准接口 @@MI5c626f6c6473796d626f6c7b635f7b747d7d3d5c7b28715f7b742c6d7d2c5c6c616d6264615f7b742c6d7d295c7d5f7b6d3d317d5e7b4b5f7b747d7d@@ 是一组带权重的自然语言准则，其中 @@MI715f7b742c6d7d@@ 是第 @@MI6d@@ 条准则，@@MI5c6c616d6264615f7b742c6d7d5c6e65712030@@ 是它的带符号权重。评判模型 @@MI52@@ 独立评估每条准则，得到二值得分 @@MI735f7b742c6d7d5e7b286a297d@@，构成 @@MI4b5f7b747d5c74696d6573204a@@ 矩阵 @@MI535f7b747d@@，供 harness 归因器读取。各权重给出奖励 @@MI725f7b747d5e7b286a297d3d5c73756d5f7b6d7d5c6c616d6264615f7b742c6d7d5c2c735f7b742c6d7d5e7b286a297d5c2c2f5c2c5c73756d5f7b6d7d5c6d6178285c6c616d6264615f7b742c6d7d2c3029@@。负权重惩罚不希望出现的行为，而按正权重总和归一化，使不同规模的评分标准保持同一量纲。对于归因器标为 <code>spurious</code> 的准则，harness 演化器用第 2.3 节的评分标准操作改写 @@MI715f7b742c6d7d@@、调整 @@MI5c6c616d6264615f7b742c6d7d@@ 的权重，或新建、删除、拆分与合并准则。</p>

<p><strong>RL 目标。</strong>我们扩展 GRPO（Shao et al., 2024），使其从 @@MI5c626f6c6473796d626f6c7b705f7b747d7d@@ 抽取任务、在 @@MI5c626f6c6473796d626f6c7b675f7b747d7d@@ 下生成 rollout、按 @@MI5c626f6c6473796d626f6c7b635f7b747d7d@@ 计算奖励，并用 @@MI755f7b747d@@ 对每个任务的损失加权：</p>

<div class="math-block">
$$
\begin{aligned} \mathcal{J}(\theta_{t}) &amp;= \mathbb{E}_{x_{t}\sim\operatorname{Cat}(\boldsymbol{p_{t}}),\;Y_{t}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x_{t},\boldsymbol{g_{t}})}\Bigl[u_{t}\,\mathcal{L}\bigl(\theta_{t};x_{t},Y_{t},\boldsymbol{c_{t}}\bigr)\Bigr]-\beta\,\mathbb{D}_{\mathrm{KL}}\bigl(\pi_{\theta_{t}}\,\|\,\pi_{\mathrm{ref}}\bigr),\\ \mathcal{L}\bigl(\theta_{t};x_{t},Y_{t},\boldsymbol{c_{t}}\bigr) &amp;= \frac{1}{J}\sum_{j=1}^{J}\frac{1}{|y_{t}^{(j)}|}\sum_{k=1}^{|y_{t}^{(j)}|}\min\bigl(\rho_{j,k}\hat{A}_{t}^{(j)},\,\mathrm{clip}(\rho_{j,k},1{-}\epsilon,1{+}\epsilon)\hat{A}_{t}^{(j)}\bigr), \end{aligned} \tag{2}
$$
</div>

<p>其中 @@MI5c74686574615f7b747d@@ 表示当前策略参数，@@MI6b@@ 遍历 rollout @@MI6a@@ 的 @@MI7c795f7b747d5e7b286a297d7c@@ 个 token，@@MI5c6861747b417d5f7b747d5e7b286a297d3d28725f7b747d5e7b286a297d2d5c6d7528725f7b747d29292f285c7369676d6128725f7b747d292b5c657073696c6f6e5f7b417d29@@ 是组内相对优势。这里 @@MI5c6d7528725f7b747d29@@ 与 @@MI5c7369676d6128725f7b747d29@@ 是该组奖励的均值与标准差，@@MI5c657073696c6f6e5f7b417d@@ 是一个小常数。token 级重要性比率为 @@MI5c72686f5f7b6a2c6b7d3d5c70695f7b5c74686574615f7b747d7d28795f7b742c6b7d5e7b286a297d5c6d696420785f7b747d2c5c626f6c6473796d626f6c7b675f7b747d7d2c795f7b742c5c6c74206b7d5e7b286a297d295c2c2f5c2c5c70695f7b5c74686574615f7b5c6d617468726d7b6f6c647d7d7d285c2c5c63646f745c2c29@@，分母中的 @@MI5c70695f7b5c74686574615f7b5c6d617468726d7b6f6c647d7d7d@@ 是采样该条 rollout 的策略。最后，@@MI5c657073696c6f6e@@ 是裁剪范围，@@MI5c62657461@@ 是 KL 系数，@@MI5c6d61746862627b447d5f7b5c6d617468726d7b4b4c7d7d@@ 是相对参考策略 @@MI5c70695f7b5c6d617468726d7b7265667d7d@@ 的 KL 散度。</p>

### 2.2　Harness 记忆

<p>单步的得分矩阵只能显示当下的模式，看不出某个失效是否跨步持续，也看不出早先的更新对它有什么影响。因此 harness 记忆 @@MI5c6d61746863616c7b4d7d5f7b747d3d5c7b6d5f7b5c7461757d5c7d5f7b5c7461755c6c657120747d@@ 在整个训练过程中为每次任务抽取保留一条记录，每条记录由三段依次相接的字段组成：<code>&lt;rollout 历史&gt;</code>、<code>&lt;评分标准历史&gt;</code> 与 <code>&lt;训练动态&gt;</code>。<code>&lt;rollout history&gt;</code> 字段保存任务 @@MI785f7b747d@@ 及其 rollout 组 @@MI595f7b747d@@ 与得分矩阵 @@MI535f7b747d5c696e5c7b302c315c7d5e7b4b5f7b747d5c74696d6573204a7d@@；<code>&lt;rubric history&gt;</code> 字段保存 harness @@MI5c6d61746863616c7b487d5f7b747d@@ 及其提议的操作；<code>&lt;training dynamics&gt;</code> 字段保存该任务的奖励轨迹与更新历史。累积的历史很快就会超出演化器的上下文，因此演化器通过两个分别以任务文本和准则文本为键的索引检索证据 @@MI455f7b747d3d28455f7b747d5e7b5c6d617468726d7b74696d657d7d2c455f7b747d5e7b5c6d617468726d7b73656d7d7d29@@：</p>

<div class="math-block">
$$
E_{t}^{\mathrm{time}}=\{m_{\tau}\in\mathcal{M}_{t-1}:x_{\tau}=x_{t}\},\qquad E_{t}^{\mathrm{sem}}=\operatorname{top-}\!k\,\bigl\{(q^{\prime},x^{\prime}):\cos\bigl(\phi(q_{t,m}),\phi(q^{\prime})\bigr)\geq\eta\bigr\}. \tag{3}
$$
</div>

<p>时间索引返回该任务早先的记录，使归因器能把持续的 <code>blind</code> 或 <code>saturated</code> 失效与单步噪声区分开，也让提议器不再重复一个已经被撤销过的更新。语义索引返回相关的跨任务准则及其正例、反例回答，在任务历史中没有这样的样本对时，为 <code>&lt;reference&gt;</code> 字段提供内容。</p>

### 2.3　Harness 演化器

<p>harness 演化器 @@MI5c6d61746863616c7b457d@@ 把一步的证据转换成下一步的 harness @@MI5c6d61746863616c7b487d5f7b742b317d@@。它有三个角色——归因器、提议器与即时批评器——把归因、提议与接受分开，使得没有任何一次模型调用既提议又接受同一个更新：</p>

<div class="math-block">
$$
\begin{gathered} d_{t}=\mathrm{attribute}\bigl(x_{t},Y_{t},S_{t},\mathcal{H}_{t},E_{t}\bigr)\in\mathcal{V}^{K_{t}},\qquad a^{(r)}=\mathrm{propose}\bigl(d_{t},E_{t},\mathcal{H}_{t},F^{(r-1)}\bigr)\in\mathcal{A},\\ \bigl(\Delta^{(r)},F^{(r)}\bigr)=\mathrm{critique}\bigl(\mathcal{H}_{t},\,a^{(r)}(\mathcal{H}_{t}),\,\pi_{\theta_{t}},\,x_{t},Y_{t}\bigr), \end{gathered} \tag{4}
$$
</div>

<p>其中 @@MI61285c6d61746863616c7b487d29@@ 是执行动作 @@MI61@@ 之后的 harness，@@MI465e7b2872297d@@ 记录在第 @@MI72@@ 轮被拒绝的每个更新以及拒绝它的测量结果，初始 @@MI465e7b2830297d3d5c656d707479736574@@。提议器与批评器反复迭代，直到每个候选更新都被接受，或轮次预算 @@MI423d33@@ 用完。未能解决的接口保持当前设置，每个标签、动作与测量结果都写入 @@MI6d5f7b747d@@。</p>

<p><strong>Harness 归因器。</strong>得分只能说明某条准则是否把当前组区分开，但要解释它为何失效，还需要 @@MI455f7b747d5e7b5c6d617468726d7b74696d657d7d@@ 中的任务历史与 @@MI455f7b747d5e7b5c6d617468726d7b73656d7d7d@@ 中的相关准则。归因器同时利用两者，依次问三个问题，为每条准则指定 @@MI5c6d61746863616c7b567d3d5c7b5c746578747b626c696e647d2c5c746578747b7361747572617465647d2c5c746578747b73707572696f75737d2c5c746578747b61677265657d5c7d@@ 中的一个标签，并把每个失效标签交给一个接口。<em>(i) 可达性</em>问的是策略能否产出目标属性：一条准则在当前组和该任务早先的记录中都无人满足，就标为 <code>blind</code> 并交给 rollout 接口；现在无人满足但早先有人满足的，视为噪声，标为 <code>agree</code>。<em>(ii) 训练阶段</em>问的是策略是否已经掌握该任务：一条准则在近若干步里被每条 rollout 都满足，就标为 <code>saturated</code>。当这类准则拉低了任务的<strong>区分质量</strong>（discriminative mass，即把当前组区分开的准则所占比例），该任务被诊断为 <code>saturated</code>，交给采样接口。归因器还会标记那些靠泛化内容（例如免责声明或客套的结尾）被每条 rollout 都满足的准则，好让提议器用一条次级评分标准操作把它收紧。<em>(iii) 奖励黑客</em>问的是满足一条仍有区分度的准则是否反映真实质量：归因器把满足与不满足该准则的 rollout，与语义索引检索到的相关准则的正例回答做对比。如果只有满足的那部分 rollout 共享某种表面合规、拉长篇幅、部分覆盖，或靠迎合（sycophancy）与过度拒答（over-refusal）在立场上取巧，该准则就标为 <code>spurious</code> 并交给评分标准接口，否则标为 <code>agree</code>。归因器为每个标签附上引用的 rollout 作为依据，并随着标签在时间上持续而提高置信度。另有一项独立的评分标准措辞检查，找出允许某种表面形式或泛化回答通过的确切措辞，归因器把它交给提议器，作为改写该准则的依据。</p>

<p><strong>Harness 提议器。</strong>标签决定动哪个接口，提议器决定怎么动。动作 @@MI613d28615f7b707d2c615f7b677d2c615f7b637d29@@ 为每个接口给出一个候选更新或 <code>noop</code>，批评器把每个更新所带的一组有类型的操作放在一起评估。除了标签对应的主更新，提议器还可以把针对 <code>saturated</code> 或 <code>blind</code> 准则的次级评分标准操作加到评分标准候选里；或者在某个字段的目标已经离开 <code>blind</code> 之后，提议把该字段的 <code>drop</code> 作为 rollout 更新。采样操作 @@MI5c7465787474747b72657765696768747d28692c5c67616d6d615f7b5c656c6c7d29@@ 把任务权重从 @@MI775e7b697d5f7b307d3d31@@ 起按 @@MI5c67616d6d615f7b317d5c6765715c67616d6d615f7b327d5c6765715c67616d6d615f7b337d@@ 降低一档。记忆冷启动（第 3 节）把 @@MI5c67616d6d615f7b317d@@、@@MI5c67616d6d615f7b327d@@、@@MI5c67616d6d615f7b337d@@ 设为按任务三分位分组的区分质量中位数。引导操作 @@MI5c7465787474747b6164647d286629@@ 与 @@MI5c7465787474747b64726f707d286629@@ 在每任务上限下挂载或移除字段 @@MI665c696e5c7b665f7b317d2c665f7b327d2c665f7b337d5c7d@@（即上述三种字段之一），该上限在每个训练四分之一周期降低一。评分标准操作 <code>create</code>、<code>rewrite</code>、<code>delete</code>、<code>reweight</code>、<code>merge</code> 与 <code>split</code> 作用于单条准则（Wu et al., 2026a）。锚定准则（anchor criteria）是文本由记忆冷启动固定的种子准则，提议器只能对它们做 <code>reweight</code>。每条评分标准操作都把正权重重新缩放到总和 @@MI5c4c616d626461@@，同时让锚定准则保持固定份额，以防影响力漂移。</p>

<p><strong>即时批评器。</strong>早先的证据可能支持某个对当前策略无效或过度的更新，因此批评器在接受候选更新之前，先在参数冻结的当前策略上即时测量每个主候选更新。由于奖励上升不能验证一次评分标准更新（Chen et al., 2026c），针对 <code>spurious</code> 准则的评分标准更新必须反过来降低所记录那一组的得分。在另外两个接口保持不变的条件下：评分标准更新由批评器对所记录的组重新评分；rollout 更新由批评器用冻结在 @@MI5c74686574615f7b747d@@ 的策略、按候选引导重新采样一组；采样更新则不需要查询策略。记组内平均奖励为 @@MI5c6261727b727d28592c63293d5c667261637b317d7b4a7d5c73756d5f7b6a3d317d5e7b4a7d7228785f7b747d2c795e7b286a297d2c6329@@，其当前值为 @@MI5c6261727b727d5f7b747d3d5c6261727b727d28595f7b747d2c635f7b747d29@@，测量量定义为</p>

<div class="math-block">
$$
\Delta_{c}=\bar{r}_{t}-\bar{r}(Y_{t},\widetilde{c}_{t+1}),\quad\Delta_{g}=\bar{r}(\widetilde{Y}_{t},c_{t})-\bar{r}_{t},\quad\Delta_{w}=\bigl(w_{t}^{i}-\widetilde{w}_{t+1}^{i}\bigr)\,\bar{r}_{t}, \tag{5}
$$
</div>

<p>其中 @@MI5c7769646574696c64657b597d5f7b747d5c73696d5c70695f7b5c74686574615f7b747d7d285c63646f745c6d696420785f7b747d2c5c7769646574696c64657b677d5f7b742b317d29@@ 是重新采样的那一组，@@MI5c44656c74615f7b777d@@ 是被采样重新分配给其他任务的任务权重折减量，以当前组平均奖励缩放；@@MI755f7b747d@@ 使该任务对目标的期望贡献保持不变。批评器在以下条件成立时接受一个候选更新：<em>(i)</em> 对 <code>saturated</code> 任务的采样更新有 @@MI5c44656c74615f7b777d5c67742030@@，对 <code>blind</code> 准则的 rollout 更新有 @@MI5c44656c74615f7b677d5c67742030@@，对 <code>spurious</code> 准则的评分标准更新有 @@MI5c44656c74615f7b637d5c67742030@@；<em>(ii)</em> <em>(i)</em> 中的 @@MI5c44656c74615f7b677d@@ 或 @@MI5c44656c74615f7b637d@@ 落在对应的接受区间 @@MI5b5c766172657073696c6f6e5f7b5c6d617468726d7b6c6f777d7d2c5c766172657073696c6f6e5f7b5c6d617468726d7b686967687d7d5d@@ 内，这是由记忆冷启动设定的按接口超参数；<em>(iii)</em> 对 <code>spurious</code> 准则的评分标准更新，使其新建或改写的每条准则在组内都有变化，因为恒定准则对策略更新没有任何贡献（Guan et al., 2026; Wang et al., 2026b）；<em>(iv)</em> 没有接受区间的采样更新，在该任务的上一条时间索引记录中的诊断为 <code>saturated</code>。在某一步带有 <code>spurious</code> 标签时，包含次级操作的联合评分标准候选必须通过条件 <em>(ii)</em> 与 <em>(iii)</em>；除此情形之外，它随该步的主更新一同被接受，其 @@MI5c44656c74615f7b637d@@ 记录在 @@MI6d5f7b747d@@ 中。批评器把一次 <code>drop</code> 当作在重新采样、不带该字段的组上做 rollout 更新来测量，当 @@MI5c44656c74615f7b677d5c6765712d5c766172657073696c6f6e5e7b677d5f7b5c6d617468726d7b6c6f777d7d@@ 时接受。被接受的更新组成 @@MI5c6d61746863616c7b487d5f7b742b317d@@，被拒绝的更新连同测量结果退回提议器修改，或以 <code>noop</code> 取代。</p>

## 3　实验

<p><strong>数据集。</strong>为评估 HarnessRL 的有效性与效率，我们提出 <code>Rubric-Mix-10k</code>，它从五个带评分标准标注的公开来源整理而来，覆盖五个开放式领域（表 1）。医学任务取自 HealthBench（Arora et al., 2025）以及 RaR（Gunjal et al., 2026）与 RubricHub（Li et al., 2026b）的医学切片；科学任务取自 ResearchQA（Yifei et al., 2026）以及 RaR 与 RubricHub 的科学切片；写作任务取自 LongWriter-Zero（Wu et al., 2026b）；角色扮演与指令遵循任务取自 RubricHub 的对话切片与指令切片。对每个来源，我们先剔除不合要求的任务和过长的提示词，再按固定配额抽取。这样整理出 @@MI387b2c7d363030@@ 条带加权准则种子评分标准的训练任务，每个领域 @@MI323530@@ 条与训练不重叠的留出任务，以及每个领域一个 OOD 基准。训练任务共含 @@MI3131307b2c7d363036@@ 条准则，平均每任务 @@MI31322e39@@ 条，中位数 @@MI3130@@ 条。提示词平均 @@MI313138@@ 个 Qwen token，中位数 @@MI3534@@；准则平均 @@MI33352e32@@ 个 Qwen token。负权重准则占全部准则的 @@MI31302e375c25@@，出现在 @@MI34382e365c25@@ 的任务中。有 @@MI337b2c7d303038@@ 条训练任务（@@MI33352e305c25@@）附有公开的参考回答。这些回答包括 HealthBench 由医生撰写的理想回答、RaR 的参考答案，以及 RubricHub 六条采样中得分最高的一条。它们平均 @@MI343230@@ 个 token，各领域均值从医学的 @@MI333232@@ 到角色扮演的 @@MI317b2c7d323035@@。ResearchQA 与 LongWriter-Zero 不提供参考回答。写作任务的提示词给出目标长度范围。公开的参考回答只用于描述语料，从不进入训练或奖励。</p>

<div class="table-wrap">
<p class="table-caption"><strong>表 1.</strong> <code>Rubric-Mix-10k</code> 的领域构成。每个领域有 @@MI323530@@ 条留出任务。token 数是在 Qwen 分词器下的均值。参考回答下的「任务占比 (%)」列报告附有公开参考回答的训练任务百分比。</p>
<div class="scroll">
<table class="data">
<thead>
<tr>
<th class="l" rowspan="2">领域</th>
<th rowspan="2">训练任务数</th>
<th rowspan="2">OOD 基准</th>
<th>提示词</th>
<th colspan="3">种子评分标准</th>
<th colspan="2">参考回答</th>
</tr>
<tr class="sub">
<th>Tokens</th>
<th>准则数</th>
<th>Tokens/条</th>
<th>负权重 (%)</th>
<th>Tokens</th>
<th>任务占比 (%)</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l">医学<br><span class="sp">HealthBench, RaR, RubricHub</span></td>
<td>3,000</td>
<td>MedQA<br><span class="sp">250 题</span></td>
<td>121</td>
<td>12.4</td>
<td>43.4</td>
<td>21.0</td>
<td>322</td>
<td>67.7</td>
</tr>
<tr>
<td class="l">科学<br><span class="sp">ResearchQA, RaR, RubricHub</span></td>
<td>2,000</td>
<td>GPQA-Diamond<br><span class="sp">198 题</span></td>
<td>50</td>
<td>12.3</td>
<td>31.8</td>
<td>2.0</td>
<td>362</td>
<td>31.1</td>
</tr>
<tr>
<td class="l">写作<br><span class="sp">LongWriter-Zero</span></td>
<td>1,200</td>
<td>WritingBench<br><span class="sp">250 题</span></td>
<td>161</td>
<td>10.5</td>
<td>21.6</td>
<td>28.1</td>
<td>–</td>
<td>0.0</td>
</tr>
<tr>
<td class="l">角色扮演<br><span class="sp">RubricHub (chat)</span></td>
<td>1,200</td>
<td>RoleBench<br><span class="sp">250 题</span></td>
<td>85</td>
<td>26.5</td>
<td>31.5</td>
<td>0.0</td>
<td>1,205</td>
<td>24.2</td>
</tr>
<tr>
<td class="l">指令遵循<br><span class="sp">RubricHub (IF)</span></td>
<td>1,200</td>
<td>IFBench<br><span class="sp">250 题</span></td>
<td>211</td>
<td>3.6</td>
<td>52.0</td>
<td>0.0</td>
<td>528</td>
<td>5.6</td>
</tr>
<tr>
<td class="l">合计</td>
<td>8,600</td>
<td>—</td>
<td>118</td>
<td>12.9</td>
<td>35.2</td>
<td>10.7</td>
<td>420</td>
<td>35.0</td>
</tr>
</tbody>
</table>
</div>
</div>

<p><strong>评测。</strong>域内的留出任务由冻结的训练评判模型按其种子评分标准打分，不受 harness 更新的影响。OOD 评测沿用各基准的官方协议：MedQA（Jin et al., 2021）与 GPQA-Diamond（Rein et al., 2024）用选择题准确率，RoleBench（Wang et al., 2024a）用 ROUGE-L，IFBench（Pyatkin et al., 2025）用程序化的约束检查，WritingBench（Wu et al., 2025）用它自带的评分标准。分数只在同一基准内可比。由于只有 WritingBench 使用训练评判模型，其余四个基准检验的是：增益能否在 harness 更新过的奖励之外继续成立。解码采用贪婪方式，不挂载引导；OOD 每 @@MI3235@@ 步评测一次，域内每 @@MI313030@@ 步一次。每张结果表报告的是：对每种方法与每个评测集，取种子平均曲线的最佳检查点处的种子均值。每个 Avg. 列是五个领域列的未加权均值。</p>

<p><strong>基线。</strong>我们比较五类方法：评分标准保持静态的 GRPO（Shao et al., 2024）；引导侧的 RuscaRL（Zhou et al., 2025）与 SkillRL（Xia et al., 2026），它们在冻结的评分标准上做脚手架式 rollout；评分标准侧的 EvoRubric（Guan et al., 2026）与 AMARIS（Wu et al., 2026a），它们改写评分标准但不给引导。与 HarnessRL 最接近的基线是 AMARIS++，它把 AMARIS 扩展到全部三个接口，但缺少跨任务记忆与即时批评器。所有实验组共用同一策略、评判模型、种子评分标准、解码方式与 @@MI353030@@ 步预算，区别只在于是否以及如何调整 harness 接口。</p>

<p><strong>训练配置。</strong>我们用 GRPO 训练 Qwen3.5-4B 与 Qwen3.5-9B（Qwen Team, 2026），共 @@MI353030@@ 步，每步抽 @@MI353132@@ 个任务，每任务采样 @@MI4a3d38@@ 条 rollout，温度 @@MI312e30@@，top-@@MI70@@ 为 @@MI302e39@@。优化器用 AdamW，学习率 @@MI315c74696d65732031305e7b2d367d@@；目标函数取 KL 系数 @@MI5c626574613d302e303031@@、裁剪范围 @@MI5c657073696c6f6e3d302e32@@、优势常数 @@MI5c657073696c6f6e5f7b417d3d31305e7b2d367d@@。每个实验组训练三个随机种子。训练开始前先做一次记忆冷启动：用 Qwen3.5-4B 的种子策略跑完五个领域合并的整个训练集；Qwen3.5-9B 的各次运行直接沿用这套取值。取 @@MI5c4c616d6264613d313030@@ 后，@@MI5c4c616d6264615c6261727b727d@@ 就是以奖励分数计的组内平均分，也是每个 @@MI5c44656c7461@@ 与接受区间的单位。冷启动把采样档位设为 @@MI5c67616d6d615f7b317d3d302e3631@@、@@MI5c67616d6d615f7b327d3d302e3338@@、@@MI5c67616d6d615f7b337d3d302e3137@@，把 rollout 与评分标准的接受区间（按组平均奖励的变化计）设为 @@MI5b31302e322c32382e305d@@ 与 @@MI5b332e312c32382e305d@@ 分。rollout 与评分标准的下界分别是：同一任务各独立组之间的零假设波动、同一组的重复评分波动，各自取第 @@MI3935@@ 百分位。两个上界都是组内奖励范围的中位数。</p>

<p><strong>实现。</strong>冻结的 gemma-4-31B-it（Gemma Team, 2026）同时充当评判模型（温度 @@MI302e36@@）与演化器三个角色的骨干模型。ChromaDB 存放两个索引：时间索引以任务为键；语义索引以 bge-base-en-v1.5 作为 @@MI5c706869@@ 对准则文本做嵌入，返回余弦相似度不低于阈值 @@MI5c6574613d302e3832@@ 的前 @@MI6b3d34@@ 条准则。若批评器的调用没有返回任何测量结果，就拒绝该候选更新。开销以集群小时计，指一个 16 节点、每节点八块 NVIDIA H100 80GB GPU 的集群的实际耗时小时数。</p>

<div class="table-wrap">
<p class="table-caption"><strong>表 2.</strong> HarnessRL 在五领域 <code>Rubric-Mix-10k</code> 上、使用 Qwen3.5-4B 与 Qwen3.5-9B 的定量结果。<strong>加粗</strong>、下划线与<span class="grn">绿色</span>分别标出最优结果、次优结果，以及 HarnessRL 相对最强基线的领先幅度。</p>
<div class="scroll">
<table class="data t8">
<thead>
<tr>
<th class="l" rowspan="2">方法</th>
<th class="grp" colspan="6">域内留出</th>
<th class="grp" colspan="6">分布外</th>
</tr>
<tr class="sub">
<th class="grp">Med.</th>
<th>Sci.</th>
<th>Writ.</th>
<th>Role</th>
<th>IF</th>
<th>Avg.</th>
<th class="grp">Med.</th>
<th>Sci.</th>
<th>Writ.</th>
<th>Role</th>
<th>IF</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l" colspan="13" style="text-align:left;font-weight:700"><em>Qwen3.5-4B</em></td>
</tr>
<tr>
<td class="l">GRPO</td>
<td class="grp">52.4</td>
<td>57.2</td>
<td>60.7</td>
<td>50.8</td>
<td>68.1</td>
<td>57.8</td>
<td class="grp">40.5</td>
<td>29.3</td>
<td>66.5</td>
<td>50.7</td>
<td>32.7</td>
<td>43.9</td>
</tr>
<tr>
<td class="l">RuscaRL</td>
<td class="grp">56.3</td>
<td>61.4</td>
<td>63.1</td>
<td>53.6</td>
<td>69.5</td>
<td>60.8</td>
<td class="grp">41.3</td>
<td>29.8</td>
<td>67.1</td>
<td>51.1</td>
<td>32.2</td>
<td>44.3</td>
</tr>
<tr>
<td class="l">SkillRL</td>
<td class="grp">55.6</td>
<td>60.9</td>
<td>62.4</td>
<td>53.1</td>
<td>69.8</td>
<td>60.4</td>
<td class="grp">41.0</td>
<td>30.1</td>
<td>67.6</td>
<td>51.4</td>
<td>32.9</td>
<td>44.6</td>
</tr>
<tr>
<td class="l">EvoRubric</td>
<td class="grp">55.0</td>
<td>60.5</td>
<td>64.8</td>
<td>54.2</td>
<td>69.1</td>
<td>60.7</td>
<td class="grp">43.4</td>
<td>31.2</td>
<td>69.1</td>
<td>53.1</td>
<td>34.3</td>
<td>46.2</td>
</tr>
<tr>
<td class="l">AMARIS</td>
<td class="grp">54.7</td>
<td>60.2</td>
<td>65.3</td>
<td>55.2</td>
<td>69.2</td>
<td>60.9</td>
<td class="grp">43.9</td>
<td>31.6</td>
<td>69.8</td>
<td>53.5</td>
<td>33.9</td>
<td>46.5</td>
</tr>
<tr>
<td class="l">AMARIS++</td>
<td class="grp">56.1</td>
<td>61.7</td>
<td>65.5</td>
<td>55.0</td>
<td>69.4</td>
<td>61.5</td>
<td class="grp">44.1</td>
<td>32.3</td>
<td>70.6</td>
<td>54.0</td>
<td>34.1</td>
<td>47.0</td>
</tr>
<tr class="ours">
<td class="l"><code>HarnessRL</code></td>
<td class="grp"><strong>59.3</strong><span class="grn"><wbr>(+3.0)</span></td>
<td><strong>64.6</strong><span class="grn"><wbr>(+2.9)</span></td>
<td><strong>69.2</strong><span class="grn"><wbr>(+3.7)</span></td>
<td><strong>58.9</strong><span class="grn"><wbr>(+3.7)</span></td>
<td><strong>70.7</strong><span class="grn"><wbr>(+0.9)</span></td>
<td><strong>64.5</strong><span class="grn"><wbr>(+3.0)</span></td>
<td class="grp"><strong>46.5</strong><span class="grn"><wbr>(+2.4)</span></td>
<td><strong>35.4</strong><span class="grn"><wbr>(+3.1)</span></td>
<td><strong>73.0</strong><span class="grn"><wbr>(+2.4)</span></td>
<td><strong>56.6</strong><span class="grn"><wbr>(+2.6)</span></td>
<td><strong>37.5</strong><span class="grn"><wbr>(+3.2)</span></td>
<td><strong>49.8</strong><span class="grn"><wbr>(+2.8)</span></td>
</tr>
<tr>
<td class="l" colspan="13" style="text-align:left;font-weight:700"><em>Qwen3.5-9B</em></td>
</tr>
<tr>
<td class="l">GRPO</td>
<td class="grp">58.9</td>
<td>63.4</td>
<td>65.8</td>
<td>56.2</td>
<td>73.5</td>
<td>63.6</td>
<td class="grp">52.6</td>
<td>35.5</td>
<td>71.8</td>
<td>58.4</td>
<td>38.9</td>
<td>51.4</td>
</tr>
<tr>
<td class="l">RuscaRL</td>
<td class="grp">61.9</td>
<td>66.8</td>
<td>67.4</td>
<td>58.4</td>
<td>74.6</td>
<td>65.8</td>
<td class="grp">53.3</td>
<td>35.9</td>
<td>72.1</td>
<td>58.7</td>
<td>38.6</td>
<td>51.7</td>
</tr>
<tr>
<td class="l">SkillRL</td>
<td class="grp">61.2</td>
<td>66.1</td>
<td>67.0</td>
<td>58.0</td>
<td>74.9</td>
<td>65.4</td>
<td class="grp">53.0</td>
<td>36.2</td>
<td>72.5</td>
<td>58.9</td>
<td>39.2</td>
<td>52.0</td>
</tr>
<tr>
<td class="l">EvoRubric</td>
<td class="grp">60.8</td>
<td>65.9</td>
<td>69.3</td>
<td>59.4</td>
<td>74.2</td>
<td>65.9</td>
<td class="grp">55.1</td>
<td>37.4</td>
<td>74.0</td>
<td>60.3</td>
<td>40.6</td>
<td>53.5</td>
</tr>
<tr>
<td class="l">AMARIS</td>
<td class="grp">60.5</td>
<td>65.6</td>
<td>69.8</td>
<td>59.9</td>
<td>74.3</td>
<td>66.0</td>
<td class="grp">55.6</td>
<td>37.8</td>
<td>74.6</td>
<td>60.8</td>
<td>40.2</td>
<td>53.8</td>
</tr>
<tr>
<td class="l">AMARIS++</td>
<td class="grp">61.7</td>
<td>67.0</td>
<td>70.4</td>
<td>59.6</td>
<td>74.4</td>
<td>66.6</td>
<td class="grp">56.0</td>
<td>38.4</td>
<td>75.2</td>
<td>61.2</td>
<td>40.1</td>
<td>54.2</td>
</tr>
<tr class="ours">
<td class="l"><code>HarnessRL</code></td>
<td class="grp"><strong>64.6</strong><span class="grn"><wbr>(+2.7)</span></td>
<td><strong>69.9</strong><span class="grn"><wbr>(+2.9)</span></td>
<td><strong>73.8</strong><span class="grn"><wbr>(+3.4)</span></td>
<td><strong>63.5</strong><span class="grn"><wbr>(+3.6)</span></td>
<td><strong>75.9</strong><span class="grn"><wbr>(+1.0)</span></td>
<td><strong>69.5</strong><span class="grn"><wbr>(+2.9)</span></td>
<td class="grp"><strong>58.9</strong><span class="grn"><wbr>(+2.9)</span></td>
<td><strong>41.6</strong><span class="grn"><wbr>(+3.2)</span></td>
<td><strong>78.3</strong><span class="grn"><wbr>(+3.1)</span></td>
<td><strong>63.9</strong><span class="grn"><wbr>(+2.7)</span></td>
<td><strong>43.6</strong><span class="grn"><wbr>(+3.0)</span></td>
<td><strong>57.3</strong><span class="grn"><wbr>(+3.1)</span></td>
</tr>
</tbody>
</table>
</div>
</div>

<p><strong>神谕评判模型。</strong>Claude Sonnet 5 仅用于分析，担任神谕评判模型。它比训练评判模型更强，不读评分标准，只按每个领域的一条质量准则对回答对做比较：医学看临床正确性与安全性，科学看科学正确性与推理，写作看是否切合目的与文体，角色扮演看人设一致性，指令遵循看约束满足。对每组 @@MI4a3d38@@ 条 rollout，神谕模型对全部 @@MI3238@@ 对回答各按两种顺序评分并取平均（胜 @@MI31@@，平 @@MI302e35@@）。由各条 rollout 的胜场数定义组内神谕排序（胜场相同则并列），再拿它对照每一对回答的奖励顺序。奖励相同的一对：共同奖励低于 @@MI3530@@ 分记 <code>blind</code>，否则记 <code>saturated</code>；奖励拉开的一对：奖励顺序与神谕顺序一致记 <code>agree</code>，否则记 <code>spurious</code>。神谕质量等于某条回答对每个任务八条固定的 gemma-4-31B-it 对照回答的归一化胜率乘以 @@MI313030@@。在抽样的 @@MI323430@@ 组上，两位标注者的一致度为 Kendall @@MI5c7461753d302e3834@@；神谕排序与两位标注者的一致度分别为 @@MI302e3830@@ 与 @@MI302e3739@@，与两者共识的一致度为 @@MI302e3832@@。harness 的任何角色都看不到神谕模型的输出。</p>

### 3.1　主要结果

<p><strong>HarnessRL 在两种策略规模下都领先所有基准。</strong>在 Qwen3.5-4B 上，HarnessRL 的域内得分为 @@MI36342e35@@、OOD 为 @@MI34392e38@@（表 2），比 GRPO 高 @@MI2b362e37@@ 与 @@MI2b352e39@@ 个百分点，比最强基线 AMARIS++ 高 @@MI2b332e30@@ 与 @@MI2b322e38@@ 个百分点。在 Qwen3.5-9B 上，两项得分为 @@MI36392e35@@ 与 @@MI35372e33@@，比 AMARIS++ 高 @@MI2b322e39@@ 与 @@MI2b332e31@@ 个百分点；在两个规模上，HarnessRL 的每个种子都超过 AMARIS++。对 AMARIS++ 的领先幅度做配对 bootstrap（@@MI31307b2c7d303030@@ 次按题目和种子的重采样），@@MI39355c25@@ 区间在 Qwen3.5-4B 上为域内 @@MI5b322e342c332e365d@@、OOD @@MI5b322e302c332e355d@@，在 Qwen3.5-9B 上为域内 @@MI5b322e322c332e365d@@、OOD @@MI5b322e332c332e395d@@。配对置换检验相对 AMARIS++ 与 GRPO 均给出 @@MI705c6c7420302e303031@@。所有实验组的种子标准差都低于 @@MI31@@ 分，HarnessRL 最小（Qwen3.5-4B 为 @@MI302e33@@ 与 @@MI302e34@@，Qwen3.5-9B 为 @@MI302e32@@ 与 @@MI302e33@@）。我们把这种稳定性归因于批评器会拒绝那些实测效果落在接受区间之外的 rollout 更新与评分标准更新。</p>

<p><strong>HarnessRL 相对最强基线的域内优势在写作与角色扮演上最大，在指令遵循上最小。</strong>在 Qwen3.5-4B 上，写作与角色扮演的领先为 @@MI2b332e37@@ 个百分点，指令遵循则降至 @@MI2b302e39@@ 个百分点。我们把较大的差距归因于：许多站得住脚的回答会让冻结的评分标准饱和，进一步的提升只能靠那些在记录组上测量的评分标准更新；较小的差距则归因于指令遵循的准则接近可验证，GRPO 已经能到 @@MI36382e31@@。</p>

<p><strong>引导侧与评分标准侧的自适应在 OOD 迁移上表现不同。</strong>在 Qwen3.5-4B 上，引导侧的 RuscaRL 与 SkillRL 在域内比 GRPO 高 @@MI332e30@@ 与 @@MI322e36@@ 个百分点（@@MI36302e38@@ 与 @@MI36302e34@@ 对 @@MI35372e38@@），但 OOD 几乎没有迁移（@@MI34342e33@@ 与 @@MI34342e36@@ 对 @@MI34332e39@@）。评分标准侧的 EvoRubric 与 AMARIS 取得同样的域内增益（@@MI36302e37@@ 与 @@MI36302e39@@），OOD 迁移得更远（@@MI34362e32@@ 与 @@MI34362e35@@）。我们把引导侧有限的 OOD 迁移归因于脚手架只是让策略去贴合冻结的训练评分标准，而评分标准侧迁移更强，是因为被改写的准则改变了奖励所度量的东西。三接口的 AMARIS++ 是两个规模上最强的基线。harness 记忆与批评器把 HarnessRL 的 OOD 从 @@MI34342e31@@ 提到 @@MI34392e38@@（表 3）。</p>

<div class="table-wrap">
<p class="table-caption"><strong>表 3.</strong> HarnessRL 在 Qwen3.5-4B 上针对各组件与各控制接口的消融。<strong>加粗</strong>与下划线分别标出最优与次优结果。</p>
<div class="scroll">
<table class="data t8">
<thead>
<tr>
<th class="l" rowspan="2">方法</th>
<th class="grp" colspan="6">域内留出</th>
<th class="grp" colspan="6">分布外</th>
</tr>
<tr class="sub">
<th class="grp">Med.</th>
<th>Sci.</th>
<th>Writ.</th>
<th>Role</th>
<th>IF</th>
<th>Avg.</th>
<th class="grp">Med.</th>
<th>Sci.</th>
<th>Writ.</th>
<th>Role</th>
<th>IF</th>
<th>Avg.</th>
</tr>
</thead>
<tbody>
<tr class="ours">
<td class="l"><code>HarnessRL</code></td>
<td class="grp"><strong>59.3</strong></td>
<td><strong>64.6</strong></td>
<td><strong>69.2</strong></td>
<td><strong>58.9</strong></td>
<td><strong>70.7</strong></td>
<td><strong>64.5</strong></td>
<td class="grp"><strong>46.5</strong></td>
<td><strong>35.4</strong></td>
<td><strong>73.0</strong></td>
<td><strong>56.6</strong></td>
<td><strong>37.5</strong></td>
<td><strong>49.8</strong></td>
</tr>
<tr>
<td class="l" colspan="13" style="text-align:left;font-style:italic">组件消融</td>
</tr>
<tr>
<td class="l">w/o critic</td>
<td class="grp">54.9</td>
<td>60.0</td>
<td>62.1</td>
<td>52.0</td>
<td>68.3</td>
<td>59.5</td>
<td class="grp">42.9</td>
<td>31.6</td>
<td>68.5</td>
<td>52.7</td>
<td>33.8</td>
<td>45.9</td>
</tr>
<tr>
<td class="l">w/o critic &amp; memory</td>
<td class="grp">53.6</td>
<td>58.6</td>
<td>60.8</td>
<td>50.7</td>
<td>67.0</td>
<td>58.1</td>
<td class="grp">41.3</td>
<td>29.2</td>
<td>66.9</td>
<td>51.0</td>
<td>32.2</td>
<td>44.1</td>
</tr>
<tr>
<td class="l" colspan="13" style="text-align:left;font-style:italic">接口消融</td>
</tr>
<tr>
<td class="l"><code>HarnessRL<sub>g</sub></code></td>
<td class="grp">56.1</td>
<td>61.1</td>
<td>63.2</td>
<td>53.1</td>
<td>69.5</td>
<td>60.6</td>
<td class="grp">43.4</td>
<td>31.7</td>
<td>69.0</td>
<td>53.0</td>
<td>34.3</td>
<td>46.3</td>
</tr>
<tr>
<td class="l"><code>HarnessRL<sub>c</sub></code></td>
<td class="grp">56.7</td>
<td>61.7</td>
<td>63.8</td>
<td>53.7</td>
<td>70.1</td>
<td>61.2</td>
<td class="grp">44.3</td>
<td>32.6</td>
<td>69.9</td>
<td>54.0</td>
<td>35.2</td>
<td>47.2</td>
</tr>
<tr>
<td class="l">@@MI705f7b747d5c6c6566746172726f77@@ SEC</td>
<td class="grp">58.6</td>
<td>63.9</td>
<td>68.5</td>
<td>58.1</td>
<td>70.3</td>
<td>63.9</td>
<td class="grp">45.9</td>
<td>34.8</td>
<td>72.3</td>
<td>56.0</td>
<td>36.9</td>
<td>49.2</td>
</tr>
<tr>
<td class="l">@@MI675f7b747d5c6c6566746172726f77@@ RuscaRL</td>
<td class="grp">58.4</td>
<td>63.7</td>
<td>67.9</td>
<td>57.6</td>
<td>70.2</td>
<td>63.6</td>
<td class="grp">44.9</td>
<td>33.6</td>
<td>71.2</td>
<td>54.9</td>
<td>36.1</td>
<td>48.1</td>
</tr>
<tr>
<td class="l">@@MI635f7b747d5c6c6566746172726f77@@ EvoRubric</td>
<td class="grp">58.0</td>
<td>63.2</td>
<td>68.0</td>
<td>57.5</td>
<td>69.9</td>
<td>63.3</td>
<td class="grp">45.1</td>
<td>33.9</td>
<td>71.6</td>
<td>55.2</td>
<td>36.3</td>
<td>48.4</td>
</tr>
</tbody>
</table>
</div>
</div>

### 3.2　深入分析

<p><strong>RQ1：每个接口与每个组件各有什么贡献？</strong>表 3 报告 Qwen3.5-4B 上域内与 OOD 的最佳检查点种子均值。组件消融先去掉批评器（w/o critic），再去掉记忆检索（w/o critic &amp; memory）。接口消融包括只调整 rollout 接口或只调整评分标准接口的单接口 harness（<code>HarnessRL<sub>g</sub></code>、<code>HarnessRL<sub>c</sub></code>），以及只对一个接口改用已发表规则的切换组（switching arm）。每个切换组对两个接口保留 harness 记忆与 harness 演化器，第三个接口则改用 SEC 的难度赌博机（@@MI705f7b747d5c6c6566746172726f77@@ SEC，Chen et al., 2026d）、RuscaRL 的按时间表执行的清单脚手架（@@MI675f7b747d5c6c6566746172726f77@@ RuscaRL，Zhou et al., 2025），或 EvoRubric 的准则剪除与再生（@@MI635f7b747d5c6c6566746172726f77@@ EvoRubric，Guan et al., 2026），不带归因器、提议器与批评器。</p>

<p><strong>单接口 harness 不如 HarnessRL；HarnessRL 相对 GRPO 的增益主要来自带记忆的批评器。</strong><code>HarnessRL<sub>g</sub></code> 与 <code>HarnessRL<sub>c</sub></code> 的域内得分为 @@MI36302e36@@ 与 @@MI36312e32@@，OOD 为 @@MI34362e33@@ 与 @@MI34372e32@@，而 HarnessRL 为 @@MI36342e35@@ 与 @@MI34392e38@@。去掉批评器后剩下域内 @@MI35392e35@@、OOD @@MI34352e39@@，低于 AMARIS++（@@MI34372e30@@）。连同记忆一起去掉，只剩域内 @@MI35382e31@@、OOD @@MI34342e31@@，与 GRPO 相差 @@MI302e32@@ 个百分点以内。我们把这一点归因于：记忆降低了翻转率（RQ2），而批评器在接受之前先测量效果。</p>

<p><strong>在单个接口上改用已发表的规则，能保住相对 GRPO 的大部分增益，但保不住全部。</strong>采样、评分标准与 rollout 三个切换组的域内得分为 @@MI36332e39@@、@@MI36332e33@@、@@MI36332e36@@，OOD 为 @@MI34392e32@@、@@MI34382e34@@、@@MI34382e31@@，都高于两个单接口 harness，也高于 AMARIS++（OOD @@MI34372e30@@，域内 @@MI36312e35@@）。相对 HarnessRL，rollout 切换组的 OOD 差距最大，为 @@MI312e37@@ 个百分点，域内差 @@MI302e39@@ 个百分点；评分标准与采样切换组在 OOD 上分别落后 @@MI312e34@@ 与 @@MI302e36@@ 个百分点。我们把采样的差距归因于重新分配并不改变任何一条 rollout 的奖励，把评分标准的差距归因于批评器从不测量这些评分标准更新，把 rollout 的差距归因于按时间表执行的脚手架只是在教策略贴合训练评分标准——表 2 中 RuscaRL 的域内增益几乎迁移不到 OOD。</p>

<p><strong>RQ2：三个接口为什么必须联合自适应？又是什么在稳定被接受的更新？</strong>在 Qwen3.5-4B 上，我们在第 @@MI353030@@ 步比较各实验组。图 3 画出 GRPO、RuscaRL、AMARIS 与 HarnessRL 的 <code>blind</code>、<code>saturated</code>、<code>spurious</code> 占比，<code>agree</code> 占比则作为奖励–神谕一致率报告。有两个实验组只在本节使用：把 w/o critic &amp; memory 分别套到 <code>HarnessRL<sub>g</sub></code> 与 <code>HarnessRL<sub>c</sub></code> 上。我们用 Spearman 相关把第 @@MI353030@@ 步的各类占比（除 <code>agree</code> 外取负号）与十二个实验组的最佳检查点得分关联起来；这十二个组即表 2 与表 3 中的组，去掉 SkillRL 与各切换组，再加上这两个组。来自记忆记录的统计包括：每任务挂载的引导字段数、处于各采样档位的任务比例、被接受的 rollout 更新所挂载 <code>&lt;reference&gt;</code> 字段的供体来源，以及有、无检索到高于阈值 @@MI5c657461@@ 的证据时批评器的接受率。图 4 报告翻转率（reversal rate），定义为每个 @@MI313030@@ 步窗口内被接受的评分标准更新中，撤销该任务此前两次抽取之内对同一准则的早先更新的比例。三位对训练步与理由均不知情的标注者，评论了 @@MI323030@@ 个归因器标签（每类 @@MI3530@@ 个）与从 HarnessRL 中均匀抽取的 @@MI323030@@ 个被接受的评分标准更新，两两 Cohen's @@MI5c6b61707061@@ 均值为 @@MI302e3731@@ 与 @@MI302e3638@@。判定结果按多数投票汇总。</p>

<figure class="fig-block">
<img src="/images/harnessrl/fig3.webp" alt="图 3" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 3</span>Qwen3.5-4B 训练过程中各类失效的回答对占比。</figcaption>
<details class="fig-text">
<summary>图 3 内文字对照（英文原文 → 中文）</summary>
<p><strong>图例（三个子图共用）</strong></p>
<ul>
<li>GRPO → GRPO（灰色虚线）；RuscaRL → RuscaRL（绿色方块折线）；AMARIS → AMARIS（橙色三角折线）；HarnessRL → HarnessRL（红色圆点折线）</li>
</ul>
<p><strong>三个子图的标题</strong>：blind → 盲区；saturated → 饱和；spurious → 虚假</p>
<ul>
<li>纵轴 Pairs (%) → 回答对占比（%）；横轴 Training step → 训练步，0–500</li>
<li>盲区子图刻度 9.0 / 10.5 / 12.0 / 13.5；饱和子图刻度 13.5 / 15.0 / 16.5；虚假子图刻度 27.5 / 30.0 / 32.5</li>
</ul>
</details>
</figure>

<p><strong>引导侧与评分标准侧的实验组会以一种失效换另一种失效，而带记忆的三接口实验组把三类失效一起压下去，HarnessRL 压得最多。</strong>GRPO 结束时 <code>blind</code>/<code>saturated</code>/<code>spurious</code> 为 @@MI31322e30@@/@@MI31352e36@@/@@MI33342e30@@。RuscaRL 把 <code>blind</code> 降到 @@MI31302e30@@，却把 <code>saturated</code> 抬到 @@MI31372e31@@；<code>HarnessRL<sub>g</sub></code> 把 <code>saturated</code> 抬到 @@MI31362e31@@，去掉批评器与记忆后为 @@MI31362e35@@。AMARIS 把 <code>saturated</code> 与 <code>spurious</code> 降到 @@MI31332e30@@ 与 @@MI32392e37@@，却把 <code>blind</code> 抬到 @@MI31332e33@@；<code>HarnessRL<sub>c</sub></code> 把 <code>blind</code> 抬到 @@MI31332e32@@，去掉批评器与记忆后为 @@MI31332e37@@。去掉批评器的 HarnessRL 达到 @@MI31312e31@@/@@MI31352e32@@/@@MI33312e36@@，再去掉记忆则把 <code>saturated</code> 抬到 @@MI31362e31@@。AMARIS++ 的记忆是按任务记录的修订日志，达到 @@MI31312e34@@/@@MI31342e36@@/@@MI33302e38@@；HarnessRL 达到 @@MI31302e35@@/@@MI31332e34@@/@@MI32372e32@@，奖励–神谕一致率为 @@MI34382e39@@，GRPO 为 @@MI33382e34@@。我们把 <code>saturated</code> 的上升归因于引导让固定的评分标准饱和（Yu et al., 2026b），把 <code>blind</code> 的上升归因于在没有引导的情况下收紧评分标准，把准则推到策略够不到的地方（Sundaram et al., 2026）。</p>

<p><strong><code>agree</code>、<code>spurious</code>、<code>saturated</code> 三类占比能把各实验组排出次序，<code>blind</code> 占比则不能。</strong>域内/OOD 的相关系数分别为：<code>agree</code> @@MI302e3931@@/@@MI302e3932@@，<code>spurious</code> @@MI302e3738@@/@@MI302e3832@@，<code>saturated</code> @@MI302e3539@@/@@MI302e3734@@，<code>blind</code> @@MI302e3135@@/@@MI2d302e3031@@。我们把 <code>blind</code> 相关之弱归因于上述取舍：评分标准侧实验组的 <code>blind</code> 占比最高，OOD 得分却高于 GRPO 与引导侧基线（表 2）。</p>

<p><strong>引导提前撤回，评分标准更新集中在前期，采样则给一半任务降权。</strong>挂载的引导字段在第 @@MI3735@@ 步达到峰值，平均每任务 @@MI312e36@@ 个；没有批评器时，字段数会一直贴近上限，直到每次降档。到第 @@MI333530@@ 步——还在第 @@MI333735@@ 步最后一次降档之前——已有 @@MI38365c25@@ 的任务不带任何引导字段。被接受的评分标准更新从第一个窗口的 @@MI317b2c7d323430@@ 次降到最后一个窗口的 @@MI313430@@ 次，其中 <code>create</code> 集中在前期。到第 @@MI353030@@ 步，@@MI35325c25@@ 的任务权重低于满权，@@MI385c25@@ 处在最低档。我们把提前撤回归因于批评器在目标离开 <code>blind</code> 之后接受 <code>drop</code>，把 <code>create</code> 的减少归因于时间索引向提议器表明已有现成准则可供修订。</p>

<p><strong>带记忆的批评器让被翻转的评分标准更新保持少见。</strong>翻转率最终为 HarnessRL @@MI312e365c25@@、AMARIS++ @@MI31382e325c25@@，而同时去掉批评器与记忆为 @@MI32322e335c25@@。没有批评器时，翻转率虽低于这一水平，却从第一个窗口的 @@MI362e385c25@@ 升到最后一个窗口的 @@MI31342e315c25@@。我们把这一上升归因于缺少批评器：记忆能让提议器看到早先的翻转，但只有批评器会拒绝重复的更新。harness 记忆还为被接受的 rollout 更新所挂载 <code>&lt;reference&gt;</code> 字段中的 @@MI35385c25@@ 提供了跨任务供体。对于有检索证据支撑的候选更新，批评器接受 @@MI37315c25@@；检索不到高于阈值的内容时，接受率为 @@MI34345c25@@。</p>

<p><strong>标注者认可归因器的标签与被接受的评分标准更新。</strong>多数投票维持了 <code>blind</code>、<code>saturated</code>、<code>spurious</code>、<code>agree</code> 四类标签，比例分别为 @@MI39372e305c25@@、@@MI39382e305c25@@、@@MI38362e305c25@@、@@MI39302e305c25@@；@@MI38322e355c25@@ 的被接受评分标准更新被判定为针对了所诊断的失效。</p>

<figure class="fig-block">
<img src="/images/harnessrl/fig4.webp" alt="图 4" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 4</span>HarnessRL 的训练动态：按引导字段划分的任务比例，每 @@MI313030@@ 步被接受的评分标准更新数，以及被翻转的评分标准更新数（最后一图同时给出 HarnessRL 的消融与 AMARIS++）。</figcaption>
<details class="fig-text">
<summary>图 4 内文字对照（英文原文 → 中文）</summary>
<p><strong>左图：任务按挂载字段的分层（横轴 Training step → 训练步，0–500）</strong></p>
<ul>
<li>左纵轴 Tasks (%) → 任务占比（%），0–100；右纵轴 Ceiling → 字段上限，0–3（对应黑色阶梯虚线）</li>
<li>图例 Fields → 挂载字段数，0 / 1 / 2 / 3，由浅到深四种绿色</li>
</ul>
<p><strong>中图：每 100 步被接受的评分标准更新（纵轴 Accepted rubric updates → 被接受的评分标准更新数）</strong></p>
<ul>
<li>五根柱的合计标注：1,240 / 860 / 510 / 290 / 140 → 依次为第 1 至第 5 个窗口的更新总数</li>
<li>图例（操作类型）：rewrite → 改写；reweight → 调权；split → 拆分；merge → 合并；create → 新建；delete → 删除</li>
</ul>
<p><strong>右图：被翻转的更新（纵轴 Reversed updates (%) → 被翻转的更新占比，0–25）</strong></p>
<ul>
<li>w/o critic &amp; memory → 去掉批评器与记忆（粉线，最高）；AMARIS++ → AMARIS++（紫线）；w/o critic → 去掉批评器（浅粉线）；HarnessRL → HarnessRL（红线，最低，约 1.6%）</li>
</ul>
</details>
</figure>

<p><strong>RQ3：harness 能收回自己的训练开销吗？</strong>对表 2 的每个实验组，我们以每 @@MI313030@@ 步的集群小时数计量 Qwen3.5-4B 的训练成本，并在两个规模上找出各自最佳的 OOD 步。成本拆分为 RL rollout、RL 评判、归因器与提议器、批评器、记忆五项，另外单独报告一次性的记忆冷启动，为 @@MI302e3735@@ 集群小时（图 5 左）。我们把每个实验组的最佳 OOD 得分与达到它所需的集群小时数配对，其中包含记忆冷启动（图 5 右）。所有实验组的 OOD 得分都在第 @@MI353030@@ 步之前见顶，而 GRPO 与所有演化评分标准的方法的域内得分会一直升到第 @@MI353030@@ 步。因此各表是对每个评测集选取最佳检查点。为考虑这种在评测集上的选择，我们也报告各实验组第 @@MI353030@@ 步的检查点。在同等算力下，我们报告：在 HarnessRL 达到其最佳 OOD 检查点所需的集群小时数（含记忆冷启动）之内，每个实验组每 @@MI3235@@ 步评测一次的检查点中最好的 OOD 得分。</p>

<p><strong>每步成本是 GRPO 的 @@MI312e36@@ 倍，但 HarnessRL 到达最佳 OOD 检查点所用的集群小时数少于任何基线。</strong>GRPO 每 @@MI313030@@ 步花费 @@MI342e33@@ 集群小时，HarnessRL 为 @@MI362e37@@。相差的 @@MI322e34@@ 包括：批评器 @@MI312e32@@、归因器与提议器调用 @@MI302e37@@、记忆 @@MI302e34@@，以及更长的带引导 rollout @@MI302e31@@（@@MI332e33@@ 对 @@MI332e32@@）。HarnessRL 在第 @@MI323530@@ 步见顶，用了 @@MI31372e35@@ 集群小时。集群小时数排第二的 AMARIS 在第 @@MI333235@@ 步见顶，用了 @@MI31372e39@@；AMARIS++ 在第 @@MI333030@@ 步，@@MI31382e33@@；GRPO 在第 @@MI343735@@ 步，@@MI32302e34@@（图 5 右）。EvoRubric、SkillRL 与 RuscaRL 分别在第 @@MI333530@@、@@MI343030@@、@@MI343235@@ 步见顶。在 Qwen3.5-9B 上，见顶步的先后次序不变：HarnessRL 第 @@MI323530@@ 步，AMARIS++ 第 @@MI333235@@ 步，GRPO 第 @@MI343735@@ 步。我们把更早见顶归因于 harness 会在奖励信号退化时加以纠正，以及批评器的作用。GRPO 没有这种纠正，演化评分标准的基线则没有批评器。到训练中期，批评器已接受撤回大部分引导，被接受的评分标准更新也从每 @@MI313030@@ 步 @@MI317b2c7d323430@@ 次降到 @@MI353130@@ 次。</p>

<p><strong>不做最佳检查点选择时 HarnessRL 依然最强，在同等算力下也领先 AMARIS++。</strong>第 @@MI353030@@ 步的域内/OOD 得分为：GRPO @@MI35372e38@@/@@MI34332e38@@，RuscaRL @@MI36302e35@@/@@MI34342e32@@，SkillRL @@MI36302e31@@/@@MI34342e35@@，EvoRubric @@MI36302e37@@/@@MI34352e37@@，AMARIS @@MI36302e39@@/@@MI34362e30@@，AMARIS++ @@MI36312e35@@/@@MI34362e34@@，HarnessRL @@MI36342e35@@/@@MI34392e34@@。不做最佳检查点选择时，HarnessRL 在两个评测集上都比 AMARIS++ 高 @@MI2b332e30@@ 个百分点。在 @@MI31372e35@@ 集群小时内，GRPO 在第 @@MI343030@@ 步达到 @@MI34332e38@@ OOD，AMARIS++ 在第 @@MI323235@@ 步达到 @@MI34362e39@@，HarnessRL 在第 @@MI323530@@ 步达到 @@MI34392e38@@。可见每步的额外开销并没有缩小相对 AMARIS++ 的 OOD 领先：同等算力下为 @@MI2b322e39@@ 个百分点，按最佳检查点为 @@MI2b322e38@@ 个百分点。</p>

<figure class="fig-block">
<img src="/images/harnessrl/fig5.webp" alt="图 5" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 5</span>以每 @@MI313030@@ 步集群小时数衡量的 HarnessRL 训练效率，拆分为强化学习循环与 harness 演化器的开销（左），以及到达最佳 OOD 检查点所需的集群小时数（右）。</figcaption>
<details class="fig-text">
<summary>图 5 内文字对照（英文原文 → 中文）</summary>
<p><strong>左图：每 100 步的集群小时数（纵轴 Cluster hours per 100 steps，0–10）</strong></p>
<ul>
<li>横轴七个实验组：GRPO、RuscaRL、SkillRL、EvoRubric、AMARIS、AMARIS++、HarnessRL（红色标注）</li>
<li>柱顶合计：4.3 / 4.9 / 5.1 / 5.4 / 5.5 / 6.1 / 6.7 → 依次为七个实验组每 100 步的总集群小时数</li>
<li>堆叠图例：RL rollout → RL rollout；RL judge → RL 评判；attributor + proposer → 归因器与提议器；critic → 批评器；memory → 记忆；memory cold start (once) → 记忆冷启动（仅一次，HarnessRL 柱顶斜纹块，标注 +0.75 once → 一次性 +0.75）</li>
</ul>
<p><strong>右图：到达最佳 OOD 检查点的集群小时数（纵轴 OOD performance → OOD 性能，44–50；横轴 Cluster hours to best OOD checkpoint → 到达最佳 OOD 检查点的集群小时数，17–22）</strong></p>
<ul>
<li>HarnessRL（红圆，最左上）；AMARIS（橙三角）；AMARIS++（紫菱形）；EvoRubric（棕三角）；SkillRL（绿方块）；RuscaRL（绿方块）；GRPO（灰圆，最右下）</li>
</ul>
</details>
</figure>

<p><strong>RQ4：harness 如何在训练过程中作用于同一个任务？</strong>图 6 追踪了一条随机抽到的训练任务——关于纤维素滤纸的性质，每当 harness 有所动作时，就记录当前评分标准下的组内奖励与神谕质量。由于它的种子准则不是锚定准则，提议器可以对它们施加 <code>delete</code> 或 <code>merge</code>。</p>

<p><strong>每个被接受的主更新都对应它所在步被标出的失效，而组内奖励与神谕质量逐渐背离。</strong>第 @@MI3330@@ 步，针对 <code>spurious</code> 标签的评分标准更新用羟基数与偶联化学两条准则替换了一条种子准则。第 @@MI3535@@ 步，没有任何 rollout 提到偶联反应，于是针对由此得到的 <code>blind</code> 标签，一次 rollout 更新挂载了 <code>&lt;criterion&gt;</code> 与 <code>&lt;reference&gt;</code> 字段。到第 @@MI313330@@ 步，目标准则已被满足，一次 rollout 更新把它们撤下。同样是第 @@MI313330@@ 步，针对 <code>saturated</code> 标签的采样更新把该任务权重降到 @@MI5c67616d6d615f7b317d@@，同时次级评分标准操作合并了芯吸与吸附两条准则，并删除了要求写出反应名称的准则。第 @@MI323630@@ 步，针对 <code>blind</code> 标签的 rollout 更新挂载 <code>&lt;critique&gt;</code> 字段，而针对 <code>spurious</code> 标签的评分标准更新删除了敏感性准则，并恢复了两条偶联化学准则。第 @@MI323830@@ 步，针对要求写出反应名称这条准则的 <code>spurious</code> 标签，评分标准更新把两条偶联化学准则都降到 @@MI2b31@@，并以 @@MI2b32@@ 新建了一条关于滤纸等级（filter grade）的准则。第 @@MI343430@@ 步，归因器把羟基数准则标为 <code>saturated</code>，其余都标为 <code>agree</code>。一次采样更新把任务权重降到 @@MI5c67616d6d615f7b327d@@，另一次次级评分标准操作新建了一条区分「本征性质」与「人为设计性质」的准则。从第 @@MI313330@@ 步到第 @@MI323630@@ 步，组内奖励从 @@MI3130302e30@@ 降到 @@MI33322e38@@，神谕质量却从 @@MI35382e31@@ 升到 @@MI36312e30@@。我们把奖励下降归因于评分标准被改动。由于评分标准与策略都会影响跨步的组内奖励，批评器在固定 @@MI5c7468657461@@ 的同一个记录组上比较当前评分标准与候选评分标准。</p>

<figure class="fig-block">
<img src="/images/harnessrl/fig6.webp" alt="图 6" loading="lazy">
<figcaption class="fig-caption"><span class="fig-no">图 6</span>对一条随机抽样的训练任务「纤维素滤纸的哪些性质使它适合分析与临床用途？」的案例分析：任务采样与挂载的引导（上），用动态演化的评分标准打分的各 rollout 组与神谕质量（中），以及 harness 有所动作的步骤，含标签、rollout 摘录、评分标准操作与被满足或未满足的准则（下）。虚线标出这些步骤。</figcaption>
<details class="fig-text">
<summary>图 6 内文字对照（英文原文 → 中文）</summary>
<p><strong>上图：任务权重与挂载字段（左纵轴 Weight → 权重，0–1.0；右纵轴 Fields → 字段数，0–3）</strong></p>
<ul>
<li>蓝线为任务权重：第 130 步由 1.0 降到 0.61 附近，第 440 步再降到 0.38 附近；四段竖直虚线标出 harness 动作的步骤</li>
<li>绿色色块为挂载的引导字段：约第 55–130 步为 &lt;reference&gt;（→ 参考示例）与 &lt;criterion&gt;（→ 准则），约第 260–375 步为 &lt;critique&gt;（→ 批评）</li>
</ul>
<p><strong>中图：得分（纵轴 Score → 得分，25–100）</strong></p>
<ul>
<li>oracle quality → 神谕质量（灰色虚线圆点）；group reward → 组内奖励（红色实线圆点）</li>
</ul>
<p><strong>下图：harness 动作的四张卡片</strong></p>
<ul>
<li>Step 30: spurious → 第 30 步：虚假。delete: point-of-care use → 删除「床旁使用」；create: three hydroxyls per unit +2, adsorption vs covalent +2, name the reaction +2 → 新建三条 +2 准则：每个单元三个羟基、区分吸附与共价结合、写出反应名称；✗ three hydroxyls / ✓ capillary wicking / ✗ name reaction → 未满足「三个羟基」、满足「毛细芯吸」、未满足「写出反应名称」</li>
<li>Step 130: saturated → 第 130 步：饱和（与上一张卡片之间为 merge → 合并）。merge: capillary wicking + adsorption vs covalent → wicking + immobilization +3 → 合并「毛细芯吸」与「区分吸附与共价结合」为「芯吸与固定化 +3」；delete: name the reaction → 删除「写出反应名称」；create: pore size vs analyte diffusion +2, modification for sensitivity +1 → 新建「孔径与待测物扩散 +2」「为灵敏度做修饰 +1」；✓ three hydroxyls / ✓ adsorption vs covalent / ✓ name reaction → 三条旧准则均满足</li>
<li>Step 260: blind + spurious → 第 260 步：盲区与虚假（与上一张卡片之间为 reweight → 调权）。reweight: three hydroxyls per unit +2 to +1, wicking + immobilization +3 to +1 → 把「每个单元三个羟基 +2」与「芯吸与固定化 +3」都降到 +1；delete: pore size vs analyte diffusion, modification for sensitivity → 删除「孔径与待测物扩散」与「为灵敏度做修饰」；create: adsorption vs covalent +2, name the reaction +2 → 新建「区分吸附与共价结合 +2」「写出反应名称 +2」；✗ wicking + immobilization / ✗ pore size vs diffusion / ✓ three hydroxyls → 未满足「芯吸与固定化」与「孔径与扩散」，满足「三个羟基」</li>
<li>Step 440: saturated → 第 440 步：饱和（与上一张卡片之间为 create → 新建）。create: intrinsic vs engineered +2 → 新建「本征性质与人为设计性质 +2」；✓ three hydroxyls / ✓ intrinsic vs engineered / ✓ wicking + immobilization → 三条准则均满足</li>
</ul>
</details>
</figure>

## 4　相关工作

<p><strong>演化评分标准的 RL。</strong>基于评分标准的 RL 用自然语言准则奖励开放式生成（Gunjal et al., 2026; Huang et al., 2025; Viswanathan et al., 2025; Liu et al., 2026; Li et al., 2026b; Chen et al., 2026b），而针对固定评分标准的奖励黑客（Mahmoud et al., 2026; Wang et al., 2026e）促使研究者让准则与任务分布随策略一起演化。一条路线根据策略的回答重写评分标准（Guan et al., 2026; Wu et al., 2026a; Wang et al., 2026a; Wang et al., 2026b; Chen et al., 2026c）。EvoRubric（Guan et al., 2026）为开放式生成做准则的剪除与再生，AMARIS（Wu et al., 2026a）则通过一个记忆增强的循环修订评分标准。另一条路线让评分标准生成器与评判模型或策略协同演化，针对每一次比较自适应地生成评分标准，或把评分标准排成课程（Xu et al., 2026; Li et al., 2026a; Jia et al., 2026; Krishnan et al., 2026）。Rubric-ARM（Xu et al., 2026）让 RL 在评分标准生成器与按该生成器所出评分标准打分的评判模型之间交替，OpenRS（Jia et al., 2026）则为每一对回答构建一份评分标准。第三条路线按优先级、难度或期望学习增益调整任务分布（Schaul et al., 2016; Gao et al., 2026; Sundaram et al., 2026; Yu et al., 2026c; Zeng et al., 2026），SEC（Chen et al., 2026d）让课程随策略一起演化。HarnessRL 则是在同一个训练时 harness 中同时调整任务采样、rollout 引导与评分准则，并把每一类归因出的失效转交给能通过更新解决它的那个接口。</p>

<p><strong>脚手架式 rollout 与带特权信息的 rollout。</strong>脚手架式 rollout 改变被采样组的构成，使组内出现能获奖的回答（Yu et al., 2026b; Cui et al., 2025; Zhou et al., 2025; Qu et al., 2026）；评分标准演化则改变定义奖励的准则。一条路线在不改变输入的情况下塑造 rollout 组（Yu et al., 2026b; Cui et al., 2025）。DAPO（Yu et al., 2026b）对奖励不携带任何优势的组重新采样，熵控制（Cui et al., 2025）防止策略熵坍缩。另一条路线把带特权的上下文放进策略的输入（Zhou et al., 2025; Xia et al., 2026; Agrawal et al., 2026; Nath et al., 2025; Hou et al., 2026; Qu et al., 2026; Yu et al., 2026a）。RuscaRL（Zhou et al., 2025）用评分标准为探索搭脚手架，并按时间表让脚手架淡出；SkillRL（Xia et al., 2026）用递归累积的技能增广 rollout。更近期，自蒸馏把带引导的探索与无引导的策略绑在一起（Zhao et al., 2026; Dilkes et al., 2026）。OPSD（Zhao et al., 2026）把同策略自蒸馏用于带引导的推理，ICE（Dilkes et al., 2026）把以指令为条件的探索蒸馏进无条件的策略。HarnessRL 只在批评器测出重新采样的组上奖励上升之后才挂载引导字段，并在目标准则离开 <code>blind</code>、去掉字段后奖励仍留在容差内时，比自身时间表要求的更早撤回该字段。</p>

<p><strong>训练时 harness。</strong>智能体 harness 通常指在推理时把模型与它的环境连接起来的基础设施，例如接口、脚手架与记忆（Wang et al., 2025a; Wang et al., 2026c; Gong et al., 2026a）；harness 相关研究（Zhou et al., 2026; Liu et al., 2025a）也把它当作一个待设计与学习的配置。除了推理，近期工作把 harness 带进了训练。一条路线为冻结模型设计推理时 harness（Yang et al., 2024; Suzgun &amp; Kalai, 2024; Wang &amp; Liu, 2025）。SWE-agent（Yang et al., 2024）为软件工程任务给模型提供智能体–计算机接口，Meta-Prompting（Suzgun &amp; Kalai, 2024）用任务无关的提示词为模型搭脚手架。另一条路线从智能体轨迹中演化 harness（Ning et al., 2026; Luo et al., 2026b; Shi et al., 2026; Wang &amp; Liu, 2026）。EvoHarness-RL（Ning et al., 2026）为长程智能体学习一个自演化的运行时 harness，HarnessBank（Luo et al., 2026b）在门控验证下检索一个 harness 变体的基因库。更近期，harness 在策略训练过程中自适应（Jiang et al., 2026; Luo et al., 2026a; Chen et al., 2026a; Yu et al., 2026d）。EvoTrainer（Chen et al., 2026a）让策略与一个训练时 harness 协同演化，后者对记录下来的运行做诊断与干预；harness 与模型的协同演化（Yu et al., 2026d）则在 harness 变化时纠正同策略 rollout。HarnessRL 正是这样一种训练时 harness，其 harness 记忆以本次运行的 rollout 与更新历史作为证据。不同之处在于，即时批评器在把每个主候选更新纳入 @@MI5c6d61746863616c7b487d5f7b742b317d@@ 之前，先在当前冻结策略上测量它。</p>

## 5　结论

<p>我们提出 HarnessRL，一个通过任务采样、rollout 引导与评分准则与策略协同演化的训练时 harness。harness 记忆提供任务内历史与跨任务证据，harness 演化器用它们把每次奖励失效归因到能通过更新解决它的接口；随后即时批评器只在测出候选更新对当前冻结策略的影响之后才接受它。我们还整理了 <code>Rubric-Mix-10k</code>，一个覆盖医学、科学、写作、角色扮演与指令遵循五个领域的训练与评测套件，包含带种子评分标准的训练任务，以及每个领域的留出任务与一个 OOD 基准。大量实验表明，在两个模型规模上，HarnessRL 在域内与 OOD 评测上都优于最强基线。其训练动态显示，相对 GRPO，它的各类失效占比更低、奖励–神谕一致率更高，被翻转的评分标准更新始终少见；在效率上，它以少于任何基线的集群小时数、约 GRPO 一半的步数到达最佳 OOD 检查点。</p>

## 致谢

<p>本工作得到阿里巴巴研究实习生计划（Alibaba Research Intern Program）支持。</p>

<details id="glossary" class="refs-collapsed">
<summary>术语对照<span class="refs-count">英文原词 → 本文译法，按主题分组</span></summary>
<details class="translation-note">
<summary>说明：本表的用途与口径</summary>
<p>本表汇总全文出现的英文术语及其在本文中的<strong>固定译法</strong>，供阅读时反查，避免同一概念在不同章节出现多种说法。标注「保留英文」者，全文不译，读者直接按英文理解即可；标注「保留英文标签」者，是论文用等宽字体标记的类别名（如 <code>blind</code>），正文保留原词，首次出现处给出中文释义。术语的中文释义以本文实际用法为准，与其他文献的译法可能不同。</p>
</details>
<p class="table-note"><strong>一、核心概念与三个角色</strong></p>
<div class="table-wrap">
<div class="scroll">
<table class="data">
<thead>
<tr>
<th class="l">英文原词</th>
<th class="l">本文译法</th>
<th class="l">含义</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l">HarnessRL</td>
<td class="l">保留英文</td>
<td class="l">本文方法名：以训练时 harness 调控强化学习循环的框架</td>
</tr>
<tr>
<td class="l">training-time harness</td>
<td class="l">训练时 harness</td>
<td class="l">在训练过程中随策略一起演化的一套训练侧配置，由任务采样、rollout 引导、评分标准三个接口组成</td>
</tr>
<tr>
<td class="l">harness evolver</td>
<td class="l">harness 演化器</td>
<td class="l">把一步的证据转换成下一份 harness 的模块，含归因器、提议器、即时批评器三个角色</td>
</tr>
<tr>
<td class="l">harness memory</td>
<td class="l">harness 记忆</td>
<td class="l">为每次任务抽取保留一条记录的训练时记忆，含 rollout 历史、评分标准历史、训练动态</td>
</tr>
<tr>
<td class="l">attributor</td>
<td class="l">归因器</td>
<td class="l">为每条准则贴上 blind / saturated / spurious / agree 标签，并把失效交给对应接口</td>
</tr>
<tr>
<td class="l">proposer</td>
<td class="l">提议器</td>
<td class="l">按标签构造每个接口的候选更新（或 noop），并按批评器的测量结果重新提议</td>
</tr>
<tr>
<td class="l">just-in-time (JIT) critic</td>
<td class="l">即时批评器</td>
<td class="l">在接受候选更新前，先在参数冻结的当前策略上测量其效果</td>
</tr>
<tr>
<td class="l">interface</td>
<td class="l">接口</td>
<td class="l">harness 的一个可调分量，本文指任务采样、rollout 引导、评分标准三者</td>
</tr>
<tr>
<td class="l">rollout</td>
<td class="l">rollout</td>
<td class="l">策略对某任务采样出的一条回答（或一次采样过程）</td>
</tr>
<tr>
<td class="l">rollout group</td>
<td class="l">rollout 组</td>
<td class="l">同一任务采出的 J 条 rollout 构成的组</td>
</tr>
<tr>
<td class="l">rubric</td>
<td class="l">评分标准</td>
<td class="l">一组带权重的自然语言准则；rubric 与 criterion 是上下位概念</td>
</tr>
<tr>
<td class="l">criterion / criteria</td>
<td class="l">准则</td>
<td class="l">评分标准中的单条判断项，评判模型对每条独立给出 0/1 分</td>
</tr>
<tr>
<td class="l">seed rubric</td>
<td class="l">种子评分标准</td>
<td class="l">训练开始前由数据源自带的评分标准，作为 harness 演化的起点</td>
</tr>
<tr>
<td class="l">anchor criteria</td>
<td class="l">锚定准则</td>
<td class="l">文本由记忆冷启动固定、只允许调权的种子准则</td>
</tr>
<tr>
<td class="l">training reward</td>
<td class="l">训练奖励</td>
<td class="l">按当前评分标准算出的奖励，用于策略更新</td>
</tr>
<tr>
<td class="l">reward hacking</td>
<td class="l">奖励黑客</td>
<td class="l">拿到高分却不代表质量提升，如利用表层线索</td>
</tr>
</tbody>
</table>
</div>
</div>
<p class="table-note"><strong>二、三个接口与记号</strong></p>
<div class="table-wrap">
<div class="scroll">
<table class="data">
<thead>
<tr>
<th class="l">英文原词</th>
<th class="l">本文译法</th>
<th class="l">含义</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l">task sampling @@MI705f74@@</td>
<td class="l">任务采样</td>
<td class="l">在固定任务库上分配概率的接口</td>
</tr>
<tr>
<td class="l">rollout guidance @@MI675f74@@</td>
<td class="l">rollout 引导</td>
<td class="l">在任务后挂载带特权信息的引导字段的接口</td>
</tr>
<tr>
<td class="l">rubric @@MI635f74@@</td>
<td class="l">评分标准</td>
<td class="l">规定评判模型按哪些准则、以何种权重打分的接口</td>
</tr>
<tr>
<td class="l">task bank @@MI5c6d61746863616c7b447d@@</td>
<td class="l">任务库</td>
<td class="l">固定的训练任务集合</td>
</tr>
<tr>
<td class="l">task weight @@MI775f745e69@@</td>
<td class="l">任务权重</td>
<td class="l">非负权重，归一化后给出采样概率</td>
</tr>
<tr>
<td class="l">importance-sampling correction @@MI755f74@@</td>
<td class="l">重要性采样修正</td>
<td class="l">@@MI312f284e705f745e6929@@，使重新分配采样不改变目标的期望</td>
</tr>
<tr>
<td class="l">prioritized experience replay</td>
<td class="l">优先经验回放</td>
<td class="l">按优先级而非均匀分布采样的做法，带重要性采样修正</td>
</tr>
<tr>
<td class="l">privileged guidance</td>
<td class="l">带特权信息的引导</td>
<td class="l">把通常拿不到的信息（准则、示例、批评）附加到输入</td>
</tr>
<tr>
<td class="l">&lt;criterion&gt;</td>
<td class="l">保留英文</td>
<td class="l">引导字段：由目标准则改写的约束</td>
</tr>
<tr>
<td class="l">&lt;reference&gt;</td>
<td class="l">保留英文</td>
<td class="l">引导字段：该任务或供体任务的正例、反例回答</td>
</tr>
<tr>
<td class="l">&lt;critique&gt;</td>
<td class="l">保留英文</td>
<td class="l">引导字段：上一组 rollout 的不足之处</td>
</tr>
<tr>
<td class="l">donor task</td>
<td class="l">供体任务</td>
<td class="l">通过语义索引借出正反例样本的相关任务</td>
</tr>
<tr>
<td class="l">time index</td>
<td class="l">时间索引</td>
<td class="l">以任务文本为键，返回该任务早先的记录</td>
</tr>
<tr>
<td class="l">semantics index</td>
<td class="l">语义索引</td>
<td class="l">以准则文本的嵌入为键，返回余弦相似度不低于阈值的前 k 条相关准则</td>
</tr>
<tr>
<td class="l">signed weight @@MI5c6c616d6264615f7b742c6d7d@@</td>
<td class="l">带符号权重</td>
<td class="l">可正可负的准则权重，负权重惩罚不希望出现的行为</td>
</tr>
<tr>
<td class="l">negative-weight criteria</td>
<td class="l">负权重准则</td>
<td class="l">权重为负的准则</td>
</tr>
<tr>
<td class="l">discriminative mass</td>
<td class="l">区分质量</td>
<td class="l">把当前 rollout 组区分开的准则所占比例</td>
</tr>
<tr>
<td class="l">group-relative advantage</td>
<td class="l">组内相对优势</td>
<td class="l">奖励在本组内标准化后得到的优势</td>
</tr>
<tr>
<td class="l">token-level importance ratio</td>
<td class="l">token 级重要性比率</td>
<td class="l">当前策略与采样策略在同一 token 上的概率比</td>
</tr>
</tbody>
</table>
</div>
</div>
<p class="table-note"><strong>三、四类失效与评判</strong></p>
<div class="table-wrap">
<div class="scroll">
<table class="data">
<thead>
<tr>
<th class="l">英文原词</th>
<th class="l">本文译法</th>
<th class="l">含义</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l">non-discriminative reward</td>
<td class="l">无判别力的奖励</td>
<td class="l">组内奖励一致，几乎不剩学习信号</td>
</tr>
<tr>
<td class="l">blind</td>
<td class="l">保留英文标签（盲区）</td>
<td class="l">准则全员不满足，奖励无对比</td>
</tr>
<tr>
<td class="l">saturated</td>
<td class="l">保留英文标签（饱和）</td>
<td class="l">准则全员满足，奖励无区分度</td>
</tr>
<tr>
<td class="l">spurious</td>
<td class="l">保留英文标签（虚假）</td>
<td class="l">奖励拉开了差距，但排序与真实质量不符</td>
</tr>
<tr>
<td class="l">agree</td>
<td class="l">保留英文标签（一致）</td>
<td class="l">奖励排序与神谕排序一致，或该步不构成失效</td>
</tr>
<tr>
<td class="l">oracle judge</td>
<td class="l">神谕评判模型</td>
<td class="l">仅用于分析的更强评判模型，不读评分标准，只做两两比较</td>
</tr>
<tr>
<td class="l">oracle ranking</td>
<td class="l">神谕排序</td>
<td class="l">按组内胜场数给出的 rollout 排序</td>
</tr>
<tr>
<td class="l">oracle quality</td>
<td class="l">神谕质量</td>
<td class="l">对固定对照回答的归一化胜率乘以 100</td>
</tr>
<tr>
<td class="l">reward-oracle agreement</td>
<td class="l">奖励–神谕一致率</td>
<td class="l">奖励顺序与神谕顺序一致的回答对占比，即 agree 占比</td>
</tr>
<tr>
<td class="l">tied-reward pair</td>
<td class="l">奖励相同的回答对</td>
<td class="l">组内两条 rollout 得分相同</td>
</tr>
<tr>
<td class="l">reward-separated pair</td>
<td class="l">奖励拉开的回答对</td>
<td class="l">组内两条 rollout 得分不同</td>
</tr>
<tr>
<td class="l">superficial compliance</td>
<td class="l">表面合规</td>
<td class="l">只做表面迎合而不满足实质要求</td>
</tr>
<tr>
<td class="l">length gaming</td>
<td class="l">拉长篇幅</td>
<td class="l">靠写得长拿分</td>
</tr>
<tr>
<td class="l">sycophancy / over-refusal</td>
<td class="l">迎合 / 过度拒答</td>
<td class="l">在立场上取巧的两种方式</td>
</tr>
</tbody>
</table>
</div>
</div>
<p class="table-note"><strong>四、操作、判据与统计</strong></p>
<div class="table-wrap">
<div class="scroll">
<table class="data">
<thead>
<tr>
<th class="l">英文原词</th>
<th class="l">本文译法</th>
<th class="l">含义</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l">reweight / add / drop</td>
<td class="l">调权 / 挂载 / 移除</td>
<td class="l">采样与引导的原子操作</td>
</tr>
<tr>
<td class="l">create / rewrite / delete / merge / split</td>
<td class="l">新建 / 改写 / 删除 / 合并 / 拆分</td>
<td class="l">评分标准的六种操作</td>
</tr>
<tr>
<td class="l">noop</td>
<td class="l">保留英文</td>
<td class="l">该接口不做更新</td>
</tr>
<tr>
<td class="l">memory cold start</td>
<td class="l">记忆冷启动</td>
<td class="l">训练前用种子策略跑一遍训练集，得到采样档位与接受区间</td>
</tr>
<tr>
<td class="l">acceptance band</td>
<td class="l">接受区间</td>
<td class="l">批评器接受更新的效果范围 @@MI5b5c766172657073696c6f6e5f7b5c6d617468726d7b6c6f777d7d2c5c766172657073696c6f6e5f7b5c6d617468726d7b686967687d7d5d@@</td>
</tr>
<tr>
<td class="l">null variation</td>
<td class="l">零假设波动</td>
<td class="l">无真实差异时的涨落，用于定接受区间的下界</td>
</tr>
<tr>
<td class="l">reversal rate</td>
<td class="l">翻转率</td>
<td class="l">被接受的评分标准更新中，撤销近期同准则更新的比例</td>
</tr>
<tr>
<td class="l">secondary rubric operation</td>
<td class="l">次级评分标准操作</td>
<td class="l">附在主更新之外的评分标准操作</td>
</tr>
<tr>
<td class="l">switching arm</td>
<td class="l">切换组</td>
<td class="l">一个接口改用已发表规则、另两个接口仍由演化器控制的对照组</td>
</tr>
<tr>
<td class="l">component / interface ablation</td>
<td class="l">组件消融 / 接口消融</td>
<td class="l">分别去掉组件或只保留部分接口的对照实验</td>
</tr>
<tr>
<td class="l">best checkpoint</td>
<td class="l">最佳检查点</td>
<td class="l">评测表现最好的训练步快照</td>
</tr>
<tr>
<td class="l">seed mean</td>
<td class="l">种子均值</td>
<td class="l">三个随机种子结果的平均</td>
</tr>
<tr>
<td class="l">cluster hours</td>
<td class="l">集群小时</td>
<td class="l">16 节点（每节点 8 张 H100 80GB）集群的实际耗时小时数</td>
</tr>
<tr>
<td class="l">matched compute</td>
<td class="l">同等算力</td>
<td class="l">在 HarnessRL 达到最佳 OOD 检查点所用集群小时内比较各方法</td>
</tr>
<tr>
<td class="l">paired bootstrap / permutation test</td>
<td class="l">配对 bootstrap / 置换检验</td>
<td class="l">两种显著性检验方法</td>
</tr>
<tr>
<td class="l">Kendall's @@MI5c746175@@ / Cohen's @@MI5c6b61707061@@</td>
<td class="l">保留英文</td>
<td class="l">排序一致性 / 标注一致性系数</td>
</tr>
<tr>
<td class="l">Spearman correlation</td>
<td class="l">Spearman 相关</td>
<td class="l">秩相关系数</td>
</tr>
<tr>
<td class="l">in-domain held-out / OOD</td>
<td class="l">域内留出 / 分布外</td>
<td class="l">域内留出评测与分布外评测</td>
</tr>
<tr>
<td class="l">wall-clock hours</td>
<td class="l">实际耗时小时数</td>
<td class="l">与 GPU 小时相区别的墙钟时间</td>
</tr>
</tbody>
</table>
</div>
</div>
<p class="table-note"><strong>五、数据集、基准与方法名</strong></p>
<div class="table-wrap">
<div class="scroll">
<table class="data">
<thead>
<tr>
<th class="l">英文原词</th>
<th class="l">本文译法</th>
<th class="l">含义</th>
</tr>
</thead>
<tbody>
<tr>
<td class="l">Rubric-Mix-10k</td>
<td class="l">保留英文</td>
<td class="l">本文整理的训练与评测套件，五领域，训练集 8,600 条</td>
</tr>
<tr>
<td class="l">GRPO / DAPO</td>
<td class="l">保留英文</td>
<td class="l">基线：静态评分标准的强化学习 / 无条件重采样的改进</td>
</tr>
<tr>
<td class="l">RuscaRL / SkillRL</td>
<td class="l">保留英文</td>
<td class="l">基线：引导侧方法，分别用清单脚手架与累积技能</td>
</tr>
<tr>
<td class="l">EvoRubric / AMARIS / AMARIS++</td>
<td class="l">保留英文</td>
<td class="l">基线：评分标准侧方法；AMARIS++ 同时调三个接口但无跨任务记忆与批评器</td>
</tr>
<tr>
<td class="l">SEC</td>
<td class="l">保留英文</td>
<td class="l">基线：用难度赌博机演化课程的方法</td>
</tr>
<tr>
<td class="l">Qwen3.5-4B / Qwen3.5-9B</td>
<td class="l">保留英文</td>
<td class="l">被训练的策略模型</td>
</tr>
<tr>
<td class="l">gemma-4-31B-it / Claude Sonnet 5</td>
<td class="l">保留英文</td>
<td class="l">冻结的训练评判模型与骨干 / 神谕评判模型</td>
</tr>
<tr>
<td class="l">bge-base-en-v1.5 / ChromaDB</td>
<td class="l">保留英文</td>
<td class="l">语义索引的嵌入模型 / 向量数据库</td>
</tr>
<tr>
<td class="l">HealthBench / RaR / RubricHub / ResearchQA / LongWriter-Zero</td>
<td class="l">保留英文</td>
<td class="l">五个训练任务来源</td>
</tr>
<tr>
<td class="l">MedQA / GPQA-Diamond / WritingBench / RoleBench / IFBench</td>
<td class="l">保留英文</td>
<td class="l">五个领域的 OOD 基准</td>
</tr>
</tbody>
</table>
</div>
</div>
</details>

<details id="references" class="refs-collapsed">
<summary>参考文献<span class="refs-count">[1]–[86]，共 86 条，保留英文原文</span></summary>
<details class="translation-note">
<summary>译注：参考文献的处理方式</summary>
<p>按既定约定，参考文献<strong>条目保留英文原文</strong>（作者、标题、出处、年份、arXiv 编号）不做翻译，以保持可检索与可核对；正文引用按原文的作者–年份格式给出，如 Guan et al., 2026。全文共 86 条，编号 [1]–[86] 仅为阅读索引，与原文的字母顺序一致（原 PDF 不含编号，按作者姓氏排序）。</p>
</details>
<ul class="refs">
<li>[1] Priyank Agrawal, Ankur Samanta, Shervin Ghasemlou, Boris Vidolov, Jalaj Bhandari, Kavosh Asadi, Daniel Jiang, and Aditya Modi. Off-context GRPO: Learning to reason on hard problems using privileged information. <em>arXiv preprint arXiv:2607.19313</em>, 2026.</li>
<li>[2] Rahul K. Arora, Jason Wei, Rebecca Soskin Hicks, Preston Bowman, Joaquin Quiñonero-Candela, Foivos Tsimpourlas, Michael Sharman, Meghan Shah, Andrea Vallone, Alex Beutel, Johannes Heidecke, and Karan Singhal. HealthBench: Evaluating large language models towards improved human health. <em>arXiv preprint arXiv:2505.08775</em>, 2025.</li>
<li>[3] Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, Nicholas Joseph, Saurav Kadavath, Jackson Kernion, Tom Conerly, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, Tristan Hume, Scott Johnston, Shauna Kravec, Liane Lovitt, Neel Nanda, Catherine Olsson, Dario Amodei, Tom Brown, Jack Clark, Sam McCandlish, Chris Olah, Ben Mann, and Jared Kaplan. Training a helpful and harmless assistant with reinforcement learning from human feedback. <em>arXiv preprint arXiv:2204.05862</em>, 2022.</li>
<li>[4] Yushi Bai, Jiajie Zhang, Xin Lv, Linzhi Zheng, Siqi Zhu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. LongWriter: Unleashing 10,000+ word generation from long context LLMs. In <em>International Conference on Learning Representations (ICLR)</em>, 2025.</li>
<li>[5] Guhong Chen, Yingcheng Shi, Yongbin Li, Binhua Li, Xander Xu, Hu Wei, Shiwen Ni, Min Yang, and Jieping Ye. EvoTrainer: Co-evolving LLM policies and training harnesses for autonomous agentic reinforcement learning. <em>arXiv preprint arXiv:2606.03108</em>, 2026a.</li>
<li>[6] Hao Chen, Ziyu Han, Yukun Yan, Qingfu Zhu, Maosong Sun, and Wanxiang Che. From holistic evaluation to structured criteria: Rubrics across the evolving LLM landscape. <em>arXiv preprint arXiv:2606.08625</em>, 2026b.</li>
<li>[7] Jiangwang Chen, Zixin Song, Junlin Liu, Shuaiyu Zhou, Haiyan Wu, Haihan Shi, Chenxi Zhou, Hanqing Li, Xiao Yang, Da Zhu, Guanjun Jiang, Hai Wan, and Xibin Zhao. DecoEvo: Score-decoupled co-evolution of solver and rubric-generator skills in text space. <em>arXiv preprint arXiv:2607.25675</em>, 2026c.</li>
<li>[8] Xiaoyin Chen, Jiarui Lu, Minsu Kim, Dinghuai Zhang, Jian Tang, Alexandre Piché, Nicolas Gontier, Yoshua Bengio, and Ehsan Kamalloo. Self-evolving curriculum for LLM reasoning. In <em>Conference on Language Modeling (COLM)</em>, 2026d. arXiv:2505.14970.</li>
<li>[9] Ganqu Cui, Yuchen Zhang, Jiacheng Chen, Lifan Yuan, Zhi Wang, Yuxin Zuo, Haozhan Li, Yuchen Fan, Huayu Chen, Weize Chen, Zhiyuan Liu, Hao Peng, Lei Bai, Wanli Ouyang, Yu Cheng, Bowen Zhou, and Ning Ding. The entropy mechanism of reinforcement learning for reasoning language models. <em>arXiv preprint arXiv:2505.22617</em>, 2025.</li>
<li>[10] DeepSeek-AI. DeepSeek-V4: Towards highly efficient million-token context intelligence. <em>arXiv preprint arXiv:2606.19348</em>, 2026.</li>
<li>[11] Xiang Deng, Jeff Da, Edwin Pan, Yannis Yiming He, Charles Ide, Kanak Garg, Niklas Lauffer, Andrew Park, Chetan Rane, Karmini Sampath, Maya Krishnan, Srivatsa Kundurthy, Sean Hendryx, Zifan Wang, Chen Bo Calvin Zhang, Noah Jacobson, Bing Liu, and Brad Kenstler. SWE-Bench Pro: Can AI agents solve long-horizon software engineering tasks? In <em>Proceedings of the 43rd International Conference on Machine Learning</em>, 2026.</li>
<li>[12] Jim Dilkes, Vahid Yazdanpanah, and Sebastian Stein. Instruction-conditioned exploration for reinforcement learning with self-distillation to an unconditioned policy. <em>arXiv preprint arXiv:2608.02087</em>, 2026.</li>
<li>[13] Damon Falck, Samer Sabri, Anja Surina, Thom Foster, Anya Sims, Sam Devlin, Dylan Rogers, Tantum Collins, Kaloyan Aleksiev, Louis Kirsch, et al. Training AI scientists to replicate research. <em>arXiv preprint arXiv:2608.13331</em>, 2026.</li>
<li>[14] Zhaolin Gao, Joongwon Kim, Wen Sun, Thorsten Joachims, Sid Wang, Richard Yuanzhe Pang, and Liang Tan. Prompt curriculum learning for efficient LLM post-training. In <em>International Conference on Learning Representations (ICLR)</em>, 2026.</li>
<li>[15] Gemma Team. Gemma 4 technical report. <em>arXiv preprint arXiv:2607.02770</em>, 2026.</li>
<li>[16] Sitong Gong, Caixin Kang, Tianyu Yan, Guo Chen, Bo Zheng, Kaipeng Zhang, Yunzhi Zhuge, Xiang Ruan, Huchuan Lu, and Yifei Huang. GROVE: Growing and reasoning over temporally stratified memory from streaming video experience. <em>arXiv preprint arXiv:2608.02392</em>, 2026a.</li>
<li>[17] Sitong Gong, Tianyu Yan, Caixin Kang, Bo Zheng, Xiang Ruan, Huchuan Lu, Kaipeng Zhang, Yoichi Sato, and Yifei Huang. Vinci2: Providing proactive assistance in continuous egocentric videos. In <em>European Conference on Computer Vision</em>, 2026b. URL &lt;a href="https://arxiv.org/abs/2607.11523" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://arxiv.org/abs/2607.11523&lt;/a&gt;.</li>
<li>[18] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models. <em>arXiv preprint arXiv:2407.21783</em>, 2024.</li>
<li>[19] Xin Guan, Xiaomeng Hu, Shen Huang, Zhenyi Wang, Bo Zhang, Zijian Li, Pengjun Xie, Bo Liu, and Jiuxin Cao. EvoRubric: Self-evolving rubric-driven RL for open-ended generation. <em>arXiv preprint arXiv:2605.29847</em>, 2026.</li>
<li>[20] Anisha Gunjal, Anthony Wang, Elaine Lau, Vaskar Nath, Yunzhong He, Bing Liu, and Sean Hendryx. Rubrics as rewards: Reinforcement learning beyond verifiable domains. In <em>International Conference on Learning Representations (ICLR)</em>, 2026.</li>
<li>[21] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bingxuan Wang, Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chong Ruan, Damai Dai, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Honghui Ding, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jingchang Chen, Jingyang Yuan, Jinhao Tu, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong, Kai Hu, Kaichao You, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao, Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen, R. L. Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, S. S. Li, Shuang Zhou, Shaoqing Wu, Tao Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, W. L. Xiao, Wei An, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xiaowen Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y. K. Li, Y. Q. Wang, Y. X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Ying Tang, Yukun Zha, Yuting Yan, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhicheng Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. <em>Nature</em>, 645(8081):633–638, 2025. doi: &lt;span class="ltx_ref ltx_nolink ltx_Url ltx_ref_self"&gt;10.1038/s41586-025-09422-z.</li>
<li>[22] Jinkun Hou, Zhuo Liu, Huimin Ren, Hongsheng Xin, Pan Zhou, and Kun Zhan. RISE-RL: Rubric-informed selective exploration for open-ended reinforcement learning. <em>arXiv preprint arXiv:2608.09123</em>, 2026.</li>
<li>[23] Zenan Huang, Yihong Zhuang, Guoshan Lu, Zeyu Qin, Haokai Xu, Tianyu Zhao, Ru Peng, Jiaqi Hu, Zhanming Shen, Xiaomeng Hu, Xijun Gu, Peiyi Tu, Jiaxin Liu, Wenyu Chen, Yuzhuo Fu, Zhiting Fan, Yanmei Gu, Yuanyuan Wang, Zhengkai Yang, Jianguo Li, and Junbo Zhao. Reinforcement learning with rubric anchors. <em>arXiv preprint arXiv:2508.12790</em>, 2025.</li>
<li>[24] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In <em>The Thirteenth International Conference on Learning Representations</em>, 2025.</li>
<li>[25] Ruipeng Jia, Yunyi Yang, Wen Wang, Yuxin Wu, Yongbo Gai, Siyuan Tao, Mengyu Zhou, Jianhe Lin, Xiaoxi Jiang, and Guanjun Jiang. Open rubric system: Scaling reinforcement learning with pairwise adaptive rubric. <em>arXiv preprint arXiv:2602.14069</em>, 2026.</li>
<li>[26] Pengcheng Jiang, Zhiyi Shi, Kelly Hong, Xueqiang Xu, Jiashuo Sun, Jimeng Sun, Hammad Bashir, and Jiawei Han. Harness-1: Reinforcement learning for search agents with state-externalizing harnesses. <em>arXiv preprint arXiv:2606.02373</em>, 2026.</li>
<li>[27] Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, and Jiawei Han. Search-R1: Training LLMs to reason and leverage search engines with reinforcement learning. <em>arXiv preprint arXiv:2503.09516</em>, 2025.</li>
<li>[28] Di Jin, Eileen Pan, Nassim Oufattole, Wei-Hung Weng, Hanyi Fang, and Peter Szolovits. What disease does this patient have? a large-scale open domain question answering dataset from medical exams. <em>Applied Sciences</em>, 11(14):6421, 2021.</li>
<li>[29] Caixin Kang, Yifei Huang, Liangyang Ouyang, Mingfang Zhang, Ruicong Liu, and Yoichi Sato. Can MLLMs read the room? a multimodal benchmark for assessing deception in multi-party social interactions. <em>arXiv preprint arXiv:2511.16221</em>, 2025. URL &lt;a href="https://arxiv.org/abs/2511.16221" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://arxiv.org/abs/2511.16221&lt;/a&gt;.</li>
<li>[30] Caixin Kang, Tianyu Yan, Sitong Gong, Mingfang Zhang, Liangyang Ouyang, Ruicong Liu, Bo Zheng, Huchuan Lu, Kaipeng Zhang, Yoichi Sato, and Yifei Huang. Perception or prejudice: Can MLLMs go beyond first impressions of personality? <em>arXiv preprint arXiv:2605.22109</em>, 2026. URL &lt;a href="https://arxiv.org/abs/2605.22109" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://arxiv.org/abs/2605.22109&lt;/a&gt;.</li>
<li>[31] Tejas Krishnan, Sumeet Ramesh Motwani, Charles London, Suhaas M. Bhat, Huitian Jiao, Philip Torr, Riashat Islam, Christopher Summerfield, Christian Schroeder de Witt, Qilong Gu, and Shital Shah. Rubric curriculum RL: Exploiting the generation-verification gap in non-verifiable domains. In <em>International Conference on Machine Learning (ICML)</em>, 2026.</li>
<li>[32] Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison, Faeze Brahman, Lester James V. Miranda, Alisa Liu, Nouha Dziri, Shane Lyu, Yuling Gu, Saumya Malik, Victoria Graf, Jena D. Hwang, Jiangjiang Yang, Ronan Le Bras, Oyvind Tafjord, Chris Wilhelm, Luca Soldaini, Noah A. Smith, Yizhong Wang, Pradeep Dasigi, and Hannaneh Hajishirzi. Tülu 3: Pushing frontiers in open language model post-training. In <em>Conference on Language Modeling (COLM)</em>, 2025.</li>
<li>[33] Shuyue Stella Li, Rui Xin, Teng Xiao, Yike Wang, Rulin Shao, Zoey Hao, Melanie Sclar, Sewoong Oh, Faeze Brahman, Pang Wei Koh, and Yulia Tsvetkov. EvoLM: Self-evolving language models through co-evolved discriminative rubrics. <em>arXiv preprint arXiv:2605.03871</em>, 2026a.</li>
<li>[34] Sunzhu Li, Jiale Zhao, Huimin Ren, Zhenlin Wei, Yang Zhou, Jingwen Yang, Shunyu Liu, Kaike Zhang, and Chen Wei. RubricHub: A comprehensive and highly discriminative rubric dataset via automated coarse-to-fine generation. In <em>Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)</em>, pp. 31320–31344, 2026b.</li>
<li>[35] Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. In <em>International Conference on Learning Representations (ICLR)</em>, 2024.</li>
<li>[36] Bang Liu, Xinfeng Li, Jiayi Zhang, Jinlin Wang, Tanjin He, Sirui Hong, Hongzhang Liu, Shaokun Zhang, Kaitao Song, Kunlun Zhu, et al. Advances and challenges in foundation agents: From brain-inspired intelligence to evolutionary, collaborative, and safe systems. <em>arXiv preprint arXiv:2504.01990</em>, 2025a.</li>
<li>[37] Tianci Liu, Ran Xu, Tony Yu, Ilgee Hong, Carl Yang, Tuo Zhao, and Haoyu Wang. OpenRubrics: Towards scalable synthetic rubric generation for reward modeling and LLM alignment. In <em>Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)</em>, pp. 17417–17437, 2026. doi: &lt;span class="ltx_ref ltx_nolink ltx_Url ltx_ref_self"&gt;10.18653/v1/2026.acl-long.791.</li>
<li>[38] Zexi Liu, Jingyi Chai, Xinyu Zhu, Shuo Tang, Rui Ye, Bo Zhang, Lei Bai, and Siheng Chen. ML-Agent: Reinforcing LLM agents for autonomous machine learning engineering. <em>arXiv preprint arXiv:2505.23723</em>, 2025b.</li>
<li>[39] Haochen Luo, Yi Huang, Sichun Luo, Fengyuan Liu, Lei Li, Zefa Hu, Junlan Feng, and Qi Liu. Harness-aware self-evolving: Co-evolving model weights, harness, and task solutions. <em>arXiv preprint arXiv:2607.03935</em>, 2026a.</li>
<li>[40] Xiaotian Luo, Dizhan Xue, Fengxingyu Wang, Chuanrui Hu, and Yafeng Deng. Harnessbank: Semantic gene-bank search with gated verification for agent-harness self-evolution. <em>arXiv preprint arXiv:2607.13683</em>, 2026b.</li>
<li>[41] Anas Mahmoud, MohammadHossein Rezaei, Zihao Wang, Anisha Gunjal, Bing Liu, and Yunzhong He. Reward hacking in rubric-based reinforcement learning. <em>arXiv preprint arXiv:2605.12474</em>, 2026.</li>
<li>[42] Vaskar Nath, Elaine Lau, Anisha Gunjal, Manasi Sharma, Nikhil Baharte, and Sean Hendryx. Adaptive guidance accelerates reinforcement learning of reasoning models. <em>arXiv preprint arXiv:2506.13923</em>, 2025.</li>
<li>[43] Xuying Ning, Dongqi Fu, Tianxin Wei, Hanqing Zeng, Yuanchen Bei, Bingxuan Li, Zihao Li, Qifan Wang, Xiang Shen, Yifan Wu, Jiayi Liu, Hong Li, Yinglong Xia, Xiangjun Fan, Hanghang Tong, and Jingrui He. EvoHarness-RL: Learning self-evolving runtime harness for long-horizon LLM agents. <em>arXiv preprint arXiv:2608.05446</em>, 2026.</li>
<li>[44] OpenAI, Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. OpenAI o1 system card. <em>arXiv preprint arXiv:2412.16720</em>, 2024.</li>
<li>[45] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul F. Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. In <em>Advances in Neural Information Processing Systems</em>, volume 35, pp. 27730–27744, 2022.</li>
<li>[46] Jiayi Pan, Xingyao Wang, Graham Neubig, Navdeep Jaitly, Heng Ji, Alane Suhr, and Yizhe Zhang. Training software engineering agents and verifiers with SWE-Gym. In <em>International Conference on Machine Learning (ICML)</em>, pp. 47717–47737, 2025.</li>
<li>[47] Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, and Hannaneh Hajishirzi. Generalizing verifiable instruction following. In <em>Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track</em>, 2025. arXiv:2507.02833.</li>
<li>[48] Yuxiao Qu, Amrith Setlur, Virginia Smith, Ruslan Salakhutdinov, and Aviral Kumar. POPE: Learning to reason on hard problems via privileged on-policy exploration. <em>arXiv preprint arXiv:2601.18779</em>, 2026.</li>
<li>[49] Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026. URL &lt;a href="https://qwen.ai/blog?id=qwen3.5" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://qwen.ai/blog?id=qwen3.5&lt;/a&gt;.</li>
<li>[50] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level Google-proof Q&amp;amp;A benchmark. In <em>First Conference on Language Modeling</em>, 2024.</li>
<li>[51] Tom Schaul, John Quan, Ioannis Antonoglou, and David Silver. Prioritized experience replay. In <em>International Conference on Learning Representations (ICLR)</em>, 2016. arXiv:1511.05952.</li>
<li>[52] Zifei Shan and Fangning Shao. A survey on rubric-guided reinforcement learning for language models. <em>arXiv preprint arXiv:2608.27505</em>, 2026.</li>
<li>[53] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. <em>arXiv preprint arXiv:2402.03300</em>, 2024.</li>
<li>[54] Haochen Shi, Xingdi Yuan, and Bang Liu. Evolving programmatic skill networks. <em>arXiv preprint arXiv:2601.03509</em>, 2026.</li>
<li>[55] Shobhita Sundaram, John Quan, Ariel Kwiatkowski, Kartik Ahuja, Yann Ollivier, and Julia Kempe. Teaching models to teach themselves: Reasoning at the edge of learnability. In <em>International Conference on Machine Learning (ICML)</em>, 2026.</li>
<li>[56] Mirac Suzgun and Adam Tauman Kalai. Meta-prompting: Enhancing language models with task-agnostic scaffolding. <em>arXiv preprint arXiv:2401.12954</em>, 2024.</li>
<li>[57] Vijay Viswanathan, Yanchao Sun, Shuang Ma, Xiang Kong, Meng Cao, Graham Neubig, and Tongshuang Wu. Checklists are better than reward models for aligning language models. In <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, volume 38, 2025.</li>
<li>[58] Beining Wang, Weihang Su, Hongtao Tian, Hao Kong, Tao Yang, Ting Yao, Qingyi Pan, Yueyue Wu, Qingyao Ai, Min Zhang, and Yiqun Liu. Co-evolving LLM evaluators and policies via DynamicRubric. <em>arXiv preprint arXiv:2607.20083</em>, 2026a.</li>
<li>[59] Jianze Wang, Kunwang Zheng, Ying Liu, Yu Cao, Qilong Zhang, Jinlong Chen, Hua Yang, and Qianglong Chen. SERPO: Self-evolving rubric policy optimization for open-ended test-time reinforcement learning. <em>arXiv preprint arXiv:2607.26873</em>, 2026b.</li>
<li>[60] Noah Wang, Z.y. Peng, Haoran Que, Jiaheng Liu, Wangchunshu Zhou, Yuhan Wu, Hongcheng Guo, Ruitong Gan, Zehao Ni, Jian Yang, Man Zhang, Zhaoxiang Zhang, Wanli Ouyang, Ke Xu, Wenhao Huang, Jie Fu, and Junran Peng. RoleLLM: Benchmarking, eliciting, and enhancing role-playing abilities of large language models. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), <em>Findings of the Association for Computational Linguistics: ACL 2024</em>, pp. 14743–14777, Bangkok, Thailand, August 2024a. Association for Computational Linguistics. doi: &lt;span class="ltx_ref ltx_nolink ltx_Url ltx_ref_self"&gt;10.18653/v1/2024.findings-acl.878. URL &lt;a href="https://aclanthology.org/2024.findings-acl.878/" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://aclanthology.org/2024.findings-acl.878/&lt;/a&gt;.</li>
<li>[61] Xiaoqiang Wang and Bang Liu. Oscar: Operating system control via state-aware reasoning and re-planning. In <em>International Conference on Learning Representations</em>, volume 2025, pp. 71417–71439, 2025.</li>
<li>[62] Xiaoqiang Wang and Bang Liu. MemCodex: Self-programming hierarchical memory for language agents. <em>arXiv preprint arXiv:2609.39765</em>, 2026.</li>
<li>[63] Xiaoqiang Wang, Lingfei Wu, Tengfei Ma, and Bang Liu. FAC&lt;sup id="bib.bib63.1" class="ltx_sup"&gt;2&lt;/sup&gt;E: Better understanding large language model capabilities by dissociating language and cognition. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), <em>Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing</em>, pp. 13228–13243, Miami, Florida, USA, November 2024b. Association for Computational Linguistics. doi: &lt;span class="ltx_ref ltx_nolink ltx_Url ltx_ref_self"&gt;10.18653/v1/2024.emnlp-main.734. URL &lt;a href="https://aclanthology.org/2024.emnlp-main.734/" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://aclanthology.org/2024.emnlp-main.734/&lt;/a&gt;.</li>
<li>[64] Xiaoqiang Wang, Suyuchen Wang, Yun Zhu, and Bang Liu. R&lt;sup id="bib.bib64.1" class="ltx_sup"&gt;3&lt;/sup&gt;Mem: Bridging memory retention and retrieval via reversible compression. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), <em>Findings of the Association for Computational Linguistics: ACL 2025</em>, pp. 4541–4557, Vienna, Austria, July 2025a. Association for Computational Linguistics. ISBN 979-8-89176-256-5. doi: &lt;span class="ltx_ref ltx_nolink ltx_Url ltx_ref_self"&gt;10.18653/v1/2025.findings-acl.235. URL &lt;a href="https://aclanthology.org/2025.findings-acl.235/" title="" class="ltx_ref ltx_url ltx_font_typewriter"&gt;https://aclanthology.org/2025.findings-acl.235/&lt;/a&gt;.</li>
<li>[65] Xiaoqiang Wang, Suyuchen Wang, and Bang Liu. LatentHarness: Learning latent actions for memory and reasoning via counterfactual policy distillation. <em>arXiv preprint arXiv:2609.39740</em>, 2026c.</li>
<li>[66] Xiaoqiang Wang, Suyuchen Wang, Yun Zhu, and Bang Liu. System-1.5 reasoning: Traversal in language and latent spaces with dynamic shortcuts. <em>Advances in Neural Information Processing Systems</em>, 38:65328–65351, 2026d.</li>
<li>[67] Xintao Wang, Heng Wang, Yifei Zhang, Xinfeng Yuan, Rui Xu, Jen-Tse Huang, Siyu Yuan, Haoran Guo, Jiangjie Chen, Shuchang Zhou, Wei Wang, and Yanghua Xiao. CoSER: Coordinating LLM-based persona simulation of established roles. In <em>International Conference on Machine Learning (ICML)</em>, pp. 64822–64858, 2025b.</li>
<li>[68] Xuekang Wang, Zhuoyuan Hao, Shuo Hou, Hao Peng, Juanzi Li, and Xiaozhi Wang. Reproducing, analyzing, and detecting reward hacking in rubric-based reinforcement learning. <em>arXiv preprint arXiv:2606.04923</em>, 2026e.</li>
<li>[69] Peilin Wu, Xinlu Zhang, Kun Wan, Wentian Zhao, Gang Wu, Xinya Du, and Zhiyu Chen. AMARIS: A memory-augmented rubric improvement system for rubric-based reinforcement learning. <em>arXiv preprint arXiv:2605.18592</em>, 2026a.</li>
<li>[70] Yuhao Wu, Yushi Bai, Zhiqiang Hu, Roy Ka-Wei Lee, and Juanzi Li. LongWriter-Zero: Mastering ultra-long text generation via reinforcement learning. In <em>International Conference on Learning Representations (ICLR)</em>, 2026b. arXiv:2506.18841.</li>
<li>[71] Yuning Wu, Jiahao Mei, Ming Yan, Chenliang Li, Shaopeng Lai, Yuran Ren, Zijia Wang, Ji Zhang, Mengyue Wu, Qin Jin, and Fei Huang. WritingBench: A comprehensive benchmark for generative writing. In <em>Advances in Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track</em>, 2025.</li>
<li>[72] Peng Xia, Jianwen Chen, Hanyang Wang, Jiaqi Liu, Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xujiang Zhao, Haifeng Chen, Zeyu Zheng, Cihang Xie, and Huaxiu Yao. SkillRL: Evolving agents via recursive skill-augmented reinforcement learning. <em>arXiv preprint arXiv:2602.08234</em>, 2026.</li>
<li>[73] Ran Xu, Tianci Liu, Zihan Dong, Tony Yu, Ilgee Hong, Carl Yang, Linjun Zhang, Tuo Zhao, and Haoyu Wang. Alternating reinforcement learning for rubric-based reward modeling in non-verifiable LLM post-training. In <em>International Conference on Machine Learning (ICML)</em>, 2026.</li>
<li>[74] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report. <em>arXiv preprint arXiv:2505.09388</em>, 2025.</li>
<li>[75] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In <em>Advances in Neural Information Processing Systems (NeurIPS)</em>, volume 37, pp. 50528–50652, 2024.</li>
<li>[76] Junlin Yang, Che Jiang, Yu Fu, Tianwei Luo, Can Ren, Weizhi Wang, Kaikai Zhao, Hongyi Liu, Yuxin Zuo, Yuru Wang, et al. Frontis-MA1: Training an AI4AI model towards recursive self-improvement in machine learning engineering. <em>arXiv preprint arXiv:2607.28568</em>, 2026.</li>
<li>[77] Li S. Yifei, Allen Chang, Chaitanya Malaviya, and Mark Yatskar. ResearchQA: Evaluating scholarly question answering at scale across 75 fields with survey-mined questions and rubrics. <em>Transactions of the Association for Computational Linguistics</em>, 14:1365–1389, 2026. doi: &lt;span class="ltx_ref ltx_nolink ltx_Url ltx_ref_self"&gt;10.1162/tacl.a.732.</li>
<li>[78] Linhao Yu, Tianmeng Yang, Siyu Ding, Renren Jin, Naibin Gu, Xiangzhao Hao, Shuaiyi Nie, Deyi Xiong, Weichong Yin, Yu Sun, and Hua Wu. KnowRL: Boosting LLM reasoning via reinforcement learning with minimal-sufficient knowledge guidance. <em>arXiv preprint arXiv:2604.12627</em>, 2026a.</li>
<li>[79] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. DAPO: An open-source LLM reinforcement learning system at scale. <em>Advances in Neural Information Processing Systems</em>, 38:113222–113244, 2026b.</li>
<li>[80] Yuanqiang Yu, Yanzhao Zheng, Zhentao Zhang, Tianze Xu, Chao Ma, Jihuai Zhu, Jiashun Liu, Xinle Deng, Baohua Dong, Hangcheng Zhu, and Ruohui Huang. PAC: Progress-augmented advantage curriculum for multi-task reinforcement learning of LLMs. In <em>Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing (EMNLP)</em>, 2026c.</li>
<li>[81] Zhou Yu, Bin Bi, Shiva Kumar Pentyala, Shubham Mehrotra, Sougata Chaudhuri, Shilpa Bhagavath, Zeyuan Chen, Ran Xu, Phil Mui, James Zhu, and Sitaram Asur. Co-evolving harnesses and models: On-policy correction helps weaker models catch up where imitation fails. <em>arXiv preprint arXiv:2609.09134</em>, 2026d.</li>
<li>[82] Yongcheng Zeng, Zexu Sun, Bokai Ji, Erxue Min, Hengyi Cai, Shuaiqiang Wang, Dawei Yin, Haifeng Zhang, Xu Chen, and Jun Wang. CurES: From gradient analysis to efficient curriculum learning for reasoning LLMs. In <em>International Conference on Learning Representations (ICLR)</em>, 2026. arXiv:2510.01037.</li>
<li>[83] Siyan Zhao, Zhihui Xie, Mengchen Liu, Jing Huang, Guan Pang, Feiyu Chen, and Aditya Grover. Self-distilled reasoner: On-policy self-distillation for large language models. In <em>International Conference on Machine Learning (ICML)</em>, 2026.</li>
<li>[84] Chenyu Zhou, Huacan Chai, Wenteng Chen, Zihan Guo, Rong Shan, Yuanyi Song, Tianyi Xu, Yingxuan Yang, Aofan Yu, Weiming Zhang, Congming Zheng, Jiachen Zhu, Zeyu Zheng, Zhuosheng Zhang, Xingyu Lou, Changwang Zhang, Zhihui Fu, Jun Wang, Weiwen Liu, Jianghao Lin, and Weinan Zhang. Externalization in LLM agents: A unified review of memory, skills, protocols and harness engineering. <em>arXiv preprint arXiv:2604.08224</em>, 2026.</li>
<li>[85] Xuhui Zhou, Hao Zhu, Leena Mathur, Ruohong Zhang, Haofei Yu, Zhengyang Qi, Louis-Philippe Morency, Yonatan Bisk, Daniel Fried, Graham Neubig, and Maarten Sap. SOTOPIA: Interactive evaluation for social intelligence in language agents. In <em>International Conference on Learning Representations (ICLR)</em>, 2024.</li>
<li>[86] Yang Zhou, Sunzhu Li, Shunyu Liu, Wenkai Fang, Kongcheng Zhang, Jiale Zhao, Jingwen Yang, Yihe Zhou, Jianwei Lv, Tongya Zheng, Hengtong Lu, Wei Chen, Yan Xie, and Mingli Song. Breaking the exploration bottleneck: Rubric-scaffolded reinforcement learning for general LLM reasoning. <em>arXiv preprint arXiv:2508.16949</em>, 2025.</li>
</ul>
</details>