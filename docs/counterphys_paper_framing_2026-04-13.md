# CounterPhys 论文 Framing 建议

## 结论先行

基于当前仓库状态，最现实、最有把握的论文路线不是“直接投一个强方法论文”，而是下面两条之一：

- 第一选择：`benchmark / task / system` 论文
- 第二选择：`demo / workshop` 论文

如果想冲更强的方法论文，也不是不行，但前提是必须再补一个真正属于你自己的核心模型贡献，而不是“TrafficBots 接进来 + 渲染链接回去”。

一句话判断：

- `现在就整理投稿`：更像 workshop / demo / system
- `再补 benchmark 和评测`：可以变成一篇更完整的 task / benchmark paper
- `再补新模型贡献 + 闭环实验`：才开始像主会方法论文

## 当前仓库最强的资产

你现在已经有的，不是一个单独模型，而是一条完整问题链：

- 部分控制条件下的目标车插入
- 多车未来交互响应
- 回到可编辑三维场景的渲染输出
- 对比视频、轨迹、交互摘要
- 以 `scene23` 为中心的可复现实验底座

这条链最大的价值在于：

- 问题新，且比普通轨迹预测更贴近“编辑后世界会如何变化”
- 结果可视化强，容易说服审稿人理解任务
- 既能讲行为建模，也能讲视频编辑和物理合理性

这条链当前最大的弱点在于：

- 贡献点还没有完全收束
- 评测不够统一
- 主方法还不够“像你的方法”，更像已有方法的系统整合

## 路线 A：最现实的论文

### 类型

`task / benchmark / system` 论文

### 适合你的原因

这条路线最符合你当前 repo 的真实成熟度。你已经有：

- 新任务定义
- 清晰的输入输出协议
- 完整系统链路
- 多个 baseline
- 视觉和轨迹双重结果

这类论文的重点不是“我提出了一个全新的 transformer 模块”，而是：

- 我定义了一个重要且此前没有被系统研究的问题
- 我搭了一个可复现 benchmark
- 我提供了强 baseline 和统一评测
- 我证明这个任务确实难，且现有方法都不够好

### 论文核心主张

我们提出一个新的任务：
在部分控制条件下编辑驾驶场景，要求系统自动补全多车交互响应，并生成视觉真实、物理合理的编辑视频。

### 题目方向

- `CounterPhys: Counterfactual Multi-Agent Driving Scene Editing under Partial Control`
- `CounterPhys: A Benchmark for Physically Plausible Counterfactual Driving Video Editing`
- `CounterPhys: Benchmarking Multi-Agent Response for Editable Driving Scenes`

### 贡献写法

- 提出一个新的驾驶场景编辑设定：`partial-control counterfactual editing`
- 构建统一协议：`target control -> multi-agent response -> rendering`
- 提供 benchmark case、评测指标和基线方法
- 分析现有预测器和闭环 agent 在该任务上的不足

### 这条路线最需要补的内容

- benchmark manifest 做完整
- case 数量扩到一个能说服人的规模
- 指标体系固定下来
- `rule / learned / TrafficBots / oracle` 做统一比较
- 论文里把视觉编辑和行为响应严格分开写清楚

### 这条路线不该贪的内容

- 不要把论文写成“我们提出了一个全新的世界模型”
- 不要把 mesh、shadow、纹理这些次级模块当主贡献
- 不要同时讲语言控制、预测、渲染、仿真四篇论文的故事

### 发表前景判断

- workshop：强
- demo / system：可行
- 如果 benchmark 足够扎实，也有机会投更正式的 dataset / benchmark / system 方向论文

## 路线 B：中等激进的论文

### 类型

`benchmark + method` 混合论文

### 论文核心主张

不仅提出任务，还提出一个专门针对该任务的 `controlled-agent conditioned multi-agent model`。

### 什么叫“专门针对该任务”

不是把 `TrafficBots` 原样搬过来，而是要明确加入：

- 一个受控 agent 的未来条件
- 其他 agent 对该受控 agent 的闭环响应
- 与普通 WOMD 预测不同的 counterfactual conditioning 机制

### 最低限度的方法贡献

至少要满足下面三条中的两条：

- 引入 `controlled target future / sparse control / prompt` 的条件注入机制
- 在 rollout 中显式固定受控 agent，其他 agent 自主响应
- 在训练或推理时加入交互合理性约束，而不仅是 open-loop imitation

### 这条路线最像什么论文

“我们提出一个新任务，并给出第一个针对该任务的 scene-level conditional multi-agent baseline。”

### 这条路线现在还缺什么

- 统一的数据导出格式，面向 `controlled target + other agents`
- 一个真正稳定的主干模型
- closed-loop 指标
- 比 `TrafficBots` 原版更贴合任务的 ablation

### 发表前景判断

- 比路线 A 强
- 但要求你有一个明确可复现的方法增量
- 如果方法增量太薄，容易两头不讨好：既不像 benchmark paper，也不像 method paper

## 路线 C：最激进的论文

### 类型

主会方法论文

### 论文核心主张

我们提出一个新的 `controlled-agent conditioned multi-agent world model`，
能够在部分控制条件下生成物理合理、交互一致的多车闭环未来，并驱动真实感驾驶视频编辑。

### 这条路线必须具备的东西

- 一个真正属于你的核心模型
- 明确优于 `TrafficBots / Wayformer / SMART/CAT-K` 中至少一类基线
- 不止 open-loop 结果，要有 closed-loop 结果
- 不止轨迹，要说明为什么这对编辑任务特别重要

### 真正能算方法贡献的候选点

- `target-conditioned latent rollout`
- `counterfactual interaction training objective`
- `partial-control protocol aware decoder`
- `closed-loop response consistency loss`
- `render-aware trajectory scoring`

### 这条路线为什么现在还不够

因为当前最强资产仍然是：

- 任务定义
- 系统链路
- 预测器接入
- 渲染回接

而不是一个已经被证明明显更强的新模型。

### 发表前景判断

- 潜力最高
- 风险也最高
- 如果只做到“把现有多智能体模型接进任务里”，主会审稿人通常不会买账

## 我建议你现在选哪条

我建议你优先按下面顺序考虑：

1. `路线 A`，把论文故事先稳住
2. 如果训练结果明显起来，再升级到 `路线 B`
3. 不建议现在直接按 `路线 C` 写

理由很简单：

- 路线 A 最符合你现有仓库状态
- 路线 A 的论文写作风险最低
- 路线 A 不会浪费你现在已经做出来的系统资产
- 路线 A 做完后，依然可以自然升级到路线 B

## 你现在仓库里的内容怎么映射到论文

### 已经可以成为论文内容的部分

- 问题定义
- partial-control protocol
- benchmark 原型
- 多种响应 baseline
- forecasting-conditioned rendering
- 交互可视化和定性结果

### 可以写进论文但不能当主贡献的部分

- mesh 资产生成
- 贴图质量
- 阴影、边缘融合细节
- 单个场景里某个 demo 视频做得更好

### 现在还不能直接写成主结论的部分

- “我们的方法已经解决了多智能体闭环问题”
- “我们提出了一个新的最强 world model”
- “我们比官方 sim-agent 全面更强”

## 建议的论文结构

### 路线 A 版本

1. 引言：定义 `CounterPhys`
2. 相关工作：驾驶视频编辑、多智能体预测、闭环仿真
3. 任务定义与协议
4. 系统管线
5. benchmark 与评测指标
6. baseline
7. 实验
8. 失败案例与分析

### 路线 B 版本

1. 引言
2. 任务定义
3. controlled-agent conditioned multi-agent model
4. rendering pipeline
5. benchmark 与指标
6. 实验与消融
7. 局限性

## 现在最像论文摘要的一段话

我们研究一个新的驾驶场景编辑问题：在仅给定目标车辆部分控制条件的情况下，系统需要自动补全周围交通参与体的交互式响应，并生成视觉真实且物理合理的编辑后视频。与现有方法通常假设所有车辆未来轨迹已知不同，我们关注更贴近真实应用的 `partial-control` 设定。为此，我们提出 CounterPhys 任务与协议，构建统一的 `target control -> multi-agent response -> rendering` 管线，建立面向交互合理性和视觉真实性的评测基准，并系统比较多类响应模型在该任务上的表现。实验表明，该任务对现有预测与仿真方法提出了新的挑战，也为面向自动驾驶的可控视频编辑提供了一个更合理的研究方向。

## 最务实的下一步

如果你的目标是“先把论文做成”，接下来最值当的事情不是继续加模块，而是：

- 固定论文主线为 `路线 A`
- 把 benchmark 和评测先收完整
- 用 `TrafficBots` 作为强 baseline，而不是现在就把全部赌注压在“自研新模型”上
- 等 baseline 跑出清楚结论，再决定是否升级到 `路线 B`

## 最后的判断

你现在这套东西不是“不能发”，而是“必须换一个正确的发法”。

最危险的写法是：

- 把系统整合写成新模型
- 把工程修补写成方法贡献
- 把 demo 视觉效果当成主要证据

最稳的写法是：

- 承认这是一个新任务
- 承认这是一个系统化 benchmark 和 pipeline
- 用充分实验说明这个任务重要且现有方法不够好

这样反而更容易得到一个站得住的论文版本。
