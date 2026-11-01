# CRISP: Cliff-awaRe Input-adaptive Sparse Prefilling with Structural-Mass-Motivated Routing

## 文献信息与解析边界

- 版本：arXiv:2609.01925v1，2026-09-01；项目文献索引记录其被接收至 EMNLP 2026 Main，但尚无独立 Anthology 记录。作者姓名顺序存在 arXiv/PDF 首页差异，引用依权威索引。
- 正文：PDF pp. 1–10；附录含补充理论、敏感度、质量与注意力质量分布分析（PDF pp. 11–16）。来源：[本地正文 PDF](../PDFs/Nguyen_2026_CRISP_arXiv2609.01925v1.pdf)。
- 本解析按 PDF 页码导航，覆盖摘要、动机、算法、理论主张、实验、消融、限制与关键附录；数值与公式需回原 PDF核对。这里是中文概述，不复制原文。

## 核心问题与结论

CRISP 针对动态稀疏 **prefill** 中 FlexPrefill 两个设计：用 JSD 在 Vertical-Slash（VS）与 Pooled Estimation（PE）路径间路由；对路径内候选 token 使用累计 attention mass 阈值。作者认为前者产生额外 pooled matmul/softmax/KL 成本，后者遇到 sink mass 和低强度背景噪声时会在“覆盖未到达重要块”与“为达到阈值吸入大量噪声”间失效。CRISP 用 VS 结构位置的质量代理路由，并以 sink-aware noise-floor 阈值选择 VS 索引。

## 章节导航

| 原文部分 | PDF 页 | 主要内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | 动态稀疏预填、mass cliff、两类累计阈值失效 |
| 2 Background、3 Structural-Mass Routing | 2–4 | 稀疏注意力、熵/支持集直觉、Cstruct |
| 4 Navigating the Mass Cliff | 5–7 | sink-aware 选择、复杂度与运行设置 |
| 5 Experiments | 7–9 | 检索、RULER、LongBench、延迟与消融 |
| 6–7 Discussion/Conclusion | 9–10 | 假设适用边界与结论 |
| Appendices B–F | 12–16 | 质量悬崖理论、参数敏感度、更多头分布示例 |

## 正文内容解析

### 摘要与动机（PDF pp. 1–3）

prefill self-attention 随序列长度呈二次计算增长。FlexPrefill 先用代表性 query/key 的两种 attention 估计之间的 JSD 决定 VS/PE，再按累计阈值 γ 在 VS 的竖直/斜线分数或 PE 的扁平分数上取支持集。作者指出后 softmax mass 在块间常呈“重要带—低质量尾部”断层：当 sink 占据多数质量时，γ 可能在选到远程信息前结束；当 sink 质量不那么集中时，累计阈值可能把重要带之后大量背景块也收入集合。只提高 γ 会改变两种失败间的折衷，无法同时消除它们（图 1，PDF p. 2）。

### 方法：路由及两个路径（PDF pp. 3–6）

1. **Cstruct 路由。** 对抽样 query 的 proxy attention，将落在结构候选位置（论文使用前 128 个 sink tokens 与末 128 个 recent tokens）上的 mass 求平均。超过 τproxy 则走 VS，否则走 PE。作者将其作为直接测量 proxy attention 结构质量的信号，以替代 JSD 的间接分布差异。对 Llama-3.1-8B 与 Qwen2.5-7B 的分析中，Cstruct 与 JSD 路由一致率分别报告为 94.0% 与 88.1%（表 1，PDF p. 4）。作者同时承认其对应关系是当前测试模型上的经验规律，不是 softmax 的普遍定理。
2. **VS 路径的 sink-aware 阈值。** 仍分别计算 vertical 与 slash block scores；先排除首尾保护块，用其余块质量估计每块平均噪声底 μ；仅保留高于 αμ 的块，并设最小预算 kmin。该路径不再累计到 γ。论文的“noise-floor”及线性背景累积分析见正文 §4 和附录 B。
3. **PE 路径。** 仍按 FlexPrefill 的全局 pooled attention 近似、排序与 γ 累计选点。改动重点在 VS 路径。
4. **组合逻辑。** 算法 1 的输入含 τproxy、γ、α；作者测试配置使用 block size 128，kmin=1024（每方向至少 8 blocks），τproxy=0.2、γ=0.95；α=1.0偏准确率，α=1.25偏速度，另测 α=1.5（PDF pp. 4、7）。

### 实验与结果（PDF pp. 5–9）

- **模型/基准：** Llama-3.1-8B、Qwen2.5-7B；InfiniteBench、LongBench、RULER。该论文评估稀疏 attention 本身，非多页 PDF 证据标注或页组预算任务。
- **对照：** FlashAttention dense、MInference、FlexPrefill γ=0.95 与 γ=0.97；消融单独替换路由、单独替换阈值。
- **质量：** 在作者报告的 InfiniteBench 聚合分数上，CRISP α=1.0 对 Llama 接近 dense（48.7 对 48.6），对 Qwen 为 28.7 对 24.0；LongBench 与 RULER 结果随模型和 α 改变。检索子任务有若干对 FlexPrefill 的恢复，作者表 3 报告 passage retrieval 等提升（PDF p. 7）。
- **效率：** 单张 H100 80GB，attention-only 计时，64K–512K 输入。α=1.25 在 262K/512K 报告比 FlexPrefill γ=0.95 快 13–17%；512K 的最高报告加速为 5.30×，相对 FlashAttention 的 attention-only 数值，不应写成端到端系统加速。短上下文收益接近持平，作者建议对短 prompt 按长度启用门限（PDF pp. 7–8）。
- **消融：** Cstruct 单独应用会让 Llama 的部分任务下降；noise-floor 单独常有益；两项合用可恢复其交互造成的退化（表 5，PDF p. 8）。

### 结论与作者列出的限制（PDF pp. 9–10）

作者将 Cstruct、sink-aware noise-floor 与 mass cliff 视为贡献。边界包括：实验主要在两个 7–8B 模型；sink-free/gated attention 不满足 Cstruct 与低熵—结构位置对应假设；不同 heads 可能混合 VS/PE 结构；方法只处理 prefill，未扩展逐 token decode；PE 路径和 α 自适应仍留待研究。故不能把“质量悬崖”结论泛化到无 sink 架构，也不能把其性能结果外推到 4090 或 PDF QA。

## 对当前候选题目的影响

1. 这是**直接的动态稀疏 prefill 近邻**，将显著收窄“基于 attention mass 的新页预算规则”的可主张空间。它已经研究 query 采样得到的 prefill attention、阈值预算、块级选择与质量—时延边界。
2. 论文的块是固定 token blocks，不是语义 PDF 页；没有按 PDF 页边界计数、跨页证据召回指标或多页文档 QA。可能差异只能写成可核查的“页面边界分组下，query 条件连接预算对答案证据保留/质量—成本的影响”，而不能称首次 query-aware sparse prefill 或首次动态预算。
3. 当前实现草稿若继续使用 coverage 阈值，必须解释为何与 FlexPrefill/CRISP 不同，并把 CRISP 加入核心对照；只将累计阈值换成页面权重很可能不够构成新方法。
4. 论文与多页 PDF 任务之间的迁移仍是假设；需要直接验证 query-tile、PDF 页 token range、稀疏 kernel 的正确映射，并报告 selector overhead。

## 已核实与未核实

- 已核对：主算法的两项修改、主要参数、H100 attention-only 延迟、评测模型/基准、消融和作者限制。
- 未核实：作者发布代码在当前框架的算子接口、对 Qwen2.5-VL 多模态位置/图像 token 的直接适配，以及本地硬件运行结果。不得将本文的 H100 结果表述为当前课题可复现的效率保证。
