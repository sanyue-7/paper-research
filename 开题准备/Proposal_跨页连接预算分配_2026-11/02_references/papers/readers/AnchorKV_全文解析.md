# AnchorKV: Training-Free KV Cache Compression via Joint Coverage Diversity and Attention-Based Importance Scoring

## 文献信息与解析边界

- 发表：EMNLP 2026 Main；项目权威索引已注明 Anthology 页面与 PDF 首页题名存在差异，本解析和引用暂以 PDF 首页题名为准。
- 来源：[本地正文 PDF](../PDFs/Wang_2026_AnchorKV.pdf)，PDF 共 16 页；主文 pp. 1–10，附加结果 pp. 11–16。
- 本解析覆盖贡献、方法、关键实验与作者列明的限制；具体表格以原文为准，不复述完整数字表。

## 核心问题

AnchorKV 是训练自由、prefill 结束时执行的 KV cache 压缩方法。它讨论未来 decode query 未知时，单靠 attention importance 会把 cache 堆在少数热点、形成上下文空洞；只按 key 空间多样性则可能留住方向异常但语义弱的 token。它组合时间覆盖、方向多样性和 causal attention importance，在固定保留率下选择 KV token，供后续 decode 共用。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | coverage–importance dilemma |
| 2 Related Work | 2–3 | KV eviction、预算分配、chunk 方法 |
| 3 Methodology | 3–6 | 保护区、分块、anchor score、causal importance、混合打分 |
| 4 Experiments | 6–9 | LongBench、运行成本、消融、块大小 |
| Limitations、Conclusion | 10 | 均匀块配额、alpha 规则及评估范围限制 |
| Appendices | 11–16 | 理论与扩展表格 |

## 方法（PDF pp. 3–6）

1. **上下文分区。** 固定保留前缀区与最近 token；论文默认 `Lprefix=10`、`Lrecent=64`。中部为主要压缩区。
2. **时间块内配额。** 将中段按时间划为块（默认 4096 tokens），在给定总留存率 ρ 下近似均匀给每块配额，并以最大余数法处理取整。设计意图是避免全局 top-k 一次清空大片连续区间。该方案不判断不同块的语义信息密度。
3. **anchor 方向多样性。** 以块内归一化 key 向量的均值方向作单一 anchor，token 分数为 `Dᵢ=1−CosSim(kᵢ, μblock)`。作者将其作为便宜的方向偏离/覆盖代理，而非精确集合覆盖最优解。
4. **causal attention importance。** 对一个 layer/KV head 计算 causal attention，再估计 key token 从有效未来 query 得到的平均 attention。可全量 query，也可以比例 `ρq` 抽样近似。
5. **乘法融合。** `Sᵢ=Dᵢ·Iᵢ^α`；默认 `α=1−ρ`，保留率越低时 importance 惩罚越强。逐块按该分数取预算 token，最后构成压缩 KV。

## 实验结果与限制（PDF pp. 6–10）

- **数据/模型：** LongBench，含单文档、多文档 QA、摘要、synthetic、code 等；Llama-3.1-8B、Qwen2.5-7B、Qwen3.5-9B。保留率 0.1、0.2、0.3；主要基础设施为 KVPress。
- **对照：** H2O、StreamingLLM、SnapKV、KeyDiff、AdaKV-SnapKV 等；Full 与 Approx 两种 query importance 计算。
- **结论：** 作者报告混合方法在多数模型/保留率组合的 LongBench 平均表现优于 attention-only 与 diversity-only 对照。消融中移除多样性或 block partition 会损害若干结果；不同块大小下效果也并非随块变小单调变好（表 4、5）。
- **运行开销：** full causal-importance 版本会增加显著开销。HotpotQA 的端到端计时中，Approx 版本比 Full 快，但仍未普遍快过 SnapKV、StreamingLLM；论文把 Full 定位为偏准确率、Approx 定位为折衷，而非全面速度胜出（PDF p. 7）。
- **作者限制：** 块内预算为均匀分配，未显式适配块的信息密度；α=1−ρ 是简单启发式；评估主要依赖 LongBench，未覆盖更极端长上下文基准；需要更强语义/人工质量评价。

## 与当前候选的关系

1. AnchorKV 是**prefill 后压缩 KV token**；拟议课题是 prefill 中建立 QK 连接 mask，操作对象不同，不能把 token 保留率说成 attention-connection sparsity。
2. 它已把“分块避免上下文空洞 + attention importance 过滤 + 固定总预算”组合成成熟近邻。新方案若仅将时间块替换为 PDF 页、再对页分配预算，方法增量较弱。
3. 它不基于当前问题 query 为每个 query tile 动态分配 QK block 连接，也不测 evidence-page recall。可将“ query→证据页的每 tile 连接分配及固定连接总量下的答案效用”作为差异候选，但需与其 coverage/importance 思路对照，且仍不能声称首次覆盖感知分配。
4. 它的 query 相关注意力估计发生于 prefix causal attention，用于压缩后续 KV；和生成时逐 query 的 Quest、prefill 全图稀疏 mask 要分清。

## 已核实与未核实

- 已核对：保护区、块预算、anchor score、importance score、乘法融合、LongBench 对照、approximation 和作者限制。
- 未核实：公开代码当前实现是否与论文版本一致、对多模态图像页 token 的行为、稀疏 QK 内核或本地资源表现。
