# Stratified Sparse Attention: Reducing the Sparse-to-Dense Gap at Extreme Sparsity

## 文献信息与解析边界

- 版本：arXiv:2610.28441v1，2026-10-20；未据此声称同行评审发表。作者和版本以项目文献索引为准。
- 正文 PDF pp. 1–11，附录与补充实验 pp. 16–27。来源：[本地正文 PDF](../PDFs/Joshi_2026_SSA_arXiv2610.28441v1.pdf)。本解析覆盖方法、理论、实验与限制；引用前回原 PDF 核数值。

## 核心问题

SSA 处理长上下文 LLM **decode 阶段**的 KV cache 稀疏读取：确定性 top-k 能抓住高 attention token，却丢掉残余质量；均匀采样覆盖更广，但方差较大。SSA 将高分 token 确定性保留，再按代理分数对残余 KV 进行重要性采样，并对纳入概率作逆概率校正。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–3 | top-k / sampling 缺口、贡献 |
| 2 Related Work、3 Background | 3–5 | 稀疏读取、重要性采样 |
| 4 SSA 算法与理论 | 5–8 | heavy set、残余采样、误差界、内核 |
| 5 Experiments | 8–11 | RULER-HARD、LOFT、LongBench、AIME、decode 延迟 |
| Appendices | 16–27 | 证明、变体及扩展结果 |

## 方法与理论（PDF pp. 4–8）

对每个 query，先由 proxy attention scores 得到概率 qᵢ；找 λ 使 Σᵢ min(1, λqᵢ)=k。满足 λqᵢ≥1 的高分 token 进入 heavy set H。余下预算 m=k−|H| 对 residual R 按归一化 proxy 概率有放回抽样；去重后用 πᵢ=1−(1−pᵢ)ᵐ 计算包含概率，并以 1/πᵢ 校正 attention 估计。方法因此将确定性 exploitation 与随机 exploration 结合，top-k、top-p 和若干混合规则可视为框架特例。

理论部分用残余真实 attention mass、proxy 质量误差和 proposal concentration 来界定输出近似误差；误差随残余采样预算增加而下降。实践实现限制极小包含概率以控制权重方差，作者说明这会引入轻微偏差。完整抽样与概率校正细节见算法 1、PDF pp. 5–8。

工程上每个 KV key 使用 16-byte PQ code 生成 proxy 分数；先 radix top-k，再用分层 chunk→subtile→token 采样缩小扫描开销，去重后收集 KV 并作 online softmax。论文展示 1M context 下 split 数对性能有影响；采样不是零成本（PDF p. 8）。

## 实验与限制（PDF pp. 6、9–11）

- **模型与数据：** Llama-3.1-8B-Instruct、Qwen3.5-4B/9B、Ministral-3-3B/8B，另有 Qwen3.5-27B LongBench；RULER（32K–128K）、LongBench（10K–16K）、LOFT（32K–128K）、AIME。
- **对照：** PQCache (PQ)、vAttention(PQ)、Oracle-top-k 与 dense。多数对照共用 PQ proxy，便于比较预算分配；oracle 直接使用精确分数，仅作上界。
- **质量：** RULER-HARD 50× attention sparsity 下，Ministral-3-8B 的均值由 vAttention(PQ) 32K 的 78.69 到 SSA 84.17；128K 从 63.78 到 69.25，dense 为 89.33 与 81.45（表 1，PDF p. 6）。LOFT attention error 与 LongBench 任务结果亦报告 SSA 优于非 oracle 对照；这些是作者特定实现和模型条件的结果。
- **效率：** 单张 H200，1M context 的 attention decode latency。50×、batch 1 对 FlashInfer 1.79×，batch 16 为 2.96×；20×/10×的收益更低。batch 1 在 128K 仍可能比 FlashInfer 慢，随 context 和 batch 增加才更有利。不可将 H200 decode kernel 数据等同于 prefill 或本地 4090 效率（PDF pp. 9–11）。
- **结论/未来工作：** SSA 与 proxy top-k 方法兼容，作者提出之后加入用户可控的近似质量保证。论文重点是 decode 阶段 KV cache 读取，没有 PDF 语义页分组、跨页 prefill QK 连接预算或证据页对齐评估。

## 对当前候选题目的影响

1. SSA 的输入 query 与每步 KV token 代理分数本身是 query-aware，但该选择发生在自回归 decode；不得把其视为 prefill 页组 mask。
2. 它表明“固定稀疏率下确定性高分 + 残余覆盖”的预算组织已有通用方法。若候选只提出在页间留一部分预算、其余全局 top-k，必须用 SSA 类预算思想及随机残余对照说明差异。
3. 它可能成为 decode 近邻/讨论对象，而不是主比较对象，前提是研究阶段被明确限定为 prefill。

## 已核实与未核实

- 已核对：抽样算法、包含概率校正、分层采样内核、主模型/数据及 H200 decode 数据。
- 未核实：论文代码对 Qwen2.5-VL 的多模态 prefill 适配、本地 kernel 性能、PDF 页边界支持。本文不支持本课题运行成功或 4090 可行性的断言。
