# 主张—证据映射

| 稿件主张 | 依据 | 可写程度 |
|---|---|---|
| 长上下文 prefill 和 decode 的成本不同 | MInference、Quest、Sparse Frontier 官方论文 | 已知背景，引用来源 |
| Query-aware 页选择已经存在 | Quest, ICML 2024 | 已核实；A 以其为直接基线 |
| 稀疏方法的质量/速度权衡受阶段和任务影响 | Sparse Frontier, Findings ACL 2026 | 已核实论文主张；不得转成学校 4090 结果 |
| 动态预算、跨步重要性已有近邻 | Twilight, NeurIPS 2025；Evolving Sparsity, ACL 2026 | 限定新颖性边界 |
| 文档组覆盖约束能提高多证据质量 | 本项目假设 | 仅写 RQ/H，不写结果 |
| A 相比 dense 有真实 decode 加速 | 本项目待测 | 仅写实验与失败条件 |
| HotpotQA 有支持事实标签 | HotpotQA, EMNLP 2018 | 可作离线证据覆盖评估 |
| 4090 足以运行全部设置 | Qwen 官方配置只能支持静态内存估算 | 未确认；必须写 pilot/缩小策略 |

