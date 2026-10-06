---
title: "RocketKV: Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression"
author: "Payman Behnam, Yaosheng Fu, Ritchie Zhao, Po-An Tsai, Zhiding Yu, Alexey Tumanov (NVIDIA)"
year: 2025
journal: "arXiv / ICML 相关工作"
tags: [方法/推理效率, 任务/长上下文, 技术/KV-Cache压缩, 技术/稀疏注意力]
keywords: ["RocketKV", "两阶段压缩", "SnapKV", "混合稀疏注意力 HSA", "token驱逐", "top-k选择", "解码加速"]
pdf_link: ""
related: ["[[2025-Sparse-Frontier]]", "[[2025-Twilight]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**两阶段解码压缩：先用 SnapKV 永久驱逐粗粒度不重要的 token，再用提出的混合稀疏注意力（HSA）做细粒度 top-k 动态选择，压缩比最高 400x、端到端加速 3.7x、精度几乎无损。**

## 背景与问题

KV 缓存随序列长度线性增长，成为解码阶段主要瓶颈。现有方法分两类：
- **永久驱逐**（SnapKV 等）：压缩率高但会不可逆丢失 token → 低预算下精度骤降
- **动态选择**（Quest 等）：精度好但需保留完整缓存 → 只省带宽不省内存

关键观察（论文 Figure 1）：现有方法在 token 预算 <1024 时精度远低于 oracle top-k，预测 top-k token 的能力不足。

## 核心方法

### 1. 两阶段压缩架构

```
阶段一：粗粒度永久驱逐（SnapKV）
  → 用观察窗口的聚合注意力分数，永久移除不重要的 KV token（pooling 核 63，比原版 7 大）
  ↓
阶段二：细粒度动态选择（HSA，论文创新）
  → 在驱逐后的 token 集合上做 top-k 稀疏注意力
```

### 2. 混合稀疏注意力（Hybrid Sparse Attention, HSA）

二维缩减（序列维 + 头维）预测 top-k 分数，三步：

1. **预处理**：Key 按序列维分页，存储每页元素级 Kmax/Kmin（沿头维对齐）
2. **近似注意力**：对每个 query 取头维绝对值最大的 k1 个索引 → 用 `max(q·Kmax, q·Kmin)` 估计页内最高分数（Quest 思想 + SparQ 的部分位置计算）→ 沿序列维取 top-k2
3. **稀疏注意力**：从 k2 个索引取原始 K/V 计算

**GQA 兼容**：按注意力组（group）选择，组内头共享选择。

### 3. 自适应压缩分解

- 总压缩比 c 分为两阶段：阶段一 c^r，阶段二 c^(1-r)
- `r = min(0.2 + 0.06·log2(c), 0.8)`：c 小时少驱逐（避免丢失），c 大时多驱逐（SnapKV 更可靠）
- HSA 内部：序列维和头维均匀分摊

## 结论与思考

**论文结论**：

| 指标 | 数值 |
|:---|:---|
| 压缩比 | 最高 400x（256 token 预算，NIAH 100% 准确率） |
| 端到端加速 | A100 上 3.7x，H100 上 3.3x |
| 峰值内存节省 | 32.6% |
| 精度 | 低预算下优于 SnapKV/Quest/SparQ；预算 ≥512 几乎无损 |
| 多轮场景 | RocketKV-MT（不驱逐只选择）精度与 oracle Exact-TopK 相当 |

**好在哪里**：
- ✅ 思想完整：驱逐（省内存）+ 动态选择（保精度）两个互补机制融合，各司其职
- ✅ HSA 的二维缩减设计巧妙：头维缩减（k1）是 SparQ 思路，序列维页选择是 Quest 思路，融合后预测更准
- ✅ 自适应分解机制合理：按压缩比动态平衡两个阶段的负担
- ✅ 预计在无 HBM 的消费级 GPU（RTX 4090/5090）上加速更高——**这正好是用户级复刻场景**！

**我的思考**：
- ❓ **与 Sparse Frontier 结论的呼应**：Sparse Frontier 说"驱逐类通常不如 Quest"，但 RocketKV 用"驱逐+选择"融合打败了两者。这说明**驱逐与选择不是二选一，而是可叠加的**——这是个被忽略的设计空间
- ❓ **复刻可行性评估**：实现基于 gpt-fast 框架（轻量），精度 FP16，消费级 GPU 即可跑。但 HSA 需要自定义 CUDA 内核才能发挥全部效率——**学术复刻（验证精度）简单，工程复刻（验证加速）难**。如果复刻目标只是"重现精度趋势 + 小模型上的速度趋势"，可行性高
- ❓ 创新空间：RocketKV 的两阶段固定使用 SnapKV 做第一阶段，如果用更新的驱逐方法（如 EntropyInfer 的解码压缩）替换，或把 HSA 的预算改成自适应的，就是增量创新点
- 💡 与 Twilight 对比：Twilight 是"估计器+Top-p 剪枝"框架，RocketKV 是"驱逐+Top-k 选择"框架。两者本质都在做"先估分再选 token"，区别在预算决策（动态 p vs 固定 k 分派）

## 概念链接

- [[KV-Cache 压缩]] — 论文核心主题，驱逐+选择两条路线的融合
- [[2025-Sparse-Frontier]] — 评测综述证明驱逐/选择各有限制，RocketKV 融合两者是回应
- [[2025-Twilight]] — 同为 token 选择框架，预算策略不同（Top-p vs 两级分派）
- [[稀疏注意力]] — HSA 属于 decode 阶段的动态稀疏注意力
