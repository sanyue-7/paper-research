---
title: "Spark Transformer: Reactivating Sparsity in Transformer FFN and Attention"
author: "Google Research"
year: 2025
journal: "NeurIPS 2025"
tags: [方法/架构优化, 任务/长上下文, 技术/激活稀疏, 技术/FFN优化, 技术/稀疏注意力]
keywords: ["Spark Transformer", "激活稀疏", "统计Top-k", "惰性神经元", "FFN稀疏", "注意力稀疏", "推理加速"]
pdf_link: "[[Spark Transformer Reactivating Sparsity.pdf]]"
related: ["[[2025-MoBA]]", "[[2025-Twilight]]", "[[2025-PaceLLM]]", "[[_MOC-注意力优化]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**在 FFN 和注意力中同时实现统一的高水平激活稀疏：仅 8%FFN 神经元激活 + 每 Token 最多关注 256 个 Token，2.5x FLOPs 降低而模型质量几乎无损。**

## 背景与问题

"惰性神经元"现象：训练好的 Transformer 中每个 Token 只有不到 10% 的 FFN 参数被激活 (Li et al., 2022)。但现代 Transformer 从 ReLU → GELU/SiLU 后失去了自然稀疏性，无法利用这一特性。

现有重新引入稀疏的方法有三大问题：
- 切换回 ReLU → 降低模型质量
- 加 Top-k 掩码 → 排序开销太大，训练显著减速
- 用稀疏预测器 → 增加参数量

## 核心方法

### 1. 统计 Top-k（Statistical Top-k）— 论文的关键算法创新

传统的 Top-k 需要对整个向量做排序（O(n log n)），在训练中不可接受。Spark 的解决方案：

- 假设激活向量的分布近似**高斯分布**（理论+实验验证成立）
- 用高斯分布的 quantile 函数估计 Top-k 阈值：只需计算激活向量的均值和方差，即可估算出"前 k 个最大的值大概是多少"
- 时间复杂度：**线性 O(n)**，无需排序

> 这是论文最优雅的技术贡献：用统计假设替代精确排序，在几乎无质量损失的前提下消除排序瓶颈。

### 2. Spark FFN

| | 标准 Gated FFN | Spark FFN |
|:---|:---|:---|
| 激活方式 | GELU(SiLU) → 无自然稀疏 | 统计 Top-k → 显式稀疏控制 |
| 稀疏率 | ~0% | **92%**（仅 8% 神经元激活） |
| 预测器 | 全维度计算 | 重分配部分维度构建低成本预测器，只用前 r 维预测活跃神经元 |

### 3. Spark Attention

- 每 Token 最多关注 256 个 Token（相比标准自注意力的全量计算）
- 同样用统计 Top-k 选择被关注的 Token
- 重分配 key 嵌入构建低成本预测器

> 在训练完成的 26 层模型中：FFN 和 Attention 都保持高水平稀疏（见图 2），证明训练过程中稀疏模式被成功维持。

### 4. 从 Gemma-2 出发的改造方案

- 基于 Gemma-2 2B 重新预训练 500k 步
- 无需额外参数（FFN 预测器从现有参数重分配，非新增）
- 统计 Top-k 的 soft-thresholding 保证优化连续性

## 结论与思考

**论文核心结果**：

| 指标 | 数值 |
|:---|:---|
| FFN 激活稀疏率 | 92% (仅 8% 激活) |
| Attention 最大关注数 | 256 tokens/query |
| 总体 FLOPs 降低 | **2.5x** |
| CPU 推理加速 | **1.79x** |
| GPU 推理加速 | **1.40x** |
| 质量损失 | **-0.9%**（在标准基准上） |

**好在哪里**：
- ✅ 统计 Top-k 是一个漂亮的数学洞察：高斯分布假设 + 理论正确性证明 + 实验验证，算法优雅
- ✅ 统一框架：同时在 FFN 和 Attention 中实现稀疏，且用同一个统计 Top-k 算法——设计的一致性很好
- ✅ 实用性强：在 Gemma-2 上验证，2.5x FLOPs 降低且质量保持，CPU 边缘部署场景尤其受益

**我的思考**：
- ❓ **与 MoBA 的粒度对比**：这是理解和连接这两篇论文的关键——

| 维度 | MoBA | Spark Transformer |
|:---|:---|:---|
| 注意力稀疏粒度 | **块级**（每个块包含多个 Token） | **Token 级** |
| FFN 是否稀疏 | ❌ 只优化注意力 | ✅ FFN + 注意力双稀疏 |
| 选择机制 | MoE 门控（可学习路由） | 统计 Top-k（免训练的统计估计） |
| 需重新训练 | 两阶段混合训练 | 从头预训练 |
| 部署验证 | ✅ Kimi 生产环境 | ❌ 实验室验证 |

两者本质区别：MoBA 追求"精准选择"（门控学习），Spark 追求"高效稀疏"（统计免训）。在注意力层面，Spark 的 Token 级稀疏粒度比 MoBA 的块级更细。

- ❓ 与 PaceLLM 的有趣对立：Spark 要让 FFN 更稀疏（仅 8% 激活），PaceLLM 要让 FFN 记忆更好（保持跨 Token 激活）。两者恰好从两个极端方向优化 FFN——有趣的问题是：能否在 FFN 中同时实现高稀疏 + 强记忆？
- ❓ 统计 Top-k 能否用到其他场景？如果注意力分布也近似某种分布（如 MoBA 展示的块级注意力），是否可以用统计方法替代门控网络？
- 💡 "惰性神经元"这个观察本身比 Spark 的稀疏方案更发人深省：模型天然有 90%+ 的冗余。这与 Twilight 的"98% Token 剪枝几乎无损"一脉相承——Transformer 比我们想象的更低效。优化空间巨大。

## 概念链接

- [[激活稀疏]] — Spark 的核心理论基础，基于"惰性神经元"现象
- [[Top-p采样与稀疏注意力]] — 与 Twilight 的对比：Spark 用统计估计 Top-k，Twilight 用累积权重 Top-p
- [[2025-MoBA]] — 同为注意力稀疏：MoBA 块级门控选 vs Spark Token 级统计选
- [[2025-Twilight]] — 同为稀疏注意力加速：Spark 面向训练+推理全流程，Twilight 面向推理
- [[2025-PaceLLM]] — 同为 FFN 优化：Spark 追求稀疏化，PaceLLM 追求记忆化——方向相反但可结合
- [[脑启发长上下文优化]] — 与 PaceLLM 共享跨学科视角
