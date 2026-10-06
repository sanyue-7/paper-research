---
title: "Twilight: Adaptive Attention Sparsity with Hierarchical Top-p Pruning"
author: "Chaofan Lin, Jiaming Tang, Shuo Yang, Hanshuo Wang, Tian Tang, Boyu Tian, Ion Stoica, Song Han, Mingyu Gao (清华, MIT, UC Berkeley)"
year: 2025
journal: "NeurIPS 2025 (Spotlight)"
tags: [方法/推理效率, 任务/长上下文, 技术/KV-Cache稀疏, 技术/Top-p采样]
keywords: ["Twilight", "Top-p采样", "自适应稀疏注意力", "KV缓存", "层次化剪枝", "核采样", "推理加速"]
pdf_link: "[[Twilight Adaptive Attention Sparsity.pdf]]"
related: ["[[2025-MoBA]]", "[[_MOC-注意力优化]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**将文本生成中的核采样（nucleus sampling）思想引入稀疏注意力：用 Top-p 替代固定 Top-k，根据注意力权重累积动态决定每条 Query 需要保留多少 Token，自适应剪枝最高 98% 的 Token 几乎无损精度。**

## 背景与问题

现有稀疏注意力方法（Quest、H2O、StreamingLLM 等）都使用**固定 Top-k 预算**来选 Token，但存在两个致命缺陷：

- **(a) 不同注意力头分布差异大**：有的头是"聚焦型"（注意力集中在少数 Token），有的是"发散型"（注意力分散在大量 Token）。固定预算导致聚焦型头的预算浪费、发散型头的预算不足
- **(b) 最优预算随运行时刻动态变化**：不同的 Prompt、不同的生成阶段、不同的层，最优 k 都不同

> 论文用实验展示了：预定义 budget 带来的 perplexity 甚至可能比完全不使用稀疏注意力的 Full Attention 在一个更小预算上更差——预算不是越大越好，而是要"刚好够"。

## 核心方法

### 1. Top-p 稀疏注意力

借鉴文本生成中的核采样（Nucleus Sampling, Holtzman et al., 2019）：

| | Top-k | Top-p (Twilight) |
|:---|:---|:---|
| 选择逻辑 | 固定选 k 个注意力分数最高的 Token | 累积注意力权重直到达到阈值 p（如 0.9）|
| 预算 | 静态固定 | 动态自适应 |
| 聚焦型头 | 过度选择（预算浪费） | 少量 Token 即满足 p |
| 发散型头 | 选择不足（信息丢失） | 自动增加预算 |

### 2. 层次化 Select-then-Prune 架构

Twilight 是一个框架，可以**叠加在任何现有稀疏注意力算法上**：

1. **近似注意力估计**：使用池化、量化等技术对 Q/K 做低精度近似，快速估计注意力权重
2. **保守选择器（Selector）**：先选出较大的候选 Token 集合（基于低精度分数）
3. **Top-p 剪枝器（Pruner）**：对候选集应用 Top-p，累积到阈值 p 即停止

核心优化手段：
- INT4 量化 Key 缓存（节省内存 + 加速）
- 基于二分搜索的高效 Top-p Kernel 实现
- 兼容 FlashInfer 和 vLLM

### 3. 四维动态预算

Twilight 展示了 Top-p 预算在四个维度上的动态性：
- **不同 Prompt**：同一模型处理不同任务时的预算截然不同
- **不同 Query**：同一 Prompt 的不同生成步，预算不同
- **不同层**：深层 vs 浅层的预算差异大
- **不同注意力头**：聚焦型头仅需几十个 Token，发散型头需要几百上千

## 结论与思考

**论文结论**：
- 叠加在 Quest/DS/MagicPIG 上后，在 LongBench 上平均预算仅 126~478 个 Token（相比全注意力 32k~128k），但精度不仅不下降，反而偶有提升（+0.3%~+5.7%）
- 98% Token 剪枝率几乎无损精度
- 1.4x 端到端加速，在 offloading 场景下相对基线高达 16x 加速

**好在哪里**：
- ✅ 思想简洁但有效：把一个 NLP 中成熟的技术（核采样）搬到注意力稀疏，不需要复杂的新理论
- ✅ 框架式设计：作为插件叠加在任何现有方法上，不破坏原有系统，实用性极高
- ✅ 定量展示了"固定预算"的荒谬性：四维动态性数据非常有说服力

**我的思考**：
- ❓ **与 MoBA Top-k 的对比**：MoBA 在块级别做 Top-k，Twilight 在 Token 级别做 Top-p。这是两个不同粒度的选择问题——MoBA 的块级选择是否也能从 Top-p 中受益？即"每个 Query 动态决定选几个块"？
- ❓ **与 RopeToNope 的互补空间**：RopeToNope 证明了 RoPE 层应限制感受野（SWA window=4096），Twilight 提供了在不同层/头中动态分配"感受野预算"的机制。将 Twilight 的 Top-p 逻辑用于决定每层 SWA 窗口大小，理论上有吸引力
- ❓ 局限性：Top-p 需要一个近似注意力估计的前置步骤（估计开销 + 量化开销），在小 batch 推理时这个开销可能比节省的注意力计算更大。论文自己也承认了非微小估算开销（Figure 10）
- 💡 设计哲学：Twilight 和 100-LongBench 分享了同一个精神——"不要用一个固定数字来衡量一切"。Twilight 用动态预算替代固定 k，100-LongBench 用 LongScore 替代平均分。

## 概念链接

- [[稀疏注意力]] — Twilight 属于动态自适应稀疏注意力
- [[Top-p采样与稀疏注意力]] — 论文的核心技术迁移
- [[2025-MoBA]] — 同为注意力稀疏：MoBA 固定 Top-k 块 → Twilight 动态 Top-p Token。Twi 可视为对 MoBA 预算策略的升级
- [[KV-Cache 压缩]] — Twilight 在近似注意力估计中使用 INT4 量化 Key
- [[2025-RopeToNope]] — 互补关系：RNope-SWA 限制层间感受野，Twi 可为不同层/头分配动态预算
