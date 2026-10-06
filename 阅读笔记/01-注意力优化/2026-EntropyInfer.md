---
title: "From Rigid to Dynamic: Entropy-Guided Adaptive Inference for Long-Context LLMs (EntropyInfer)"
author: "Zhanchao Xu, Haoyang Li, Qingfa Xiao, Fei Teng, Chen Jason Zhang, Lei Chen, Qing Li (PolyU, HKUST(GZ), HKUST)"
year: 2026
journal: "arXiv"
tags: [方法/推理效率, 任务/长上下文, 技术/KV-Cache压缩, 技术/稀疏注意力, 技术/自适应计算]
keywords: ["EntropyInfer", "注意力熵", "Rigid/Dynamic头", "自适应预算", "潜在KV压缩", "prefill加速"]
pdf_link: ""
related: ["[[2025-Twilight]]", "[[2025-Sparse-Frontier]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**利用注意力熵将注意力头在线分类为"刚性头/动态头"，在 prefill 阶段按头×片段粒度自适应分配预算，解码阶段用生成 token 而非 prefill token 压缩 KV，端到端加速 2.39x 几乎无损。**

## 背景与问题

现有稀疏注意力/KV 压缩的三大结构性局限（论文的精准概括）：
- **固定模式**（MInference）：假设几何结构，无法适应上下文相关注意力变化
- **全局自适应**（FlexPrefill）：单一阈值套所有头，忽略头间异质性
- **块级重要性**（CritiPrefill）：均匀分配每段预算，把每个头当作同等重要

解码端现有驱逐方法（SnapKV/AdaKV）的盲区：只用 **prefill 阶段的注意力模式**决定驱逐，忽略了生成过程中 token 重要性的动态变化。

## 核心方法

### 1. 关键观察：两种熵模式的头

- **Rigid Heads（刚性头）**：熵在整个输入片段中接近零
- **Dynamic Heads（动态头）**：熵显著波动

**关键：两者分布取决于上下文，无法离线预判** → 必须在线决定。

### 2. Prefill 阶段：熵引导的自适应计算分配

- 以"单个头 × 单个片段"为粒度，用在线注意力熵决定每个 head-segment 的计算预算
- 刚性头（熵低→注意力集中）给少预算，动态头（熵高→分散）给多预算

### 3. Decode 阶段：潜在 KV 缓存压缩

- 用**已生成的输出 token**（而非 prefill token）识别并保留最关键缓存条目
- 克服驱逐方法"只看 prefill 模式"的盲区

## 结论与思考

**论文结论**：
- 在 Llama、Qwen、openPangu 系列上持续优于 SnapKV、AdaKV、CritiPrefill
- >100k token 场景端到端加速最高 **2.39x**，质量损失极小
- 代码开源：https://github.com/SHA-4096/EntropyInfer

**好在哪里**：
- ✅ 洞察精准：三种现有方法的共性缺陷（假设均匀性）被一针见血地指出，且 Rigid/Dynamic 头的发现与注意力文献（retrieval heads、RopeToNope 的层间分工）一致——注意力头的确高度异质
- ✅ 解码压缩的视角创新：用输出 token 而非输入 token 判断 KV 重要性，直击驱逐类方法的盲区（这也是 RocketKV-MT 的出发点）
- ✅ 完全 training-free，消费级 GPU 可复现

**我的思考**：
- ❓ **与 Twilight 的关系**：Twilight 用 Top-p 累积权重决定预算，EntropyInfer 用注意力熵决定预算。两者都是"动态预算"家族，但信号不同（累积概率 vs 熵）。Sparse Frontier 说动态预算"不稳定"，EntropyInfer 却成功——**差异可能在信号选择：熵 vs 累积权重**。这可能是个值得深挖的研究问题
- ❓ **与 RopeToNope 的呼应**：RopeToNope 证明层间分工（NoPE 检索层 vs RoPE 局部层）自发形成；EntropyInfer 的 Rigid/Dynamic 头也是"自发的分工"。**"注意力头异质性是长上下文的核心事实"这个结论越来越强**
- ❓ 复刻可行性：代码开源、training-free、7B 模型可跑，依赖常规 PyTorch。**是目前看到的最易复刻的候选之一**
- 💡 潜在创新点：熵本身是否是最好的"头重要性"信号？与 Sparse Frontier 的"召回率最大化 ≠ 任务损失最优"结合——是否可以用任务损失感知的信号替代熵？

## 概念链接

- [[稀疏注意力]] — EntropyInfer 属于内容感知、自适应预算的稀疏注意力
- [[2025-Twilight]] — 同为动态预算：Top-p 累积权重 vs 熵，信号选择的对比
- [[2025-Sparse-Frontier]] — 评测了 FlexPrefill 动态预算不稳定；EntropyInfer 的熵方案是回应
- [[KV-Cache 压缩]] — 解码端潜在压缩方案
- [[2025-RopeToNope]] — 注意力头/层异质性的另一证据
