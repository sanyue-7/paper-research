---
title: "GATEAU: Selecting Influential Samples for Long Context Alignment"
author: "Shuzheng Si, Haozhe Zhao, Gang Chen, Yunshui Li, Kangyang Luo, Chuancheng Lv, Kaikai An, Fanchao Qi, Baobao Chang, Maosong Sun"
year: 2025
journal: "arXiv preprint (清华大学 & 北京大学 & DeepLang AI)"
tags: [方法/数据筛选, 任务/长上下文, 方法/SFT]
keywords: ["GATEAU", "长上下文对齐", "数据筛选", "同源模型", "样本选择", "长距离依赖"]
pdf_link: "[[GATEAU Selecting Influential Samples for Long Context Alignment.pdf]]"
related: ["[[2024-LongAlign]]", "[[2023-Effective-Long-Context-Scaling]]", "[[2025-LongPo]]", "[[_MOC-对齐训练]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要

GATEAU 针对长上下文对齐中合成长指令数据质量参差不齐的问题，提出一种数据筛选框架。通过 **同源模型引导（HMG）** 和 **上下文感知度量（CAM）** 两个维度衡量样本中长距离依赖关系的丰富程度，选择最有影响力的样本进行 SFT 训练。仅用 10% 的选定数据即可超越全量数据微调性能。

## 背景与问题

- 构建高质量长指令 SFT 数据困难：标注者需理解极长上下文（如 64k token）并提供高质量回复
- 现有合成数据方法（LongAlign 等）缺乏质量控制，引入了不含长距离依赖的低质量样本
- 过往数据筛选方法（Cherry Selection、CaR、LESS）主要针对短样本，忽视了长上下文中的长距离依赖关系这一独特挑战

## 核心方法

**整体思路**：从"生成难度"和"理解难度"两个角度衡量长距离依赖关系的丰富程度，选择最有影响力的样本。

**技术细节**：

1. **同源模型引导（HMG）**
   - 使用**两个同源模型**（共享预训练阶段和架构但上下文窗口不同，如 8k vs 64k 的 LLaMA-3-base）
   - 计算两者对同一回复的困惑度归一化差值
   - 差异越大 → 长距离依赖越丰富 → 样本越有价值
   - 通过引入短窗口模型作对照，消除模型其他能力不足的干扰

2. **上下文感知度量（CAM）**
   - 将长输入分割为 N 个等长片段
   - 计算**重要性分数（IS）**：各片段单独输入时的生成困惑度
   - 计算**注意力权重（Attn）**：生成回复时对各片段的平均注意力
   - **上下文感知得分（CAS）**：重要性分数与注意力权重序列的余弦相似度
   - CAS 高 → 注意力集中在不重要片段 → 长距离依赖导致的理解困难大

3. **综合得分与选择**
   - Score = α·Norm(HMP) + (1-α)·Norm(CAS)
   - 选择得分最高的样本（如 top 10%）进行标准 SFT 训练

## 结论与思考

**论文结论**：
- 仅用 **10% 选定数据**即可超越全量数据（Full-100%）性能
- 在 LongBench-Chat、LongBench、MT-Bench 上一致优于 Cherry Selection、CaR 等基线
- **局限性**：HMG 需要两个同源模型；不适合提升特定能力（如数学问题）

**自我思考**：
- ✅ 亮点：首次将"长距离依赖"作为长上下文数据筛选的核心标准，切中要害
- ✅ HMG + CAM 双维度设计从生成和理解两个角度评估，逻辑完整
- ✅ 实用价值：10% 数据超越全量，显著降低训练成本
- ❓ HMG 需要两个不同上下文窗口的同源模型，应用范围受限
- 💡 与 LongAlign 互补：LongAlign 解决"如何生成数据" → GATEAU 解决"如何筛选数据"

## 概念链接

- [[长上下文对齐 (Long Context Alignment)]] — 课题所属领域
- [[LongAlign]] — GATEAU 用于筛选 LongAlign 数据
- [[同源模型 (Homologous Models)]] — HMG 的核心组件
- [[长距离依赖 (Long-range Dependency)]] — GATEAU 筛选的核心标准
- [[Self-Instruct]] — 合成长指令数据的方法
- [[困惑度 (Perplexity)]] — HMG 和 CAM 使用的度量指标
