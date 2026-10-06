---
title: "PaceLLM: Brain-Inspired Large Language Models for Long-Context Understanding"
author: "Kangcong Li, Peng Ye, Chongjun Tu, Lin Zhang, Chunfeng Song, Jiamin Wu, Tao Yang, Qihao Zheng, Tao Chen (复旦大学, 上海人工智能实验室, 港中文)"
year: 2025
journal: "NeurIPS 2025"
tags: [方法/架构优化, 任务/长上下文, 技术/FFN优化, 技术/脑启发AI]
keywords: ["PaceLLM", "脑启发", "持久活动机制", "皮层专家聚类", "FFN记忆", "长上下文理解", "工作记忆", "激活记忆库"]
pdf_link: "[[PaceLLM Brain-Inspired LLMs for Long-Context.pdf]]"
related: ["[[2025-SparkTransformer]]", "[[2025-RopeToNope]]", "[[2025-LongPo]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**首次将注意力从"注意力机制"转向 FFN 内部：模仿大脑工作记忆和皮层模块化，用激活记忆库解决信息衰减 + 用专家聚类重构 FFN 权重消除语义碎片化，在 LongBench 多文档 QA 上提升 6%。**

## 背景与问题

绝大多数长上下文优化方案都在折腾**注意力机制**（稀疏、压缩、位置编码），但忽略了 FFN 内部的根本性限制：

| 问题 | 表现 | 脑科学类比 |
|:---|:---|:---|
| **瞬态神经激活** | 每个 Token 的 FFN 激活是瞬时的，跨 Token 信息会衰减 | 大脑有多巴胺介导的持续放电来维持工作记忆 |
| **非结构化 FFN 权重** | 不同语义的信息被混在同一个 FFN 矩阵中，token 间语义碎片化 | 大脑皮层有功能模块化：不同区域专精不同任务 |

> 一句话：注意力之外的"记忆"问题被忽视了——模型即使"看到了"长上下文，FFN 也无法有效保持和整合这些信息。

## 核心方法

### 1. 持久活动机制（Persistent Activity, PA）

受前额叶皮层（PFC）神经元持续放电启发：

- 构建**激活记忆库（Activation Memory Bank, AMB）**：存储历史 Token 的 FFN 激活状态
- **检索（Retrieve）**：当前 Token 激活与 AMB 做相似度匹配，找回相关历史激活
- **重用（Reuse）**：将找回的历史激活作为当前 FFN 计算的附加输入
- **更新（Update）**：将当前 Token 的关键激活写入 AMB

> 效果：让跨 Token 的信息保持"活"在 FFN 中，而非在注意力之后就消散

### 2. 皮层专家聚类（Cortical Expert Clustering, CE）

受大脑皮层模块化组织启发：

- 对 FFN 权重矩阵进行聚类重组，将语义相近的神经元归为一个"专家模块"
- 建立跨 Token 的语义依赖关系（同一专家模块在不同 Token 间共享语义空间）
- 缓解非结构化 FFN 导致的语义碎片化

### 3. 两个组件的关系

PA + CE 分别解决 FFN 的两个层次的问题：
- PA → 时间维度：信息如何不随时间衰减
- CE → 空间维度：信息如何在 FFN 内部被组织

### 4. 实施方式

- 无需结构性大修，可作为通用插件附加到任何模型
- 额外参数极少（AMB 只是小型检索库）

## 结论与思考

**论文结论**：
| 指标 | 提升 |
|:---|:---:|
| LongBench 多文档 QA | +6% |
| ∞-Bench 任务 | +12.5~17.5% |
| NIAH 可测量上下文 | 扩展到 200K tokens |

**好在哪里**：
- ✅ 视角独特：几乎所有长上下文论文都在优化注意力，PaceLLM 是第一篇把核心矛头指向 FFN 内部的论文——这是一个被严重忽视的方向
- ✅ 脑科学类比有说服力：工作记忆的"持续放电"和皮层的"模块化组织"不仅是比喻，论文用具体机制（AMB、CE）实现了它们
- ✅ 作为通用插件：不像 MoBA 或 Spark 需要动架构，PA+CE 理论上可以插到任何模型上

**我的思考**：
- ❓ **与其他方法是否互补？** PaceLLM 解决的是 FFN 内部的"记忆保持"问题，而 MoBA/Twilight/RopeToNope 等解决的是注意力中的"信息检索"问题——两者完全可以叠加。一个让模型"不忘记"，一个让模型"能找得到"
- ❓ 与 SparkTransformer 的对比：两者都关注 FFN，但方向完全不同——Spark 追求 FFN 计算效率（稀疏化），PaceLLM 追求 FFN 信息保持能力（记忆化）。可以合并：Spark 的稀疏 FFN + PaceLLM 的 AMB？
- ❓ 跨学科视角的独特价值：从神经科学角度提出的方案是否能启发新类别的模型设计？比如，大脑的海马体记忆巩固机制是否也能建模到 LLM 中？
- 💡 这篇论文的"思路启发价值"可能大于"技术引用价值"。AMB 和 CE 的具体实现可能不是最优的，但提出的问题（FFN 中的信息衰减 + 语义碎片化）此前被整个社区忽视了

## 概念链接

- [[脑启发长上下文优化]] — PaceLLM 的核心方法论
- [[激活稀疏]] — 与 SparkTransformer 共享 FFN 激活分析的基础，但目标相反（PaceLLM 要保持激活，Spark 要稀疏化）
- [[2025-SparkTransformer]] — 同为 FFN 优化：Spark 关注计算效率，PaceLLM 关注信息保持——互补关系
- [[2025-RopeToNope]] — 注意力层间分工 + FFN 记忆增强，理论上可以叠加
- [[2025-LongPo]] — 同为"自演化"思维的不同表现形式
