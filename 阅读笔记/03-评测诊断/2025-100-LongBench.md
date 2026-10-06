---
title: "100-LongBench: Are de facto Long-Context Benchmarks Literally Evaluating Long-Context Ability?"
author: "Wang Yang, Hongye Jin, Shaochen Zhong, Song Jiang, Qifan Wang, Vipin Chaudhary, Xiaotian Han (CWRU, Texas A&M, Rice, UCLA, Meta)"
year: 2025
journal: "ACL 2025 (Findings)"
tags: [数据/评测基准, 任务/长上下文, 方法/评测方法]
keywords: ["100-LongBench", "长度可控评测", "LongScore", "基线能力分离", "长上下文评测", "基准能力", "度量方法论"]
pdf_link: "[[100-LongBench Evaluation.pdf]]"
related: ["[[2024-LongICLBench]]", "[[2024-Loong]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**现有长上下文基准用"平均分"混淆了模型基线能力和真实长上下文能力，100-LongBench 用长度可控设计 + LongScore 度量解耦两者，揭示了"高分模型不一定是好的长上下文模型"这一反直觉事实。**

## 背景与问题

### 被质疑的三大假设

100-LongBench 系统性质疑了现有长上下文评测的三大方法论缺陷：

| # | 被质疑的假设 | 问题本质 | 后果 |
|:---:|:---|:---|:---|
| 1 | **"合成任务能反映真实长上下文能力"** | NIAH/Passkey 类任务中目标内容与填充上下文无关（如在一堆博客中找一串数字），高度人工化 | 评测结果无法代表用户使用 LLM 处理长文档的真实场景 |
| 2 | **"固定长度样本能衡量长上下文能力"** | LongBench 等基准每个样本长度固定，只适用于特定上下文窗口的模型 | 无法确定模型在什么长度下开始崩溃；128k 模型出现后，大量基准"过期" |
| 3 | **"平均分能准确反映长上下文能力"** | 现有指标把基线能力（短文本就强）和长上下文能力（文本变长后还能不能保持）混在一起 | Qwen 2.5-7B 短文本强但 128k 衰得厉害，Llama 3.1-8B 短文本弱但超长文本几乎不衰减——平均分却显示前者更好 |

### 核心动机

论文用一个关键例子说明问题：Llama 3.1-8B 在 Counting Stars 任务上短文本不如 Qwen 2.5-7B，但在 128k/256k 时明显优于后者。传统"平均分"指标会错误地得出 Qwen > Llama 的结论——因为它度量的是"模型综合能力"，而非"承受长上下文的能力"。

## 核心方法

### 1. 长度可控的基准设计

- **5 个长度级别 × 8 个任务 × 100 个样本 = 对每个模型生成 4000 次评测**
- 长度级别：8k、16k、32k、64k、128k
- 数据构造方式：随机选取 1 篇目标文章 + 多篇干扰文章拼接到目标长度，文章顺序随机打乱

| 类型 | 任务 | 评测什么 | 评估方式 |
|:---|:---|:---|:---|
| Key Retrieval | KV Retrieval | 从噪声中提取关键信息 | Accuracy |
| Key Retrieval | Counting Stars | 跨多文档聚合信息并保持顺序 | 多选题 Accuracy |
| Info. Retrieval | Passage Retrieval | 识别哪篇文章对应给定摘要 | Accuracy |
| Info. Retrieval | Passage Count | 在多文档+冗余中统计独立文章数 | Accuracy |
| Info. Comprehension | Single-Doc QA | 在多文档中找到指定文章并回答 | LLM 评分 × Prior Knowledge Filter |
| Info. Comprehension | Multi-Doc QA | 跨文档综合信息回答问题 | LLM 评分 × Prior Knowledge Filter |
| Info. Summarization | Single-Doc Sum | 在多文档中精确定位并摘要 | LLM 评分（Fluency × Precision） |
| Info. Summarization | Multi-Doc Sum | 跨文档综合摘要 | LLM 评分（Fluency × Precision） |

> **Prior Knowledge Filter**：QA 任务中先测"无上下文直接回答"的得分——如果模型不靠长上下文就能答对，该样本从统计中剔除，确保度量的确实是长上下文能力而非知识储备。

### 2. LongScore 度量

**核心公式**：LongScore = 各长度级别上成绩相对于基线能力的衰减

- **Base Ability**：模型在 2k、4k、6k（短上下文）上的表现
- **LongScore**：衡量模型在 8k→128k 上相对基线的性能保持程度
- 直觉：一个模型如果短文本 90 分、128k 时 60 分（LongScore = 衰减 -30），vs 短文本 50 分、128k 时 45 分（LongScore = 衰减 -5），前者绝对分更高但后者才是更好的长上下文模型

## 结论与思考

**核心发现**：**排名倒置——传统指标和 LongScore 给出的排名完全不同**

| 模型 | Base Ability | Avg Score（传统排名） | LongScore（真实长上下文） |
|:---|:---:|:---:|:---:|
| Llama 3.1-70B-Instruct | 67.5 (1) | 52.55 (1) | -22.18 (2) |
| Qwen 2.5-14B-Instruct | 59.1 (2) | 40.77 (3) | **-31.12 (7)** ← 最差之一 |
| **Llama 3.1-8B-Instruct** | 44.0 (7) ← 短文本倒数 | 36.37 (6) | **-17.46 (1)** ← 🏆 长上下文之王 |
| Llama 3.2-1B-Instruct | 28.7 (8) | 20.45 (8) | -28.88 (5) |

> 关键发现：Llama 3.1-8B 短文本排名第 7/8，但长上下文能力排名第 1。Qwen 2.5-14B 短文本排名第 2/8，但长上下文能力排倒数第 2。**如果只看传统平均分，你会得出完全相反的结论。**

**与其他评测的互补关系**：

| 评测 | 特点 | 与 100-LongBench 的差异 |
|:---|:---|:---|
| LongBench | 真实任务，固定长度 | 被 100-LongBench 质疑方法论：固定长度 + 无基线分离 |
| LongICLBench | 极限 ICL 任务，极端难度 | 测的是"能不能"，100-LongBench 测的是"从哪开始不能" |
| Loong | 多文档 QA 评测 | 与 100-LongBench 视角互补，但 100-LongBench 多了度量创新 |
| RULER | 合成任务 + 部分真实任务 | 100-LongBench 质疑其合成任务代表性 |

**好在哪里**：
- ✅ 方法论贡献大：首次系统性地把"基线能力"和"长上下文能力"区分开，填补了评测方法论的核心空白
- ✅ 反直觉结论有力：Llama 3.1-8B > 70B ?! Qwen 2.5 长上下文其实很差？这些发现直接挑战了社区普遍认知
- ✅ 实验可信度高：验证了同家族大模型 > 小模型的趋势，且跨长度一致性良好，说明基准设计合理

**我的思考**：
- ❓ 三个"被质疑的假设"中，第 1 条（合成任务不反映真实能力）和第 3 条（平均分混淆基线能力）是最具破坏性的。它们意味着当前大多数长上下文论文的实验结果需要重新审视——所谓的"SOTA"可能只是因为模型基线能力强，而非长上下文真正提升了。
- ❓ 这对之前读过的论文意味着什么？MoBA、Twilight 等方法的评测主要依赖 LongBench 和 RULER。如果按 LongScore 重新算，它们的真实提升有多大？这恰好呼应了总览笔记中的"张力一"：稀疏注意力"几乎无损"是真的无损，还是基准不够狠？
- 💡 LongScore 的思想可以推广：不仅适用于长上下文，任何"能力保持率"的问题都可以用类似框架——比如模型在不同语言上的能力保持、在不同领域上的迁移保持。
- 💡 这篇论文与我所有其他论文笔记的关系：它提供了一套"验收标准"——以后评估任何长上下文方法时（MoBA、RNope-SWA、LongPo 等），都应该追问：LongScore 是多少？而不只是 LongBench 平均分。

## 概念链接

- [[LongBench]] — 被 100-LongBench 质疑方法论的对象之一：固定长度 + 无基线分离
- [[LongBench-Chat]] — LongAlign 提出的长指令评测，同样受 100-LongBench 方法论挑战
- [[LongScore]] — 论文提出的核心度量，将基线能力与长上下文能力解耦
- [[2024-LongICLBench]] — 与 100-LongBench 互补：前者测极限难度，后者测长度可控性+度量准确性
- [[2024-Loong]] — 另一个长上下文评测，与 100-LongBench 共同构成评测方法论矩阵
