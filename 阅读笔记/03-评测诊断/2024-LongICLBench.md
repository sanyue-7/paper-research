---
title: "LongICLBench: Long-context LLMs Struggle with Long In-context Learning"
author: "Tianle Li, Ge Zhang, Quy Duc Do, Xiang Yue, Wenhu Chen"
year: 2024
journal: "arXiv preprint (University of Waterloo & CMU)"
tags: [方法/评测基准, 任务/长上下文, 工具/评测, 技术/ICL]
keywords: ["LongICLBench", "长上下文学习", "ICL", "评测基准", "极限标签分类", "Lost-in-the-Middle"]
pdf_link: "[[LongICLBench Long-context LLMs Struggle with.pdf]]"
related: ["[[2023-Effective-Long-Context-Scaling]]", "[[_MOC-评测方法论]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要

LongICLBench 提出基于**极限标签分类（Extreme-label Classification）**的上下文学习（ICL）任务，作为评估长上下文 LLM 真实理解能力的基准。包含 6 个数据集，难度从 28 类到 174 类，输入长度从 1K 到 50K tokens。评估 15 个模型后发现，开源模型性能随任务复杂度增加严重下降，在 174 类任务上几乎所有模型接近零分。

## 背景与问题

现有长上下文评估的局限性：
- **困惑度评估**：仅提供最低限度的评估标准
- **合成任务（Passkey Retrieval）**：多个 LLM 达 99%+ 准确率，无法反映真实能力
- **长文档 QA/摘要**：模型可通过"走捷径"仅读取片段预测答案，无需阅读全文
- **核心问题**：需要一种迫使模型**必须理解整个输入**才能做出正确预测的评估任务

## 核心方法

**整体思路**：使用极限标签分类上的 ICL 作为评估任务，因为 ICL 要求模型扫描整个输入理解标签空间，且巨大标签空间使示范自然变长。

**LongICLBench 数据集**：

| 数据集 | 任务类型 | 类别数 | 每类示范量 | 输入长度范围 |
|:---|:---|:---:|:---:|:---:|
| GoEmotion | 情感分类 | 28 | 28 tokens | 1K~4K |
| BANKING77 | 意图分类 | 77 | 28 tokens | 2K~11K |
| TacRED | 关系抽取 | 41 | 80 tokens | 4K~18K |
| Few-NERD | 实体识别 | 66 | 61 tokens | 5K~23K |
| DialogRE | 关系抽取 | 36 | 226 tokens | 8K~32K |
| **Discovery** | **话语标记分类** | **174** | **61 tokens** | **10K~50K** |

**评估模型**：15 个模型，包括 GPT-4-turbo、GPT-4o、Claude-3-Opus、Gemini-1.5-Pro，以及 11 个开源模型

## 结论与思考

**论文结论**：
- **开源模型在复杂任务上严重退化**（Discovery 上几乎所有模型 ~0 分，而微调 BERT 达 87%）
- 非 Transformer 模型（RWKV、Mamba）远落后于 Transformer
- **位置偏差**：模型偏向提示中靠后呈现的标签（再次验证"Lost-in-the-Middle"）
- **分组效应**：同类示例放在一起（Grouped）普遍导致性能严重下降
- 当前评估指标（困惑度、合成检索）不足以反映 LLM 真实长序列能力

**自我思考**：
- ✅ 亮点：提出评估新范式——"让模型必须理解整个输入"，切中现有评估的盲点
- ✅ 174 类 Discovery 任务几乎全军覆没，说明长上下文理解仍有根本性挑战
- ✅ 分组效应的分析（GPT-4 下降 20.3%，Mistral 下降 46.5%）揭示模型注意力机制缺陷
- ❓ LongICLBench 只覆盖分类任务，是否适用于评估生成式长上下文能力？
- 💡 与 Lost-in-the-Middle 问题呼应：MoICE 从 RoPE 角度解决 → LongICLBench 从评测角度揭示

## 概念链接

- [[上下文学习 (ICL)]] — LongICLBench 的核心评估范式
- [[Lost-in-the-Middle]] — LongICLBench 验证并量化的核心现象
- [[极限标签分类 (Extreme-label Classification)]] — 基准设计的基础
- [[LongBench]] — 长上下文理解评测的相关工作
