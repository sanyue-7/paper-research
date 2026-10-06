---
title: "Effective Long-Context Scaling of Foundation Models"
author: "Wenhan Xiong, Jingyu Liu, Igor Molybog, Hejia Zhang et al. (Meta GenAI)"
year: 2023
journal: "arXiv preprint (Meta)"
tags: [方法/持续预训练, 方法/指令微调, 任务/长上下文, 技术/RoPE]
keywords: ["长上下文扩展", "RoPE ABF", "持续预训练", "LLaMA 2 Long", "位置编码", "自指令"]
pdf_link: "[[Effective Long-Context Scaling of Foundation Models.pdf]]"
related: ["[[2024-LongAlign]]", "[[_MOC-对齐训练]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要

Meta 提出的长上下文扩展方案，从 LLaMA 2 出发通过持续预训练（额外 400B tokens）构建支持 32,768 tokens 上下文窗口的 LLaMA 2 Long 系列。核心贡献包括：将 RoPE base frequency 从 10,000 提升至 500,000（RoPE ABF）、数据混合策略、Self-Instruct 长指令微调。70B 模型在长上下文任务上超越 GPT-3.5-turbo-16k。

## 背景与问题

- 具备稳健长上下文能力的模型主要由闭源 API 提供，缺乏开放配方
- 已有开源长上下文模型评估不足：主要用语言建模损失和合成任务衡量，常忽视标准短任务性能
- RoPE 位置编码对远距离 token 的注意力分数施加过强衰减，导致 4k~6k tokens 后无法有效聚集远距离信息

## 核心方法

**整体思路**：从 LLaMA 2 持续预训练 → 位置编码改进 → 数据混合 → 指令微调，构建完整长上下文模型配方。

**技术细节**：

1. **位置编码改进（RoPE ABF）← 核心创新**
   - 将 RoPE base frequency b 从 10,000 提升至 **500,000**
   - 减少旋转角度 → 降低对远距离 token 的衰减效应
   - 相比 PI（位置插值），RoPE ABF 对位置的区分粒度更好
   - 唯一在 FIRST-SENTENCE-RETRIEVAL 全长任务上维持性能的变体

2. **持续预训练**
   - 从 LLaMA 2 检查点出发，额外训练 **400B tokens**
   - 7B/13B 使用 32,768 token 序列，34B/70B 使用 16,384 token 序列
   - 使用 FlashAttention 降低显存开销

3. **数据混合策略**
   - 结合 LLaMA 2 原有数据和新的长文本数据，上采样长文本样本
   - **关键发现**：数据质量比长度更重要，可用非常有限的长数据有效训练

4. **指令微调（Self-Instruct + 自批判）**
   - 从预训练语料取长文档 chunk → 用 LLaMA 2 Chat 生成 QA 对 → 自批判验证
   - **关键技巧**：微调时对长输入也计算语言建模损失，带来一致性提升

5. **训练课程**
   - 从短上下文模型持续预训练可节省约 **40% FLOPs**，几乎无性能损失

## 结论与思考

**论文结论**：
- LLaMA 2 Long 在大部分短上下文任务上超越 LLaMA 2（70B：MMLU 68.9→71.7，GSM8K+MATH 35.2→41.3）
- 70B Chat 在 ZeroSCROLLS 的 7/10 任务上超越 GPT-3.5-turbo-16k
- 数据质量 > 数据长度；持续预训练节省 40% 计算量
- 验证损失与上下文长度存在**幂律关系**

**自我思考**：
- ✅ 亮点：RoPE ABF 简单但有效，仅改一个超参数即可显著扩展上下文
- ✅ 系统性强：覆盖预训练 → 微调 → 评估全链路，是重要的工业级参考
- ✅ 数据质量 > 数据长度的发现对后续工作影响深远（如 GATEAU 的数据筛选思路）
- ❓ 400B tokens 的持续预训练成本仍然较高，LongPO 的自演化方法更高效
- ❓ 仅支持到 32k 上下文，后续工作已扩展至 128k~1M
- 💡 作为早期长上下文扩展工作，为后续 LongAlign、GATEAU 等提供了基础模型和数据方法论

## 概念链接

- [[RoPE 位置编码]] — RoPE ABF 改进的基础
- [[位置插值 (PI)]] — 与 RoPE ABF 对比的方法
- [[持续预训练 (Continual Pretraining)]] — 长上下文扩展的主要范式
- [[FlashAttention]] — 长序列训练的关键优化技术
- [[Self-Instruct]] — 长指令数据生成方法
- [[LLaMA 2]] — 论文的基础模型
