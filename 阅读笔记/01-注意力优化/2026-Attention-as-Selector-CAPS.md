---
title: "Attention as Selector: Unlocking VLM Attention for Long Document Page Retrieval"
author: "Minfeng Zhu, Linxin Bao, Wei Chen, Linchao Zhu"
year: 2026
journal: "ACL 2026 Long Papers, pp. 24344–24365"
type: "method"
tags: [方法/文档检索, 任务/多页文档问答, 技术/跨模态注意力]
keywords: [CAPS, 页面检索, 注意力头, 对比学习, MMLongBench-Doc]
pdf_link: "../../Paper/Proposal_新增近邻_2026-11/PDFs/2026_ACL_Attention_as_Selector.pdf"
related: ["[[2026-Doc-Vstar]]", "[[2025-SV-RAG]]", "[[2025-SparseVILA]]"]
status: "已完成"
doi: "10.18653/v1/2026.acl-long.1117"
---

## 一句话总结

CAPS 利用 VLM 末端查询 token 到各页视觉 token 的跨模态注意力作为相关性信号，通过对比训练强化该信号、选取检索专家头，再按自适应阈值筛选页面供后续问答。

## 我的理解

论文把页面选择放在答案生成之前：它先计算 query-to-page 相关性，再只将选中页面交给 QA 模型。作者发现不同层和头的注意力检索能力不均，训练后选定专家头可以提升页面排序。系统还用相对阈值控制输入页面数，并研究检索—重排组合。它不是在完整输入上稀疏化模型内部的预填充 QK 边，而是通过检索减少后续 QA 的页面输入。

## 核心方法与证据

- 将末端 query token 对某页面视觉 tokens 的注意力质量求和，作为 page relevance；先在验证集定位表现较好的层，再以正页面和文档内高分非证据页面组成对比训练样本。
- 在选定层上微调 scoring VLM，再选择表现最好的 attention head；推理时用该头给各页打分，并以相对阈值筛选页面。
- 在 MMLongBench-Doc、LongDocURL、PaperTab、FetaTab 等数据上评估。Qwen2.5-VL-3B 检索器的 MMLongBench-Doc Recall@5 报告为 78.89%；该结果是页面检索指标，不是端到端逐题答案分数。
- 论文报告训练一个检索器约需单 GPU 数小时；单次检索的耗时高于可缓存页面 embedding 的方案，多查询时缓存检索器更有优势。

## 局限与适用边界

- 方法需对检索 VLM 做对比训练，且效果依赖 backbone 的视觉识别质量。
- 选择粒度主要是整页，无法直接定位更细区域；选择页面会改变后续 QA 的输入。
- 单次查询与多次查询的成本结构不同；表中 retrieval recall、page count 和 QA accuracy 不能混为同一结果。

## 对当前 Proposal 的意义

这是页面级查询相关性检索的直接近邻，必须用于限定“查询—页面相关性不是本研究的新贡献”。与当前拟议干预的可区分处是：CAPS 训练 scoring VLM 并在 QA 前筛页；当前实验拟固定全页输入与 KV，仅改变模型内部稀疏预填充的 QK 连接。该差异仍不等于新颖性已成立，需与其他近邻合并判断。

## 来源核验

- 已下载并阅读全文：[论文 PDF](../../Paper/Proposal_新增近邻_2026-11/PDFs/2026_ACL_Attention_as_Selector.pdf)。
- CrossRef DOI、ACL Anthology 正式记录及 PDF 首页会议页眉、作者和页码已交叉核对。
