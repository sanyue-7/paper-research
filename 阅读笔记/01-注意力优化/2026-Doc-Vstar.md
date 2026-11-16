---
title: "Doc-V*: Coarse-to-Fine Interactive Visual Reasoning for Multi-Page Document VQA"
author: "Yuanlei Zheng, Pei Fu, Hang Li, Ziyang Wang, Yuyi Zhang, Wenyu Ruan, Xiaojin Zhang, Zhongyu Wei, Zhenbo Luo, Jian Luan, Wei Chen, Xiang Bai"
year: 2026
journal: "ACL 2026 Long Papers, pp. 45901–45923"
type: "method"
tags: [方法/多页文档问答, 方法/检索增强, 任务/长文档]
keywords: [Doc-V*, 主动证据聚合, 页面检索, 页面获取, Qwen2.5-VL]
pdf_link: "../../Paper/Proposal_新增近邻_2026-11/PDFs/2026_ACL_Doc-Vstar.pdf"
related: ["[[2026-Attention-as-Selector-CAPS]]", "[[2025-SV-RAG]]", "[[2024-MMLongBench-Doc]]"]
status: "已完成"
doi: "10.18653/v1/2026.acl-long.2129"
---

## 一句话总结

Doc-V* 将多页文档问答设计成逐步探索证据的视觉 agent：先看缩略图，再调用页面检索和指定页获取工具，维护工作记忆并迭代回答。

## 我的理解

系统不会一次把全部页面送入问答模型。文档页先编码并缓存，agent 根据问题和已有观察发起 retrieval-page 或 fetch-page 操作，再对新取回页面分析、更新相关页列表和摘要。论文以 Qwen2.5-VL-7B 为 backbone，训练由合成轨迹、监督微调和 GRPO 组成，奖励同时考虑答案、证据发现和输出格式。

## 核心方法与证据

- 初始观察为按页拼成的文档缩略图；页面检索工具从未访问页中取回候选，fetch 工具允许按页码取回指定页。
- 多轮交互中显式维护已访问页面、相关页面和逐步累积的工作记忆；最大交互轮数在实验中设为 8。
- 在 MP-DocVQA、DUDE 训练，在 SlideVQA、LongDocURL、MMLongBench-Doc 等测试；论文同时报告答案分数、页面级 Page-F1、延迟和显存。
- 作者报告在 MMLongBench-Doc 上，Qwen2.5-VL 基线 accuracy 28.0，RAG Top-5 为 36.1，Doc-V* GRPO 为 42.1。论文还显示，固定 Top-K 检索与全页输入在长文档情境有不同的效率—准确率权衡。

## 局限与适用边界

- 训练成本和方法复杂度明显高于单纯推理时 mask 选择；实验仅以单一 Qwen backbone 为主。
- 它通过动态决定哪些页面被读取来控制输入，和在完全相同的页面序列上改变 QK 连接不是同一个干预。
- 页面检索、fetch 轨迹和答案性能分别测量；页面被选中不等于模型正确使用证据。

## 对当前 Proposal 的意义

该工作是多页文档问答中主动页面获取与证据聚合的近期近邻。综述应承认页面检索和主动证据整合已很成熟，并说明本研究不提出新的文档导航 agent；拟议比较仍须证明在固定完整输入、相同 KV 和匹配 QK 配对预算下，页组连接分配是否具有独立作用。

## 来源核验

- 已下载并阅读全文：[论文 PDF](../../Paper/Proposal_新增近邻_2026-11/PDFs/2026_ACL_Doc-Vstar.pdf)。
- CrossRef DOI、ACL Anthology 正式记录及 PDF 首页会议页眉、作者和页码已交叉核对。
