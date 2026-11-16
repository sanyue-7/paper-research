---
title: "SparseVILA: Decoupling Visual Sparsity for Efficient VLM Inference"
author: "Samir Khaki, Junxian Guo, Jiaming Tang, Shang Yang, Yukang Chen, Konstantinos N. Plataniotis, Yao Lu, Song Han, Zhijian Liu"
year: 2025
journal: "ICCV 2025, pp. 23784–23794"
type: "method"
tags: [方法/视觉token稀疏, 方法/VLM推理, 技术/预填充与解码]
keywords: [SparseVILA, 多轮问答, query-aware, 视觉KV选择, 解耦稀疏]
pdf_link: "../../Paper/Proposal_新增近邻_2026-11/PDFs/2025_ICCV_SparseVILA.pdf"
related: ["[[2025-ZipVL]]", "[[2025-MMInference]]", "[[2026-Attention-as-Selector-CAPS]]"]
status: "已完成"
doi: "10.1109/iccv51701.2025.02208"
---

## 一句话总结

SparseVILA 将视觉稀疏分摊到预填充和解码：压缩上下文视觉 token，并在生成时按当前问题从更完整的视觉 KV 中检索相关 token，以支持多轮对话。

## 我的理解

论文指出，只在首次预填充时按当前问题永久删除视觉 token，会损害同一图像后续问题；而每轮重新预填充又很慢。其做法是在 context 阶段使用较固定的视觉稀疏，并在解码阶段按问题进行 query-aware 选择，构造较紧凑且连续的 KV 表示以加速注意力。它同时关注单轮图像 QA、多轮问答和长视频生成。

## 核心方法与证据

- 以视觉 token 的重要性分数进行预填充阶段稀疏，并利用当前问题对视觉 KV 做动态选择，避免把所有压缩都放在单一阶段。
- 论文强调连续打包的 compact KV 可避免解码时不规则稀疏 gather；报告额外重计算开销较小。
- 在多种视觉问答数据集及长视频/长生成条件评估；报告在视频条件下可同时降低 prefill 与 decode 时间，并展示多轮质量相对若干只做 prefill pruning 的方法更稳定。
- 论文覆盖 LLaVA-NeXT、Qwen2-VL 等模型；实验结果适用于其模型、token 压缩和任务设置，不能直接外推到本 Proposal 的 Qwen2.5-VL PDF 输入。

## 局限与适用边界

- 改变视觉 token 保留和 KV 内容，是 token pruning/cache 选择路线；不是保留全部 token/KV 后只改变每组查询行可访问的 QK 边。
- 多轮任务的收益依赖缓存复用和后续问题分布；本 Proposal 是基准题单次问答，不研究多轮缓存。
- 其稀疏率、压缩策略与解码优化不能当成当前课题的匹配预算结果。

## 对当前 Proposal 的意义

作为多模态视觉 token 与 KV 压缩近邻，帮助明确干预边界：当前实验固定页面渲染及全部 KV 位置，隔离预填充连接集合的分配效应；不得把页选择组件说成优于 SparseVILA，也不得把 pair-count 降低等同于端到端加速。

## 来源核验

- 已下载并阅读全文：[论文 PDF](../../Paper/Proposal_新增近邻_2026-11/PDFs/2025_ICCV_SparseVILA.pdf)。
- CrossRef DOI、CVF Open Access 记录及 PDF 首页 ICCV 页眉、作者和页码已交叉核对。
