---
title: "ZipVL: Accelerating Vision-Language Models through Dynamic Token Sparsity"
author: "Yefei He, Feng Chen, Jing Liu, Wenqi Shao, Hong Zhou, Kaipeng Zhang, Bohan Zhuang"
year: 2025
journal: "ICCV 2025, pp. 20477–20486"
type: "method"
tags: [方法/视觉token稀疏, 方法/VLM推理, 技术/稀疏预填充]
keywords: [ZipVL, 动态稀疏率, 逐层预算, 注意力分数, KV压缩]
pdf_link: "../../Paper/Proposal_新增近邻_2026-11/PDFs/2025_ICCV_ZipVL.pdf"
related: ["[[2025-SparseVILA]]", "[[2025-MMInference]]", "[[2025-NVILA]]"]
status: "已完成"
doi: "10.1109/iccv51701.2025.01904"
---

## 一句话总结

ZipVL 依据不同层的注意力分数分布自适应决定保留 token 的比例，并将筛出的视觉 token 用于稀疏预填充与 KV 缓存压缩。

## 我的理解

作者把 VLM 的预填充计算开销和解码 KV 读取开销合并处理。方法先估计每层保留多少重要 token，再依据归一化注意力分数挑选 token；低分 token 不参与稀疏注意力，也不保留在后续 KV 中。论文主张层与任务难度不同，固定 token retention ratio 不够灵活。

## 核心方法与证据

- 逐层计算重要性分布，以累计注意力质量阈值决定本层保留比例，再按得分选择视觉 token。
- 稀疏 token 选择用于 prefill attention，同时用于保留/丢弃 KV，从而联合改善 prefill latency 和 decode throughput。
- 作者在多个图像问答模型与视频理解任务上比较，并报告动态预算优于固定比例基线的质量—效率权衡；数值依赖模型、任务和阈值，不应搬用作本 Proposal 的预期结果。
- 方法声称可接入现有高效 attention 实现，不需要为每种稀疏模式单独写 GPU kernel；这不证明其可直接用于本 Proposal 的 Qwen2.5-VL PDF adapter。

## 局限与适用边界

- 选择和移除 token 改变有效视觉上下文/KV，和固定完整 token 序列只改 attention edge set 不同。
- 注意力分数近似、阈值和模型差异都会影响保留比例；稀疏 token 数量下降也不自动意味着端到端延迟同比下降。
- 其基准主要是图像/视频理解，而非本 Proposal 的多页 PDF evidence-span 问题。

## 对当前 Proposal 的意义

该论文说明视觉 token 的保留率本身已有动态分配方法。因此本 Proposal 必须把“页组分配”限定为完整输入上的合法 QK 连接分配，并与 token pruning、KV removal 区分；成本需要实际测量，不能只报稀疏比例。

## 来源核验

- 已下载并阅读全文：[论文 PDF](../../Paper/Proposal_新增近邻_2026-11/PDFs/2025_ICCV_ZipVL.pdf)。
- CrossRef DOI、CVF Open Access 记录及 PDF 首页 ICCV 页眉、作者和页码已交叉核对。
