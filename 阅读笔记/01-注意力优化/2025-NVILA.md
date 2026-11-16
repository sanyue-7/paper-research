---
title: "NVILA: Efficient Frontier Visual Language Models"
author: "Zhijian Liu, Ligeng Zhu, Baifeng Shi, Zhuoyang Zhang, Yuming Lou, Shang Yang, Haocheng Xi, Shiyi Cao, Yuxian Gu, Dacheng Li, Xiuyu Li, Haotian Tang, Yunhao Fang, Yukang Chen, Cheng-Yu Hsieh, De-An Huang, An-Chieh Cheng, Jinyi Hu, Sifei Liu, Ranjay Krishna, Pavlo Molchanov, Jan Kautz, Hongxu Yin, Song Han, Yao Lu"
year: 2025
journal: "CVPR 2025, pp. 4122–4134"
type: "method"
tags: [方法/VLM架构, 方法/视觉token压缩, 任务/长视频理解]
keywords: [NVILA, scale-then-compress, 空间压缩, 时间压缩, VLM效率]
pdf_link: "../../Paper/Proposal_新增近邻_2026-11/PDFs/2025_CVPR_NVILA.pdf"
related: ["[[2025-SparseVILA]]", "[[2025-ZipVL]]", "[[2025-MMInference]]"]
status: "已完成"
doi: "10.1109/cvpr52734.2025.00390"
---

## 一句话总结

NVILA 采用“先提高空间/时间视觉分辨率，再压缩视觉 token”的模型路线，并分别优化训练、微调和部署阶段的效率。

## 我的理解

该工作强调单纯降低输入分辨率会丢失细节，因此先扩大图像切块或视频帧数，再通过空间和时间 token pooling 压缩视觉表示。模型由视觉编码器、投影器和 Qwen2 token processor 等组成；此外论文提出训练数据筛选、FP8 训练和部署优化方案。它是整体 VLM 设计与训练/推理系统，不是一个固定模型上的单变量稀疏 mask 测试。

## 核心方法与证据

- 空间路径提高图像分辨率/切块，再用空间 pooling 减少视觉 token；视频路径增加帧数，再进行 temporal pooling。
- 效率讨论覆盖训练、微调和部署。论文报告相对基线有 prefill 和 decode 速度收益，并报告多项图像/视频 benchmark 的准确度保持或提升。
- 训练部分还研究数据集筛选与 FP8；这些结论属于 NVILA 的训练配方与硬件设置，不能直接等同于使用 Qwen2.5-VL-7B 的推理时 attention-edge 干预。
- 论文实验包括高端 GPU 环境；其速度数据不构成当前项目可用 GPU、峰值显存或 64K/128K PDF 可行性的证据。

## 局限与适用边界

- 主要贡献在模型族、视觉 token 表示和端到端训练/部署配方；如果研究问题只改变合法 QK pair 集合，NVILA 不属于匹配的算法对照。
- 空间/时间压缩会改变输入 token 数和视觉信息路径，不能与“完整页面及 token 保持不变”的研究设定混在一起。
- 硬件与模型条件不同，报告的速度/显存不能转移为本项目的估算值。

## 对当前 Proposal 的意义

NVILA 是视觉 token 压缩与 VLM 系统效率的背景近邻，可支持“视觉 token 数和分辨率会影响计算成本”这一一般动机；同时它帮助划定本研究范围：固定模型输入表示和渲染，研究模型内部预填充连接，不做视觉 token 压缩或架构训练。

## 来源核验

- 已下载并阅读全文：[论文 PDF](../../Paper/Proposal_新增近邻_2026-11/PDFs/2025_CVPR_NVILA.pdf)。
- CrossRef DOI、CVF Open Access 记录及 PDF 首页 CVPR 页眉、作者和页码已交叉核对。
