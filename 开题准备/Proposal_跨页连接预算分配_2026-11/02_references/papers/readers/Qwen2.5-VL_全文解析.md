# Qwen2.5-VL Technical Report

## 文献信息与解析边界

- 版本：arXiv:2502.13923，2025-02-19 首版；PDF 首页署名 Qwen Team，arXiv 元数据作者信息按项目索引处理。
- 来源：[本地正文 PDF](../PDFs/Bai_2025_Qwen2.5-VL_arXiv2502.13923.pdf)，PDF 共 24 页。
- 本文是模型技术报告而非稀疏注意力方法论文；解析目标是确认候选主模型的输入、训练和评估边界。

## 核心内容与架构（PDF pp. 1–5）

Qwen2.5-VL 采用 Vision Transformer、vision-language merger 与 Qwen2.5 decoder。视觉端支持原生/动态分辨率，输入图像尺寸按 28 的倍数缩放、按 patch 编码，并将相邻 patch feature 分组后投影到 LLM embedding 维度。模型因此会为同一 PDF 页产生与版面/分辨率相关的视觉 token 数，页到 token 的映射并非固定常数。

视频使用动态 FPS 采样与绝对时间对齐的 MRoPE；二维视觉位置通过 height/width 位置维度处理。7B 配置报告视觉 ViT 32 层、窗口注意力并在若干层使用全局注意力；语言 decoder 为 28 层、3584 hidden size、4 KV heads（表 1，PDF p. 4）。这些架构事实影响候选注意力 mask 必须接入的位置，但不证明外部稀疏 mask 可直接替换内核。

## 训练、数据与评测（PDF pp. 6–15）

- **数据治理：** 多模态训练数据经文本质量、图文相关性、图文互补性和信息密度平衡等步骤筛选。
- **训练阶段：** 技术报告把视觉预训练、多模态预训练、长上下文预训练分阶段描述；长文阶段包含 long video、long agent、long document 数据，报告序列长度为 32,768 tokens（表 2，PDF p. 8）。这表明长上下文能力有专门训练支持，不能视为未经训练的纯推理扩展。
- **指令微调：** 约 2M 条指令数据，文本/多模态样本均覆盖；文档/OCR/grounding 等任务分别筛选，另有 rejection sampling。
- **文档任务：** 报告 OCR、DocVQA、InfoVQA、ChartQA、OmniDocBench 等；7B/3B 等版本和 72B 的表现不同，论文结果不能以 72B 能力直接代表 7B。
- **长视频及 grounding：** 模型报告 long-video 与空间定位指标，但这些任务不是本课题多页 PDF 跨页 attention 预算的实验。

## 对当前候选主模型的含义

1. Qwen2.5-VL-7B-Instruct 是合理的候选：具备文档/图表能力、原生视觉输入和长上下文训练背景；项目决定 D-034 将其定为当前唯一主模型，但不代表已冻结课题或完成部署验证。
2. 文档 PDF 的实现需明确渲染分辨率、每页 patch 数、动态分辨率策略、文本/图像 token 区间与页边界映射。若视觉编码后页面被展开成变长 token 序列，固定“每页 token 预算”会随页面尺寸而变化。
3. mask 应在实际 causal attention 约束之上构造，保留模型位置编码、图像边界 token、sink/特殊 token，以及 dense baseline 与稀疏结果的可比性。
4. 报告未给出当前个人机器上的加载显存、实现可用性或 RTX 4090 试验；当前用户明确无可供本轮核验的 4090，相关可运行性仍未知。

## 已核实与未核实

- 已核对：整体架构、7B配置、动态分辨率与视觉 token 变长机制、训练阶段长度、文档/视频评测范围。
- 未核实：本地 Transformers/FlashAttention 版本对 Qwen2.5-VL 稀疏 prefill 的兼容性、图像页面适配器的正确性和单卡运行峰值。
