# MMInference: Accelerating Pre-filling for Long-Context Visual Language Models via Modality-Aware Permutation Sparse Attention

## 文献信息与解析边界

- 作者：Yucheng Li、Huiqiang Jiang、Chengruidong Zhang、Qianhui Wu、Xufang Luo、Surin Ahn、Amir H. Abdi、Dongsheng Li、Jianfeng Gao、Yuqing Yang、Lili Qiu。
- 发表：ICML 2025 / PMLR 267；正式页码 34998–35020。书目依据 [项目文献索引](../../../../../Paper/Paper文献库板块索引_2026-09-08.md)。
- 原文：[PMLR 官方 PDF](../PDFs/Li_2025_MMInference.pdf)；下载地址、页数与 SHA-256 见 [下载清单](../download-manifest.json)。
- 本文档覆盖正文第 1–6 节和附录中模型、基线、搜索与 latency 说明。Figure 3–8、Table 1–2、关键算法和实验设置已对照 PDF 查看；本文件为结构化中文转述，不是逐句翻译或全文复制。

## 一句话说明

MMInference 面向长视频/混合模态 VLM prefill：先识别每个 head 的 attention pattern，再通过 query/key 维度置换，把同一视觉模态的规则 Grid pattern 或跨模态 Q/2D boundary pattern 变为 kernel 易处理的连续结构。它与 PDF-VLM 稀疏预填相关，但其置换单位是视频/语言模态与帧 patch 的几何结构，不是 PDF 的语义页组或跨页证据预算。

## 章节导航

| 章节 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | VLM long-context prefill 成本、模态局部性与方法贡献 |
| 2 Attention Heads in VLMs | 2–4 | 动态稀疏、Grid head、模态边界 pattern、边界连续性 |
| 3 MMInference | 4–6 | Grid 搜索、Q-boundary/2D-boundary 置换、模态 pattern 搜索 |
| 4 Experiments | 6–9 | 视频理解、V-NIAH、MM-NIAH、latency 和跨模态分析 |
| 5 Related Work、6 Conclusion | 9–10 | 方法脉络与作者结论 |
| Appendices | 14–23 | 实现、基线、搜索空间、附加结果和 kernel |

## 正文内容解析

### 摘要与引言：长视频和混合模态带来的 attention 结构（PDF pp. 1–2；印刷 pp. 34998–34999）

作者指出，长上下文 VLM 在视觉 token 序列上进行 prefill 时，attention 计算随长度平方增加。视觉 token 的空间与时间邻近性会产生横/竖规则 Grid pattern；文本和视觉 token 之间则会在 attention matrix 的 query 轴、key 轴或两轴形成模态边界。直接重用 text-only 稀疏 pattern 或在不同模态中套用相同 mask 可能无法兼顾这些结构。

MMInference 将贡献分成三层：识别 intra-modality pattern（A-shape、Vertical-Slash、Grid）；识别跨模态边界的 Q-boundary/2D-boundary，并用置换把同一模态区域聚集；按 head 离线选 pattern，在线估计动态索引，使用优化的 GPU kernel 执行。方法不修改 VLM 权重、不再训练模型；其论文结果主要来自长视频和混合模态 NIAH。

### 2. Attention pattern：Grid 与跨模态边界（PDF pp. 2–4；印刷 pp. 34999–35001；Figs. 2–4）

**动态稀疏。** 在 128K 的 VLM attention matrix 中，保留约 5.78% 的 attention weight 可达到 95% recall；论文对比的 text-only LLM 约需 1.79%。这里的 recall 是被选 attention weight 的覆盖，不等于 QA 答案准确率。和 text-only LLM 类似，具体 sparse index 也会随输入变化，复用另一条请求的 top-k 索引会降低覆盖表现。

**Grid head。** 视频帧由空间 patch 与时间步构成。作者观察到部分 head 的显著 attention 位置在矩阵上呈横竖交错的规则网格，间隔与起始相位随上下文变化。这样的模式有别于 text-only 的单纯 Vertical-Slash。

**四种模态边界。** No-Boundary 表示模态边界不明显；K-Boundary 只在 key 轴分离；Q-Boundary 在 query 轴上分离；2D-Boundary 在 query 与 key 两轴均有边界，把跨模态 attention 切成多个块。不同模态内部 pattern 可能相对一致，但模态交界会截断连续的 slash/Grid。

**边界两侧可有模态内连续性。** 即使文本插入把视觉 pattern 分隔，同一视觉模态内部的 slash/Grid 仍可能跨过文本间隔延续。Figure 8 的分析报告：从 text region 构建的 sparse index 对 visual region 的 recall 较低；用一个 visual segment 估计的 pattern 可泛化到其他被文本打断的 visual segments。这是“同模态内部可跨边界外推”的证据，不是 PDF 页级选择器证据。

### 3. 方法：在线 Grid 搜索与模态置换（PDF pp. 4–6；印刷 pp. 35001–35003；Algorithms 1–4、Figs. 3–4）

**Grid pattern 搜索。** 对 Grid head，作者用最后 `last_q=64` 个 queries 与 keys 得到近似 attention map，在预定义 stride 候选上寻找 pattern 的步长和相位。之后按 Grid 的行列结构置换 query/key/value，使重要稀疏位置相邻，交给 block-sparse/FlashAttention 兼容的计算。实现不把 Q/K/V 真实拷贝重排，而是在 kernel 中动态加载和写回，降低 tensor transpose 成本。

**Q-boundary 置换。** 只在 query 维度存在模态边界时，按 query modality 做 row-wise permutation，将同一模态 queries 放到一起；每个模态使用相应的 A-shape、Vertical-Slash 或 Grid attention，再把输出映回原顺序。

**2D-boundary 置换。** 若 Q/K 两轴都有边界，则同时按模态置换 Q/K/V，遍历 query modality 与 key modality 的组合，分别构造 sparse mask 并计算 attention，再组合输出。这样显式保留跨模态和模态内矩阵块。

**Pattern search。** 作者为不同 attention head 离线搜索最优 pattern；推理时依输入在线建立稀疏索引。附录 C.5 表明：目标 FLOPs 以 A-shape 的 1K global tokens 与 4K local window 为参照；每个模型用一条 EgoSchema、长度不超过 25K tokens 的样本作 calibration，搜索约 15 分钟/单张 A100；LongVILA-256Frame、LongVILA-1M 与 LLaVA-Video 分别做 pattern search。该设置和“无需训练”不同于“不需校准”：其算法包含离线搜索和成本。

### 4. 实验设置（PDF pp. 6–9；印刷 pp. 35003–35006；Tables 1–2、Figs. 5–8）

**模型和硬件。** 长视频模型包括 LLaVA-Video-7B、LongVILA；结果表还报告 VideoChat-Flash 和 Qwen2.5-VL-7B-Instruct。latency 以单张 NVIDIA A100、bf16、greedy decoding 运行。论文的 Qwen2.5-VL 设置为 256 frames、约 33,950 tokens，仍是视频 frame 输入而非 PDF 页面输入。

**任务。** Video understanding 包括 VideoDC、ActNet-QA、EgoSchema、Next-QA、PerceptionTest、VideoMME；V-NIAH 在长视频帧中不同深度插入视觉 needle，长度最多约 1.1M tokens；MM-NIAH 在视频帧序列间插入文本段，文本占约 25%，同样测到约 1.1M tokens。基准覆盖视频问答/检索与混合文本—视频信息检索。

**基线。** Full/FlashAttention-2、MInference、SparseTransformer fixed/strided、A-shape、Tri-shape、Vertical-Slash，以及视觉 token 压缩方法 VisionZip。作者把若干 pattern baseline 的 FLOPs 调整到与其方法近似；但 MInference 的推荐 pattern 的 FLOPs 在 VLM 设置下约为 MMInference 的两倍，需注意成本比较口径。

### 5. 结果（PDF pp. 6–9；印刷 pp. 35003–35006）

**Video understanding。** Table 1 中 LLaVA-Video-7B（110 frames、20,240 tokens）MMInference 的平均分为 57.6，与 full attention 相同，FLOPs 为 full 的 47.3%；LongVILA-7B（256 frames、65,800 tokens）均分 55.4 对 55.5，FLOPs 为 31.8%，而 MInference 为 47.0%。Qwen2.5-VL-7B-Instruct（256 frames、33,950 tokens）均分 59.4 对 dense 59.5，FLOPs 为 41.3%。作者报告这些场景下方法以较少 attention FLOPs 保持接近 full-attention 的总体质量；各 benchmark 分项有小幅升降。

**Video NIAH。** 作者报告 MMInference 在不同视频 needle 深度和帧长度下接近 full attention。A-shape 在中间深度 retrieval 易退化；Tri-shape 可维持到约 700K tokens 后下降；MInference 在更长帧数下逐渐退化。该结果专门测视频帧信息插入，不可直接解释为 PDF 跨页证据链表现。

**Mixed-modality NIAH。** 混合文本段和视频帧后，所有方法都更易退化；加入 Q/2D inter-modality pattern 后，MMInference 的结果更接近 full attention。MInference 与移除 inter-modality 模块的 MMInference 在约 440K–660K tokens 时出现明显下降。这支持显式处理文本—视觉边界的价值。

**速度。** Figure 7 报告 1M tokens 时 end-to-end prefill up to 8.3× 相较 FlashAttention-2；相较 MInference 约 1.7×。Kernel-level speedup 报告 up to 12×。A100 是所述延迟设置；这些数值不是当前 Qwen2.5-VL PDF 工作流或 RTX 4090 的预期。

### 6. 结论与适用边界（PDF pp. 9–10；印刷 pp. 35006–35007）

作者结论是：视觉和混合模态输入具有不同于 text-only LLM 的 sparse geometry；Grid pattern 结合 Q/2D-boundary 置换可利用模态内连续性，在所测长视频 VLM prefill 中获得较低 FLOPs 与推理延迟。该工作将 modality-aware permutation 和 sparse kernel 共同设计，而不是只定义一组新的 attention score。

本论文对当前候选的外推需要分开：它覆盖了视觉/文本混合、模态边界、跨片段连续 pattern 和 VLM prefill，因此 PDF 的图像 token 与正文 token 混合是重要邻近方向；但作者验证的是视频帧 patch 和人为插入的文本段，不是 PDF 页面布局、页间证据关系或问题—证据对应。模型/硬件/预处理映射均需单独适配核验。

## 对当前候选题目的含义

1. **页边界要落到可观察结构。** MMInference 已经对 modality boundary 做 query/key 维度分组、置换和分配 attention。若 PDF 页被编码成视觉 patch 和正文 text token，单纯“按页分组”很可能是模态/块分组的再描述；新增点需说明页面边界如何改变 key/query 选择或证据保留。
2. **具有可借鉴的实验设计。** MM-NIAH 把文本段按约 25% 混入视频帧序列，并比较有/无 inter-modality boundary pattern 的 mask。针对 PDF 可借鉴同一输入中 page image 与 OCR/text token 的分层评价，但要另行验证 PDF renderer、页号到 token 的映射和真实多页问答任务。
3. **避免只比较稀疏率。** 作者报告 grid geometry 可让 kernel 实际更快，即使只看理论 attention FLOPs不足以比较；PDF 方法需同时比较固定连接预算、selector/search overhead、mask layout 和 end-to-end TTFT。
4. **“长上下文对齐”用词。** 该文中的 modality-aware 是在 attention matrix 上分离文本/视觉区域，不是学习模型行为 alignment。若项目研究 query—supporting page 对齐，应单独给出支持页标签、选择目标和 answer/evidence 指标。
5. **可行性。** 本文作者使用单张 A100 与定制 Triton/FlashAttention/PIT kernel，搜索需逐模型做 calibration。论文不能替代 Qwen2.5-VL 的 PDF 输入适配、页/token 映射或 4090 实测。

## 本文已确认与尚未确认

- 已核对：Grid、Q-boundary、2D-boundary 定义与 permutation 伪代码；校准搜索成本；视频和混合模态 benchmark、各模型主要结果、A100 latency；关键图表已视觉核对。
- 尚未逐条复核全部引文元数据、完整作者代码 commit 和当前版本框架 API。
- 未在 PDF 文档任务或本地 RTX 4090 复现；该解析只说明论文自身的多模态视频设置和结果。
