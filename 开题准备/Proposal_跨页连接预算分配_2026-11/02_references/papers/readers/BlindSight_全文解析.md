# BlindSight: Harnessing Sparsity for Efficient Vision-Language Models

## 文献信息与解析边界

- 版本：arXiv:2507.09071v3，2026-01-29。项目权威索引按预印本记录。
- 来源：[本地正文 PDF](../PDFs/Srikrishnan_2026_BlindSight_arXiv2507.09071v3.pdf)，PDF 共 35 页。主文 pp. 1–10，附录含其他模型、鲁棒性、视频与 Triton kernel 细节（pp. 16–35）。
- 已核对主文算法、关键表格和若干附录；这里为页码可回查的中文转述。

## 核心问题与结论

BlindSight 利用多图像 VLM prefill 中图像与图像之间的 attention sparsity，按 prompt 模板和 layer/head 选择 Dense、Sink、Intra-Image、Intra-Image+Sink 四种 mask。先用数据集离线确定每个 head 的固定类型，再用 Triton kernel 跳过 mask 外运算。摘要报告 36K–300K prompt 的 attention 计算 1.8–3.2× 加速，跨模型/多图像基准平均准确率绝对下降约 0.78%；这些结果受具体模型、阈值、prompt 类型和硬件影响。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1–2 Introduction/Related Work | 1–3 | 多图像长 prompt prefill 瓶颈及先前方法 |
| 3 Attention Sparsity in VLMs | 3–4 | head 类别和模板边界 |
| 4 BlindSight | 5–6 | prompt 级选择、数据集聚合 |
| 5 Kernel、6 Evaluation | 7–10 | Triton、基准、准确率及 token pruning 组合 |
| 7–8 Discussion/Conclusion | 10 | 研究边界 |
| Appendices A–L | 16–35 | 更多模型、视频输入、kernel 子程序、敏感度 |

## 方法（PDF pp. 3–7）

作者指出文本 token 会按默认 mask 关注既往文本/图像；图像间注意力更稀疏，并常有 image/text 边界后的 sink。三类 sparse head 分别保留 sink、仅图像内部连接、或二者兼有；若无稳定结构则保留 dense。这里依赖输入序列中的图像边界与模型的 causal/non-causal 约定。

**Prompt-level characterization：** 对单个 prompt、layer/head，先算 dense 输出作参照，再依次尝试稀疏类别；用归一化均方误差 NMSE 与 `αlayer` 阈值判断，选择满足误差限制且理论 FLOPs 更低的 mask，否则回到 dense。

**Dataset-level aggregation：** 在 MMIU 等 characterization set 上反复执行前一步，统计每 head 被选类别比例，再用阈值映射为一份 prompt-independent head→mask 表。作者建议主要设置 `αlayer=0.1, γd=0.25, γs=0.60`；Gemma 3 需不同阈值方案。推理时应用固定模板，避免每个新请求重新计算 mask 分类。

## 实验与边界（PDF pp. 7–10，附录 pp. 16–35）

- **模型：** Qwen2-VL 7B、Qwen2.5-VL 7B/32B、Gemma 3 4B/12B。
- **任务：** MMIU、MANTIS、MuirBench、MIRB、MMT-Bench、MMIE 多图理解；包括关系、检索、多跳、OCR、图表任务。
- **结果：** 混合 Dense+sparse head 的 BlindSight 一般比把所有 head 强制同一类更稳，准确率接近 dense；sink-only 等单一类别的退化更明显。论文按模型表格报告差异，不能只引用总平均值。kernel 报告 36K–300K attention/prefill 计算收益，端到端 TTFT 数值依序列与模型而变。
- **Kernel：** 基于 Triton，为 Dense、Sink、Intra-Image、Intra-Image+Sink 分别实现 tile/mask 逻辑；附录 L 给算法细节。不是把语义 PDF 页重要度直接转为连接预算。
- **作者明确范围：** 重点是多图像输入，不是一般视频输入；论文解释先前 VLM 缺少稳定 per-frame delimiters，Qwen3-VL 的格式有所不同。prompt-independent head mapping 来自离线样本，虽然做了跨数据集和图像 token 长度鲁棒性检验，但不是每个查询的证据页动态路由。边界标记移除会改变 sink/稀疏结构（附录 K 等）。

## 对当前候选题目的影响

1. 如果 PDF 每页作为一张图输入，BlindSight 是**直接 VLM prefill sparse-kernel 近邻**；其论文证明多图像 head mask 可能带来高效实现，但不据 query 选支持答案的页。
2. 拟议“query 与证据页对齐”必须说明：查询 token/query tile 如何影响 mask、是否每个样本动态变化、怎样测支持证据保留；BlindSight 的离线 head mask应作为基线或相关工作。
3. 它未处理 PDF 的语义/布局页组预算、跨页 QA gold evidence，也未比较统一连接预算下不同页组配额。因此可比较对象是连接路由粒度和任务目标，不是笼统的“多图稀疏注意力”。
4. 题目若只写“在多页 PDF 上应用稀疏注意力”，原创增量不足；需保留一条可检验的页边界/证据条件性假设。

## 已核实与未核实

- 已核对：四类 mask、逐 prompt NMSE 选择、离线 head 聚合、所测模型/基准及作者范围边界。
- 未核实：是否公开可直接复用的当前 Triton kernel/API；对最新版 Transformers/Qwen-VL 的接口兼容；本地 GPU 运行效果。
