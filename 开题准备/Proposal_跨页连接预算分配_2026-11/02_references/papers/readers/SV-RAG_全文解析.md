# SV-RAG: LoRA-Contextualizing Adaptation of MLLMs for Long Document Understanding

## 文献信息与解析边界

- 发表：ICLR 2025；正式论文页见项目 Paper 索引。
- 来源：[本地正文 PDF](../PDFs/Chen_2025_SV-RAG.pdf)，PDF 共 17 页；正文 pp. 1–11，附录包含更多实验、例子与计时。
- 核心关联：用 MLLM 自身表征对 query 与视觉文档页做多模态检索，再基于 Top-k 页作答。

## 方法解析

SV-RAG 分成 evidence-page retrieval 与 QA 两个阶段。它以同一个视觉语言模型为底座，分别插入 LoRA adapters，专门化 retrieval 与 answer generation。retrieval adapter 输出 query 与页面的 contextual features，再通过 ColBERT-style late interaction 做相关度评分；取 Top-k 页面，交给 QA adapter 回答。文中给出 Col-retrieval 训练算法：将问题和正证据页分别编码、构造 in-batch hard negative，并用相似度/对比目标更新检索 adapter。目标是减少通用外部 OCR parser 错误，同时利用多模态页面理解。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | MLLM 多页文档与检索动机 |
| 2 Related Work | 2–4 | 多模态 retriever、RAG、MLLM |
| 3 SV-RAG | 4–5 | 双 adapter、late interaction 检索 |
| 4 VisR-Bench | 5–7 | 视觉文档数据与问答集 |
| 5 Experiments | 7–10 | 页召回、QA、成本、消融 |
| 7 Limitations | 11 | 训练/部署成本和适用范围 |
| Appendices | 12–17 | 细节和补充比较 |

## 实验及限制（PDF pp. 5–11）

- **数据：** SlideVQA、MMLongBench-Doc、SP-DocVQA、作者构建的 VisR-Bench（约 4,000 PDF 文档起始池，筛出含表格/地图/图表/流程图等视觉元素的材料）。检索/QA 标注用文档 parser、图文元素和 GPT-4o 辅助构造，再进行筛选/人工审查。
- **检索对照：** BM25、SBERT、BGE-M3、NV-Embed-v2、CLIP、SigLIP 等文本/图文嵌入。SV-RAG 的 Col-PaliGemma、Col-InternVL2、Col-Phi-3-Vision 在四个检索集上大多高于通用检索器（表 1，PDF p. 7）。
- **QA 比较：** all pages、真 evidence page（cheating upper bound）与 retrieved Top-k 页。Top-k 页数量影响 QA 成本和表现；表 2、3 按 backbone/dataset 分列，不能将不同证据设置直接混为等价。
- **成本：** InternVL2-4B retrieval 页面计时约 9.2s、峰值显存 14.2GB；R1 QA 约 1.4s/14.6GB，R5 QA 更高（表 4，PDF p. 10，作者实验环境）。这些是完整 retrieval/QA 任务计时，不代表稀疏 attention kernel 的性能。
- **局限：** 作者明确指出训练和推理仍需一定计算资源，且没有在真实手机端验证。特定数据 finetuning 可在外部集退化；检索漏页或 QA 错误都会影响最终回答。

## 对当前候选题目的影响

1. 是“query—视觉证据页对齐”与多页 QA 的直接近邻；页面相关性评分和 Top-k evidence page retrieval 已有成熟实现。
2. 机制区别在于 SV-RAG 训练检索 LoRA、逐页 contextual scoring、先检索后回答；候选要明确操作对象为 prefill 的 QK attention connections，而非另一个 page retriever。
3. 若所提系统使用 query 选页后再跑 sparse attention，就会同时覆盖检索与稀疏注意力，需把 SV-RAG 作为强基线；否则 scope 应聚焦一阶段的 attention mask，而非“如何找证据页”。
4. 对跨页问题，比较 evidence-page recall、回答准确率、稀疏连接总数与选择开销；Top-k 仅单页 retrieval 的结果不等于跨页证据完整性。

## 已核实与未核实

- 已核对：双 LoRA 模块、late interaction、训练/推理流程、检索对照、Top-k evidence 设置、显存与计时及作者限制。
- 未核实：作者当前公开代码是否完全复现论文表格；当前软件与显卡上运行成本；与本地固定版本数据的 evaluator 一致性。
