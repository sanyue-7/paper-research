# Structured Attention Matters to Multimodal LLMs in Document Understanding

## 文献信息与解析边界

- 版本：arXiv:2506.21600v1，2025-06-19；按项目索引仅作为预印本，不声称同行评审发表。
- 来源：[本地正文 PDF](../PDFs/Liu_2025_Structured_Attention_arXiv2506.21600v1.pdf)，PDF 共 11 页。
- 这是关于文档结构表示和模型注意力分布的研究，不是稀疏 kernel 论文。

## 研究问题与方法

作者研究文档理解中输入格式是否会影响 MLLM。其主张是普通 OCR 纯文本会丢失标题、表格、图表和版面层级；把 OCR 文字与图像简单拼接也未充分保留结构。方法用提示让 MLLM/OCR pipeline 尽量把文档内容转成结构化 LaTeX：标题/子标题用 section 层级，表格保留 row/column 格式，图表用结构化描述或 virtual path 占位，同时把原图与结构文本共同输入回答模型。

作者比较 image-only、image+OCR text 与 image+structured text，并观察到结构化文本可引导模型将注意力更集中在相关文字、表格和图像区域，而非图像边缘或均匀分散到所有视觉 token。其“structured attention”指输入表征诱导的注意力变化，不是添加稀疏 attention mask 或直接分配 QK 连接预算。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | 文档信息异质性、结构和输入格式问题 |
| 2 Related Work | 2–3 | 文档 MLLM、检索增强与 OCR |
| 3 Method | 3–6 | OCR→结构化 LaTeX、图文联合输入、attention analysis |
| 4 Experiments | 6–8 | MMLongBench-Doc、LongDocURL、PaperTab、FetaTab 等 |
| Conclusion/References | 8–11 | 结论、元数据与附加材料 |

## 实验与发现（PDF pp. 4–8）

- 数据包括 MMLongBench-Doc、LongDocURL、PaperTab、FetaTab；部分设置使用 benchmark 的 evidence pages，开放域设置沿用 top-1 retrieval。不能把 evidence-page oracle 设置当成全量长文 end-to-end 结果。
- 在 Qwen2-VL/Qwen2.5-VL、LLaVA、Phi 等模型上比较后，作者报告结构文本通常改善 DocQA 指标；Qwen2.5-VL-7B 在 MMLongBench-Doc 及其他页面数据上也有增益。不同数据集、模型和输入格式效果差异明显（表 1，PDF pp. 7–8）。
- Attention 图分析显示图片单独输入时视觉 token 注意力较散，加入结构化文本后注意力更聚焦。该分析是机制观察，不能据此证明稀疏连接能等价保留答案证据。
- 方法依赖 OCR/多模态模型对文档转成结构化文本；表格结构恢复和图像/图表理解错误可能传播。输入增长、提示形式和额外预处理成本也是实际因素。

## 对当前课题的影响

1. 对“alignment”的另一种解释是结构表征对齐：将 OCR 结构、页面布局和图像内容共同呈现，可诱导模型关注文档证据。本研究应将用户当前暂定的 query→supporting page/block 解释和这种表示层 alignment 区分开。
2. 它直接支持把页面内部的表格/图表布局作为重要混杂因素；建议按证据类型（text/table/chart/image/layout）分层报告质量，而非仅报总体 QA 分。
3. 它使用结构化输入改善回答，但没有 query-conditioned page budget 或稀疏 mask；可作输入表示控制条件，验证提升是稀疏规则还是结构文本造成。
4. 不得将文中“attention 更聚焦”的结果改写为作者提出了稀疏注意力算法。

## 已核实与未核实

- 已核对：LaTeX 结构化文本流程、使用的数据集和模型、输入格式比较、attention 可视化及限制边界。
- 未核实：完整转换管线的当前开源状态/复现性、与当前数据快照 evaluator 一致性、该表示在本课题固定预算实验中的效果。
