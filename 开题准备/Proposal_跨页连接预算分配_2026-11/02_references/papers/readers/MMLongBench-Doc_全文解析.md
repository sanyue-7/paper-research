# MMLongBench-Doc: Benchmarking Long-context Document Understanding with Visualizations

## 文献信息与解析边界

- 发表：NeurIPS 2024 Datasets and Benchmarks Track；项目索引已核 Crossref DOI、正式页和 PDF 首页。
- 来源：[本地正文 PDF](../PDFs/Ma_2024_MMLongBench-Doc.pdf)，PDF 共 49 页；主文 pp. 1–10，附录含数据构造、提示、错误分析和局限。
- 本解析覆盖任务定义、标注、指标、数据证据页和限制。数据版本/证据页计数应以项目固定 snapshot 审计为准，不能只沿用论文表格数字。

## 研究目标与数据构造（PDF pp. 1–6）

作者提出长上下文、多模态文档理解 benchmark：文档来源涵盖学术论文、研究报告、手册/指南、brochure、financial report 等，问题涉及 text、layout、table、chart、image，并记录证据页；包含单页、多页与 unanswerable 问题。摘要报告 135 份长 PDF、1,082 个 expert-annotated questions，文档平均约 47.5 页、21,214 tokens。论文摘要/表格报告 cross-page question 约三分之一、unanswerable 约五分之一；源文件表格与正文不同位置的统计口径需回查，当前研究项目已另外锁定数据仓库 commit 并审计 evidence page 列表。

三阶段标注流程：先收集和筛选足够长且允许研究使用的文件；检查既有 QA 的答案、证据页、重复、歧义、是否依赖文档、潜在捷径等问题，再保留/修订/删除；最后对已有与新增文档补充问题、答案、证据来源、页码和答案格式。作者强调更多新标注放在跨页、不可回答、表格/图表/图片证据上。单份文档由专家需要较长时间浏览，数据规模因此有限。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | 长文档多模态理解及现有模型困难 |
| 2 Related Work、3 Benchmark | 3–6 | 数据来源、标注流程、统计量 |
| 4 Experiments | 6–10 | 多模型评测、证据来源/页、oracle page 对照、误差分析 |
| Appendix A | 15–26 | 数据收集、标注标准与界面 |
| Appendix B–C | 27–46 | prompts、evaluator、人类/定性错误分析 |
| Appendix D–E | 47–49 | 数据集限制和社会影响 |

## 评估内容与主要发现（PDF pp. 6–10）

- **指标/划分：** general accuracy、F1，并按证据源、证据页数量、文档类型等切分；含不可回答问题以测模型幻觉。
- **对照输入：** 一类 LVLM 接收整份 PDF 的多页图像；另一类纯文本 LLM 接收 OCR 解析文本。OCR 输入会丢视觉图表/图片信息，不是无损多模态等价输入。
- **主要发现：** 当时长文档 VQA 对现有 LVLM 很难；模型表现随可输入图片数量、分辨率和页数而变化。按作者的 2024 模型设置，whole-document 明显低于只输入 gold evidence pages 的 oracle-page 条件；这说明检索/选择支持页对长文表现重要，但 oracle page 是人为给定证据的上界，不是可部署基线。
- **错误分析：** 对 GPT-4o 错误样本，作者分类 perceptual error、hallucinated evidence、incomplete evidence、reasoning error、extractor error、knowledge lacking 等。多页回答错误并非都由上下文窗口造成。
- **局限：** 135文档/1082题对细粒度分层仍有限；问题按 single-page/cross-page/unanswerable 粗分，没有完整的细粒度能力 taxonomy；专家标注成本高。

## 对当前课题与数据使用的影响

1. 这是候选任务的主要评测基准，问题、gold evidence page 与 evidence type 给 query→evidence 对齐提供可量化目标；但它本身不提供稀疏 attention 方法。
2. 不能将 oracle-page QA 与模型完整长文输入结果混为一谈；至少分别报答案质量、gold evidence-page recall/coverage、连接预算和selector/kernel成本。
3. 跨页问题必须使用多页 gold evidence set；不要假设单一正页。无法从证据覆盖提升推断答案质量必然提升，需报告两者关系。
4. 当前项目固定的数据仓库 snapshot 为 `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384`。其 evidence page 字段有原始列表与去重页号两种计数；之前项目审计记录原始口径为 360多/494/228，按不同页号去重口径为 358/496/228（cross-page/single-page/unanswerable）。以固定 snapshot 的独立审计表为准；不把论文 PDF 的统计数字回填覆盖项目事实。
5. 整体数据量不大，拟定结果应报告数据切片、随机性/种子、逐项配对和置信区间；避免在同一 135 文档集上过度调参。

## 已核实与未核实

- 已核对：数据集结构、annotation pipeline、evidence 标签、指标、whole-document/oracle-page 比较和局限。
- 未核实：本地当前 evaluator 对每类问题的完全复现；paper版与固定 commit 文件字段的具体差异需以项目数据审计表为准；不从 PDF 表格单独推导本研究的最新样本计数。
