# PDF-WuKong: A Large Multimodal Model for Efficient Long PDF Reading with End-to-End Sparse Sampling

## 文献信息与解析边界

- 版本：arXiv:2410.05970v3，2026-04-27。PDF 首页标注 IJCV manuscript，但项目索引未核清最终卷期页，按 arXiv 版本记载。
- 来源：[本地正文 PDF](../PDFs/Xie_2026_PDF-WuKong_arXiv2410.05970v3.pdf)，PDF 共 27 页；主文 pp. 1–17，附录 pp. 22–27。
- 与题目直接相关的全文级近邻。以下区分其训练式 sparse evidence retrieval 与稀疏 QK attention mask。

## 核心问题与方法

PDF-WuKong 面向长篇 PDF 的交错文本、图表、图片和页面内容。作者观察到大多数 query 只与文档局部相关，提出端到端 multimodal sparse sampler：PDF parser 抽取文本 blocks 与图像 blocks/图注；BGE-M3 文本 encoder 将文本块编码；MLLM visual encoder 编码图像块，mean-pool 并投影至文本检索空间。query embedding 与每个块 embedding 做相似度检索，按 Top-k 采样证据。检索阶段综合图像和文本，生成阶段将原始文本和图像视觉 token 交给 MLLM 作答。

论文使用不同表征完成检索和生成：检索融合向量供匹配，图像生成时仍用原生视觉特征避免与 MLLM 原连接器空间分布不一致。整个系统的 sparse 指的是“选少数文本/图像证据块送入生成器”，不是在原模型 prefill attention matrix 内构造稀疏 QK mask。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–3 | 长 PDF、内容稀疏选择动机和贡献 |
| 2 Related Work | 3–5 | 文本 RAG、视觉 RAG、多页模型 |
| 3 Method | 5–7 | 文本/图像嵌入、相似度检索、联合训练 |
| 4 PaperPDF 数据集 | 8–10 | 学术 PDF 数据与 evidence QA 构造 |
| 5 Experiments | 10–16 | MMLongBench、DUDE、MM-NIAH、采样消融与效率 |
| 6–7 Conclusion/Limitations | 17 | 结论和限制 |
| Appendix | 22–27 | prompts、更多案例和问答类型 |

## 训练、数据和评测（PDF pp. 5–16）

- **训练目标：** 对 query 和正确证据图像/块用对比式 retrieval loss，配 hard negatives；同时用 response generation cross-entropy 训练 MLLM 依据抽取证据回答。两个 LoRA adapter 分别适配检索和 QA。
- **Evidence 类型：** 单段/单图证据；跨段落证据（先对段落摘要再选相关 chunks）；section evidence（保留完整 section 内文本、图表和图片）。训练问答由 commercial MLLM APIs 协助构造并过滤。
- **PaperPDF：** 作者报告约 60K 英文、10K 中文学术 PDF，经构造得到百万级训练 QA 和约 10K 测试 QA；含长文、图文混排和跨段推理。来源版权/版本信息需按原文和项目登记，不把模型生成标注当作人工 gold 的等价物。
- **其他评测：** MMLongBench-Doc、DUDE、MM-NIAH、单页文档 QA 等；输入格式有各数据集差异。对 PaperPDF 以 GROBID/MinerU 分析文档，其他集可能输入整页图像与 OCR blocks。
- **效率：** 生成时默认取 Top-5 采样结果；论文报告训练使用 128 Ascend 910B NPU、1 epoch、learning rate 4e-5（PDF p. 10）。此训练成本远高于当前 proposal 已验证条件。
- **质量/消融：** sampler 使其长 PDF 指标提升；Top-k 从 1 增加至更多 evidence blocks，召回上升、token 数和 QA 成本也增加（表 14，PDF p. 16）。结构化多 evidence 数据比仅单证据设置有助于复杂推理。检索/QA 模块误差会共同影响端到端效果。
- **限制：** 仍需要训练资源；依赖 parser/块切分、预训练 embedding 与检索模块；尽管比全文件输入省上下文，检索错误会漏证据；作者报告结论以已测文档集为界。

## 对当前候选题目的影响

1. 这是最强的**应用目标近邻**：多页 PDF QA、query-conditioned sparse evidence、跨段落/多证据；因此“query-aware evidence page selection / sparse sampling”一词不能单独构成贡献。
2. 可能区别在机制：PDF-WuKong 以检索 encoder/相似度先选证据块并训练 sampler；拟议课题若成立，是不训练检索器、直接改变 Qwen2.5-VL prefill 内 query-to-key attention connections，并在固定连接数下按页面/跨页约束重新分配。
3. 但“按 page boundary 做自适应预算”还需证明能优于更简单的 Top-k 检索、等页配额、FlexPrefill/CRISP、VecAttention 等。若无法建立该增量，宜改成有控制对比的分析型题目，而不是继续宣称新 sparse sampler。
4. 不能把本研究写成首个 end-to-end sparse sampling for PDFs；可直接用它作为强非注意力 RAG 基线或限定讨论范围。

## 已核实与未核实

- 已核对：文本/图像表示、相似度检索、Top-k evidence、LoRA retrieval/QA adapters、PaperPDF、多证据类型、主评测和采样消融。
- 未核实：开源 checkpoint/代码的具体许可证与当前依赖状态、复现准确度、与当前 MMLongBench snapshot 的可比协议、本地 GPU 成本。
