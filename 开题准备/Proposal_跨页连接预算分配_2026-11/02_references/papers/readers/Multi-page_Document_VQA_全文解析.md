# Multi-Page Document Visual Question Answering using Self-Attention Scoring Mechanism

## 文献信息与解析边界

- 发表：ICDAR 2024 / Springer LNCS 14804，页码 219–232；作者稿 arXiv:2404.19024。
- 来源：[本地正文 PDF](../PDFs/Kang_2024_Multi-page_Document_VQA_arXiv2404.19024.pdf)，PDF 15 页；正文 pp. 1–12。
- 该文是多页文档“问题—页相关性”直接近邻，解析重点放在它实际做的页面排序与任务限制。

## 核心问题与方法

单页 DocVQA 模型直接拼接很多页时，显存和计算成本增长。作者以 Pix2Struct-Base 做纯视觉文档 QA：把自然语言问题渲染为图像，贴到每个页面上，与页面图像共同编码。先训练单页 QA；再冻结底层模型，训练一个 self-attention scoring module，为每个 question–page 对生成相关概率。测试时逐页计算分数、取 Top-1 页，再仅将该页送入 encoder–decoder 生成答案。

训练标注假设每道题只有一个 positive evidence page；其余页为 negative。为省成本和缓解类别不平衡，每个问题只抽一个随机 negative page，与 positive 成对训练，以 MSE loss 和 label smoothing 优化。评测阶段却必须扫描输入文档中的每页，故评分器计算仍随页数增长。该模块用编码特征首向量作为聚合表示；验证集消融里优于 CLS token 和 adaptive average pooling。

## 章节导航

| 原文部分 | PDF 页 | 内容 |
|---|---:|---|
| Abstract、1 Introduction | 1–2 | 多页 QA 及 OCR/视觉表示动机 |
| 2 Related Work | 3–4 | 单页、MP-DocVQA 与相关架构 |
| 3 Method | 4–7 | 问题定义、Pix2Struct、评分器、训练/推理流程 |
| 4 Experiments | 7–10 | 数据、消融、对照及全页扩展 |
| 4.5 Analysis、Conclusion | 10–12 | 错误案例及多页证据假设局限 |

## 实验与结果（PDF pp. 7–12）

- **数据：** MP-DocVQA，原数据每个文档最多 20 页；作者为验证/测试扩展为完整文档版本，测试集最高 793 页、平均 38.5 页，文档总页数约增至原来 7 倍。
- **指标：** page prediction accuracy 与 ANLS（回答相似度）。
- **标准 MP-DocVQA 测试：** 页面预测 81.55%，ANLS 0.6199；Hi-VT5 为 79.23%、0.6201（表 2，PDF p. 10）。
- **全页扩展：** 测试页面预测下降到 60.45%，ANLS 到 0.5394；验证集也下降。说明随着候选页增多，Top-1 证据页识别明显更难；回答分变化与页识别不是完全一致（PDF p. 10）。
- **误差分析：** gold page 错但回答正确的样本说明答案可能由多页共同支持；作者承认“每题只有一个证据页”的数据假设并不总成立。另有页预测正确但模型读取视觉证据/推理错误的情况（PDF pp. 11–12）。

## 与当前选题的关系

1. 这是“query 与 PDF 证据页对齐”的**直接语义近邻**，早于当前候选；不能把“问题相关页选择”本身当成新贡献。
2. 它在独立视觉评分器上做 page-level Top-1 retrieval，属于先检索页、后生成；不修改同一多模态模型的 prefill QK attention mask，不在页面内按 query tile 建连接预算，也不能直接选择多个跨页证据的分配比例。
3. 若继续做 sparse prefill，题目应区分“页面排序”与“prefill QK 连接预算分配”，并报告多证据/跨页 gold page recall，比较 Top-k page retrieval 和全模型稀疏 attention。
4. 单页 positive 假设不适合直接移植到 MMLongBench-Doc 的跨页题。需要依据数据源实际 evidence-page 集合作为评测，不把单一 gold page accuracy 当唯一指标。

## 已核实与未核实

- 已核对：positive/negative 构造、冻结模型的评分器、Top-1 测试路径、标准与全页扩展结果以及作者指出的多页证据失效。
- 未核实：其代码在当前 PyTorch/Transformers 版本的运行状态、Qwen2.5-VL 兼容性；本课题尚未建立相同页排序器的实测成本。
