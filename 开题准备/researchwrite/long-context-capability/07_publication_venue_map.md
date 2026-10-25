---
updated: 2026-10-19
skills: nature-academic-search; nature-ref-verifier; researchwrite
skill_date: 2026-10-19
status: representative venue map; not exhaustive bibliography
---

# 候选路线代表文献的会议出处

## 阅读口径

“参考了顶会论文”不等于“每个候选方法都来自顶会”，也不等于“该方法适合本项目”。下表只列当前候选矩阵和核心论证链中已实际引用、且能由正式论文集页面确认的代表作。ACL、NAACL、EMNLP 是本方向的重要 NLP 会议；ICLR、ICML、NeurIPS 是主要机器学习会议。EMNLP Industry Track 是 EMNLP 的产业轨道，引用时保留 track 名称，不与主会论文混写。

发表状态决定我们如何描述和加权一篇论文，不决定它是否值得纳入研究。同行评审的顶会/期刊论文优先用于梳理成熟方法与代表性基线；arXiv 预印本、workshop 和在投稿件可用于跟踪前沿、发现潜在近邻，但必须核实并注明当前状态，不能称作已发表或已同行评审成果。只要与最终问题相关，不论 venue 或状态，均可影响新颖性判断。

**研究撞车不等于抄袭。** 撞车核查比较已有问题、机制、方法和贡献与拟议工作的重合程度；抄袭关注是否未恰当注明地使用他人的文字、想法、方法或结果。正确引用不能自动证明选题新颖，主题相似也不能单独证明抄袭。最终方向确定后按项目规则做一次定向撞车扫描，记录检索式与日期；之前维持“未审计”。（概念参考：[ORI 对研究不端中抄袭的定义](https://ori.hhs.gov/definition-research-misconduct)、[ORI 关于观点抄袭的说明](https://ori.hhs.gov/plagiarism-ideas)。）

## 已核实的正式会议论文

| 会议 | 代表论文 | 在本项目中的作用 |
|---|---|---|
| **NeurIPS 2020** | RAG: *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | 参数记忆与非参数检索记忆结合的基础方法；背景，不是本项目新方法 |
| **NAACL 2021** | QASPER: *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers* | 长文档 QA 数据集与段落证据标注；支持评估设计，不是方法候选 |
| **ICLR 2024** | RAPTOR: *Recursive Abstractive Processing for Tree-Organized Retrieval* | 树状层级检索近邻；与文档结构化记忆直接相关 |
| **ICLR 2024** | *Retrieval Meets Long Context Large Language Models* | 比较检索增强与上下文窗口扩展，说明两种机制可比较、可组合 |
| **ICLR 2024** | SELF-RAG: *Learning to Retrieve, Generate, and Critique through Self-Reflection* | 检索触发与证据批判机制；RAG 子策略近邻 |
| **ACL 2024 Long Papers** | LoCoMo: *Evaluating Very Long-Term Conversational Memory of LLM Agents* | 长期对话记忆数据与评测的背景材料；不等同于静态长文档 QA |
| **EMNLP 2024 Main** | LongRAG: *A Dual-Perspective Retrieval-Augmented Generation Paradigm for Long-Context Question Answering* | 长文档 QA 中的 RAG 系统近邻 |
| **EMNLP 2024 Industry Track** | Self-Route: *Retrieval Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid Approach* | RAG/全文路径的按查询路由先例；当前降为主线内的可选策略/基线 |
| **ACL 2025 Long Papers** | RMM: *In Prospect and Retrospect: Reflective Memory Management for Long-term Personalized Dialogue Agents* | 多粒度、反思式长期记忆的相关工作 |
| **NAACL 2025 Long Papers** | MADial-Bench: *Towards Real-world Evaluation of Memory-Augmented Dialogue Generation* | 记忆增强对话评测的相关工作 |
| **ICML 2026 / PMLR 306** | HiCI: *Hierarchical Construction–Integration for Long-Context Attention* | 原生窗口内层级注意力近邻；项目算力筛查显示作者训练配置超出本机条件，暂作方法参照 |
| **ICML 2025 / PMLR 267** | RocketKV: *Accelerating Long-Context LLM Inference via Two-Stage KV Cache Compression* | 正式会议论文；只在项目允许的免训练比较走廊中作对照 |
| **ACL 2026 Long Papers** | StratMem-Bench: *Evaluating Strategic Memory Use in Virtual Character Conversation Beyond Factual Recall* | 长期对话中策略性记忆使用的相关评测，不直接验证文档层级检索 |

## 当前按预印本或尚未确认会议版本处理的代表作

| 文献 | 当前记录 | 使用方式与边界 |
|---|---|---|
| H2MT (2026) | **arXiv:2605.24930 预印本。曾提交 ICLR 2026；OpenReview 当前状态为 “Withdrawn Submission”。不属于 ICLR 2026 收录论文。** | 作为层级语义树、节点记忆和查询路由的预印本近邻/启发来源；其结果按预印本证据处理，不能称“顶会 H2MT”或已同行评审成果 |
| MemGPT (2023) | 项目索引记为 arXiv | 外部记忆系统的早期代表；用于方法史和概念对比 |
| RHELM (2026) | 项目索引记为 arXiv 预印本 | 记忆评测相邻工作；正式出处待后续按索引流程核验 |
| EntropyInfer / *From Rigid to Dynamic* (2026) | **arXiv:2606.09508 预印本；截至 2026-10-19，本轮未核到正式会议论文集版本** | 只作项目允许范围内的预印本比较材料；若后续出现正式版本，应更新状态后再引用 |

本表不是全项目参考文献清单。PaceLLM、Titans、HAT 等若进入 proposal 正文，须继续按 `Paper/Paper文献库板块索引_2026-09-08.md` 核验正式出处；不得根据本表推断其会议状态。RocketKV、EntropyInfer、H2MT 的状态已在索引中按 2026-10-19 的核验结果补记。出处冲突以该索引为准并记录修正。

## 对当前选题判断的含义

- 候选主线不是“RAG 本身”，而是固定预算下外部记忆怎样组织长文档、何时能保留与取回证据；RAG 是实现检索和形成对照的一种策略。
- 领域内确有顶会 RAG 研究，如 NeurIPS 的基础 RAG、ICLR 的 SELF-RAG/RAPTOR/检索与长上下文比较、EMNLP 的 LongRAG 与 Industry Track Self-Route。因此不能说“RAG 不适合独立研究”；准确说法是：**泛化的 RAG 主题不足以构成当前项目的窄研究问题，除非进一步指定新的变量、任务边界或可检验机制。**
- 当前材料中既有顶会论文，也有 arXiv 预印本和数据/基准论文；候选方向是综合方法脉络、现有资产与资源约束形成的研究问题草案，不是由某一篇顶会论文直接推出。
- 所列会议出处能证明论文被相应会议接收/收录，不证明研究空白、创新性或本项目可复现性。所有候选课题在最终定向扫描前仍标“未审计”。

## 官方出处链接

- RAG / NeurIPS 2020：<https://proceedings.neurips.cc/paper/2020/hash/6b493230-Abstract.html>
- QASPER / NAACL 2021：<https://aclanthology.org/2021.naacl-main.365/>
- RAPTOR / ICLR 2024：<https://openreview.net/forum?id=GN921JHCRw>
- Retrieval Meets Long Context / ICLR 2024：<https://openreview.net/forum?id=xw5nxFWMlo>
- SELF-RAG / ICLR 2024：<https://openreview.net/forum?id=hSyW5go0v8>
- LoCoMo / ACL 2024：<https://aclanthology.org/2024.acl-long.747/>
- LongRAG / EMNLP 2024：<https://aclanthology.org/2024.emnlp-main.1259/>
- Self-Route / EMNLP 2024 Industry：<https://aclanthology.org/2024.emnlp-industry.66/>
- RMM / ACL 2025：<https://aclanthology.org/2025.acl-long.413/>
- MADial-Bench / NAACL 2025：<https://aclanthology.org/2025.naacl-long.499/>
- HiCI / ICML 2026：<https://proceedings.mlr.press/v306/zeng26u.html>
- StratMem-Bench / ACL 2026：<https://aclanthology.org/2026.acl-long.1491/>
- H2MT / arXiv 2026：<https://arxiv.org/abs/2605.24930>；OpenReview ICLR 2026 投稿记录（当前标记 Withdrawn Submission）：<https://openreview.net/forum?id=X8EpTbI5ov>
- MemGPT / arXiv 2023：<https://arxiv.org/abs/2310.08560>
- RHELM / arXiv 2026：<https://arxiv.org/abs/2605.31086>
- EntropyInfer / arXiv 2026：<https://arxiv.org/abs/2606.09508>
- RocketKV / ICML 2025：<https://proceedings.mlr.press/v267/behnam25a.html>

所用技能：nature-academic-search、nature-ref-verifier、researchwrite；日期：2026-10-19。
