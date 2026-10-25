---
updated: 2026-10-19
skills: nature-academic-search; nature-ref-verifier; researchwrite
skill_date: 2026-10-19
status: preliminary feasibility screen; no method selected
---

# 候选方法可行性初筛

## 检索范围与口径

本轮只对已进入比较表的 A/B/C 候选做定向核查，不构成系统综述或最终撞车审计。检索日期：2026-10-18。优先查看论文正式出版页、ACL Anthology、arXiv、作者代码仓库和模型卡；文献出版信息仍以本项目 Paper/Paper文献库板块索引_2026-09-08.md 为准。没有把搜索结果未出现某个项目写成“该项目不存在”。

使用的代表性检索式：

- site:arxiv.org long context hierarchical memory retrieval long document question answering 2025 2026 LLM
- site:openreview.net long context hierarchical memory retrieval 2025 2026 language models
- site:aclanthology.org long-term dialogue memory benchmark 2024 2025 retrieval
- site:github.com "H2MT" "Semantic Hierarchy-Aware" 与 site:github.com "2605.24930"
- site:huggingface.co/ZengXiangyu Llama-2-7b-HiCI-100k model

来源是计算语言学/机器学习领域的原始论文页、预印本页和作者仓库。H2MT 的代码检索没有在本轮确认一个可验证的当前官方仓库；OpenReview 版本提到会提供代码，但这不能替代对实际仓库、许可证和复现状态的核验。

## 候选闸门

| 路线 | 已核实的资源/实现证据 | 与单卡≤24GB的关系 | 研究竞争与范围 | 当前判断 |
|---|---|---|---|---|
| HiCI（原生窗口内层级注意力） | 本地索引已确认其为 ICML 2026 / PMLR 306。作者仓库公开代码；README 写明训练使用 8×H100 80GB（LLaMA）或 8×H200（Qwen3）。作者仓库标注代码 Apache-2.0、模型权重 CC BY-NC 4.0；Hugging Face 已有作者适配器页面。 | 作者给出的正式训练配置远高于项目上限。下载适配器做推理对照可能可行，但不能支持“本项目可训练复现”的承诺；适配器的具体上下文长度和访问状态还需选定后检查。 | 方向与导师的大方向相符，但单卡复现成本和项目已明确的范围护栏不利。 | 降为相关方法或基线，不作为当前主候选。 |
| H2MT（文档侧层级记忆与查询路由） | **发表状态：预印本·arXiv:2605.24930；曾投 ICLR 2026，OpenReview 当前标为 Withdrawn Submission，非 ICLR 收录论文。** 正文描述冻结主干上的 LoRA 适配、可学习读写标记、聚合模块和路由/查询参数训练；QA 微调最多 3000 steps。补料卡记录的 QASPER 推理显存（Qwen3-4B 10.46GB、Llama-2-7B 13.46GB 等）是预印本报告值，不能外推成本项目训练显存。其前身 HMT 有 NAACL 2025 官方 Apache-2.0 仓库。 | 预印本报告的推理结果提示特定配置下 4B 级模型可能落入 24GB 档；H2MT 两阶段训练是否可单卡完成、代码/数据与权重许可如何，仍是首要闸门。 | 直接覆盖项目的层级×记忆×检索主线，是当前候选的**预印本近邻/启发来源**；“结构可靠性/扰动 × 固定预算”是本项目提出的待验证操作化问题，不是 H2MT 结论。与该工作很近，须在问题收敛后定向扫描。 | 当前优先核验的工作候选；不是最终选题。 |
| 外部记忆与长期对话 RAG | LoCoMo 已在 ACL 2024 建立超长多会话记忆评测；RMM（ACL 2025）组合多粒度摘要与反思式检索；MADial-Bench（NAACL 2025）、RHELM（2026 预印本）、StratMem-Bench（ACL 2026）分别扩展了记忆生成/识别、异质且演化的信息、多策略记忆使用等评测。 | 可做少训练或零训练系统比较，计算门槛相对低；数据许可、评判成本和评测稳定性仍需核。 | 文献邻接密集，泛化的“记忆+RAG 提升长期对话”容易落成重复基准比较；且与原生长文档上下文扩展要区分。 | 降为相关工作和 B 的平面检索对照；除非下一轮找到更窄变量，不独立作主线。 |

HiCI 的正式出版状态，以及 H2MT 的 arXiv/撤稿状态，均以更新后的 Paper 索引为准；本表中的仓库、模型访问、显存和训练配置是作者公开材料的补充核查。H2MT 的指标属于预印本报告，只用于设立可行性闸门，不代表本项目已经复现。

## 当前设备与算力分支

本轮在项目主机只读检查到 NVIDIA GeForce RTX 3050 Laptop GPU，显存 4096 MiB（2026-10-18，nvidia-smi）。这比项目约定的≤24GB资源上限低得多；不能把项目“允许的最高配置”写成本机现有资源。用户目前尚不确定是否能用学校/云端 GPU。

- **不依赖 GPU 的主线**：按 `05_minimal_experiment_design.md` 先用 CPU 检索器验证固定 token 预算下的平面、原生层级与扰动层级证据召回。该实验研究的是结构化外部记忆/检索的证据可达性，不声称复现 H2MT 的可学习 latent memory。
- **本机 4GB 的可选生成层**：不承诺复现 H2MT 的 4B/7B 配置。只有小型量化模型通过 smoke test 后，才增加固定模型生成验证，并把结论限制在该模型和提示设定。
- **若能访问外部单卡≥24GB**：再评估 H2MT 的 4B 级推理与最小训练/适配流程；先核代码、许可和配置，训练前实测峰值显存。即便有 24GB，也不把论文配置的推理显存当成训练余量保证。

主检索实验不依赖算力答复；生成和 H2MT 训练则分别作为后续分支，按可用设备单独设定其结论范围。

## 工作候选 B 的问题草案

当前更适合先检验的窄问题是：**在固定检索 token 预算下，文档原生层级的可靠性如何影响层级检索相对平面段落检索的证据召回与成本？** 实验对照、指标和后续生成分支见 `05_minimal_experiment_design.md`。

这只是候选问题，不是已证明的空白。H2MT 预印本报告了结构清楚与弱结构场景的差异；本项目若继续走这条线，必须把“结构可靠性”转成可控制变量，例如保留原生目录、平面化、或受控扰动层级边界，并与平面检索比较。第一阶段只测证据召回、检索 token 与 CPU 成本；回答质量和显存只有在增加生成验证后才有结论。

最低可行方案尚不能定案，至少要先确认：

1. QASPER v0.3 的章节—段落—证据对齐、数据/源文献使用条件和目标 tokenizer；先用验证集做 CPU smoke test。
2. 原生、平面和扰动层级之间是否只改变层级边关系，并保证元数据 token 计入同一预算。
3. 只做支撑方法判断的固定子集实验，不扩成全量基准跑分；生成与 H2MT 训练分开设闸。
4. 在问题与比较对象收敛后，对“结构可靠性/层级路由/长文档 QA”做一次定向撞车扫描；扫描前保持“未审计”。

## 邻近文献信号（不是撞车结论）

- LoCoMo（ACL 2024）：多会话长期对话数据集，论文报告每段对话平均约 600 turns、约 16K tokens，任务包括 QA、事件总结与多模态对话。它支撑长期记忆研究的已有基线，不适合在本项目中引入多模态任务。
- RMM（ACL 2025）：按 utterance/turn/session 多粒度形成记忆，并用反思式检索更新；作者在 LongMemEval 报告相较无记忆管理基线有超过 10% 的准确率提升。此结果属于原论文，不能视为本项目预测。
- RHELM（2026 arXiv）与 StratMem-Bench（ACL 2026）：进一步覆盖演化用户信息、异质来源和策略性记忆使用，说明对话记忆已有快速扩展；它们的任务范围不等同于 H2MT 的静态长文档 QA。

上面列的是本轮检索所得代表性相邻研究，不是完整书目，也不能支持“没有相似研究”或“已有研究全部解决”的否定判断。

## 来源记录

- HiCI 正式出版页：<https://proceedings.mlr.press/v306/zeng26u.html>
- HiCI 作者仓库及硬件/许可说明：<https://github.com/zengxyyu/HiCI>
- HiCI 作者模型卡：<https://huggingface.co/ZengXiangyu/Llama-2-7b-HiCI-16k>
- H2MT arXiv 正文：<https://arxiv.org/abs/2605.24930>
- H2MT OpenReview 投稿记录（当前标记 Withdrawn Submission）：<https://openreview.net/forum?id=X8EpTbI5ov>
- HMT 官方代码仓库：<https://github.com/OswaldHe/HMT-pytorch>
- QASPER 原始论文与数据卡：<https://aclanthology.org/2021.naacl-main.365/>；<https://allenai.org/data/qasper>
- LoCoMo（ACL Anthology）：<https://aclanthology.org/2024.acl-long.747/>
- RMM（ACL Anthology）：<https://aclanthology.org/2025.acl-long.413/>
- MADial-Bench（ACL Anthology）：<https://aclanthology.org/2025.naacl-long.499/>
- RHELM（arXiv）：<https://arxiv.org/abs/2605.31086>
- StratMem-Bench（ACL Anthology）：<https://aclanthology.org/2026.acl-long.1491/>

所用技能：nature-academic-search、researchwrite；日期：2026-10-18。
