---
title: "LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks"
author: "Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Yuxiao Dong, Jie Tang, Lei Hou, Juanzi Li (清华/Zhipu.AI)"
year: 2025
journal: "ACL 2025 main (2025.acl-long.183), pages 3639–3664"
tags: [数据/评测基准, 任务/长上下文, 任务/深推理, 方法/评测方法]
keywords: ["LongBench v2", "深理解", "多任务", "多选题", "invalid output", "25%补偿", "CoT", "推理时扩展"]
pdf_link: "[[LongBench v2 Towards Deeper Understanding and Reasoning.pdf]]"
related: ["[[2025-NovelHopQA]]", "[[2026-WildTrace]]", "[[2025-100-LongBench]]", "[[_MOC-评测方法论]]"]
status: "已完成"
---

> 精读来源（2026-09-07 补课）：**本地真 PDF** `Paper/LongBench v2 Towards Deeper Understanding and Reasoning.pdf`（ACL Anthology 2025.acl-long.183，10.3MB，26 页，fitz 全文提取核验）。数字与引文均出自该 PDF。

## 摘要（一句话）

**503 道人工构造的深推理多选题，上下文 8k–2M words（多数 <128k），覆盖 6 类真实多任务；人类专家 15 分钟限时仅 53.7%，最强直答模型仅 50.1%，而 o1-preview（长推理）达 57.7%——证明长上下文瓶颈已从"能读"转向"深理解+推理时扩展"。**

## 背景与问题

- 现有长上下文基准（LongBench/NIAH 等）多为**抽取式问答**——答案直接在材料里，现代长上下文模型与 RAG 几乎满分（NIAH 完美召回），无法反映"深理解"。
- 大量依赖合成任务、且 F1/ROUGE 指标不可靠。
- 论文目标四原则（§1）：① Length 8k–2M words（多数 <128k）；② Difficulty 高到人类专家带检索 3 分钟内也答不对；③ Coverage 覆盖真实场景；④ Reliability 全用多选题保证可判。
- 核心问题：长上下文 LLM 能否"深理解、学习并推理"超长文本，而非仅检索？

## 核心方法

### 1. 数据（503 题 / 6 大类 20 子任务，全英文）
- 6 类：单文档 QA、多文档 QA、长上下文 ICL、长对话历史、代码仓库理解、长结构化数据理解（Table 1）。
- 构造：97 名高学历标注者 → 24 名审核者；自动审（3 个长上下文 LLM 全对=太易）→ 人工审（须客观有唯一正确解、3 分钟内带检索也答不对）。
- 数据统计：中位 54k words、平均 104k words；随机基线 25%。
- 多选题 + 人工复核 → "客观正确、可靠评测"。

### 2. 评测协议（重要：invalid output 处理 = LC-EVAL-01 论证关键）
- 直接作答 vs CoT 提示，报告 accuracy。
- **Table 2 注**（关键原文）："To account for model responses and human responses that do not yield a valid choice, we report the compensated results in Table 5, where these cases are counted towards the accuracy with a random probability of 25%."——**无效输出按 25% 随机概率计入正确率**。人类专家 15 分钟限时后允许答 "I don't know the answer"（8% 数据发生此情况）。
- **Table 5 注**（关键原文）："Due to the model's occasional refusal to answer or errors in the answer format under our zero-shot prompting, which leads to the failure of parsing selected options, these cases are classified as invalid outputs (invalid output rate presented in the table). We account for such cases by applying a 25% accuracy rate, and the compensated results are shown in this table. We also apply this compensation method to human baselines for cases where the human response is 'I don't know the answer'."
- **§6 Compensated Results**："The proportion of invalid outputs is relatively small, and it does not affect the conclusions drawn from our experimental results."

### 3. 实验
- 覆盖开源+闭源多模型；报告 overall/easy/hard × short/medium/long（<32k / 32k–128k / >128k）分组；YaRN 消融（>32k 上显著提升）。

## 结论与思考

**核心发现**：
- **R1（人类也很难）**：人类专家 15 分钟限时仅 53.7%，说明题目难度真实（接近随机 25% 的 2 倍余）。
- **R2（直答模型不如人类）**：最强直答模型仅 50.1%；o1-preview（长推理）57.7% 超人类 4%。
- **R3（推理时扩展关键）**：CoT 平均提升开源模型 ~3.4%；o1-preview 类"多思考"是应对深推理的自然方向。
- **R4（规模效应）**：同族大模型显著优于小模型（GLM-4-Plus/Qwen2.5-72B/GPT-4o ~40%+ vs 小模型 ~30%）。
- **R5（invalid 处理不影响结论）**：拒答/格式错被归 invalid、按 25% 补偿，占比小、不改变结论（Table 5 / §6）。

**好在哪里**：
- ✅ 用"人也在文档里找不到"的难度门槛 + 多选题格式 → 结果可靠可复现；
- ✅ 把评测重心从"检索/抽取"推向"深理解+推理"；
- ✅ 用 invalid output 补偿处理避免解析噪声，方法透明。

**我的思考**：
- ❓ **与 LC-EVAL-01 的直接关系（本次全文核验最重要收获）**：LongBench v2 **不做不可答题评测**——它构造的就是"有唯一正确解"的题；当模型拒绝作答/格式错误时，它把这种**本可成为"该拒才拒"信号的行为**当作 invalid output，并按 **25% 随机概率补偿计分**（=假设随机猜对的期望），等于**把拒答当解析噪声而非被测能力**。这正是 LC-EVAL-01 "把 answerability 从噪声变成被测维度"论证的实证锚点 `[本次 PDF 全文 Table 2 注 + Table 5 注 + §6 确认]`。
- ❓ 但注意边界：LongBench v2 是"必答型+选择题"评测，它排除不可答题是设计使然（保证客观评分），并非"没想到 IDK"；LC-EVAL-01 的差异在于把"证据不足时的拒答质量"本身做成开卷评测维度（自然长文档 + 开放回答 + 该拒才拒率/校准），二者问题设置不同。
- 💡 "人类限时后可说 I don't know（8%）"是一个有趣的对照——**人类有 IDK 出口、模型没有**；LC-EVAL-01 恰好可以讨论：当允许模型说"不知道"时，模型的选择性作答质量如何。
- 💡 与 100-LongBench 的关系：LongBench v2 用"任务真实+难度+多选题"推深理解；100-LongBench 用 LongScore 防"平均分混淆基线能力"——两者都反对"不诚实评测"，LongBench v2 走真实任务线、100-LongBench 走度量方法线。

## 概念链接

- [[2025-NovelHopQA]] — 同为真实语境深推理；LongBench v2 是多任务多选、NovelHopQA 是叙事多跳
- [[2026-WildTrace]] — 同为"评测越来越骗不了模型"链条；WildTrace 更重证据轨迹自然性
- [[2025-100-LongBench]] — LongScore 防"平均分混淆基线能力"，方法论互补
- [[LongBench]] / [[LongBench-Chat]] — 被 LongBench v2 指为"抽取式为主、不够深"的前代
- [[Lost-in-the-Middle]] — 位置感知问题在深推理场景的延伸
- [[困惑度 (Perplexity)]] — 反"不可靠指标"叙事对照

## 〔2026-09-07 补课：LC-EVAL 审计接口备忘〕

- risk_table #9：LongBench v2，ACL 2025 main，LC-EVAL-01/LC-EVAL-03 **参考**，L3；本次补全 ACL 版 DOI=10.18653/v1/2025.acl-long.183（此前"DOI 待补"标记已可去除）。
- 审计 §3.3 引用的"LongBench v2 把偶发拒答按 25% 随机补偿当噪声"已在 **PDF Table 5 注原文**逐字确认：invalid outputs（含 refusal to answer + 格式错误）按 25% accuracy 补偿计分。该论据从"转述"升级为"一手原文核验"。
- 追加：人类专家限时后有 "I don't know" 出口（8%），而模型无此出口——LC-EVAL-01 related work 可用的一个对照细节。
