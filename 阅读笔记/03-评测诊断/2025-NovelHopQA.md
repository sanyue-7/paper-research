---
title: "NovelHopQA: Diagnosing Multi-Hop Reasoning Failures in Long Narrative Contexts"
author: "Abhay Gupta, Michael Lu, Kevin Zhu, Sean O'Brien, Vasu Sharma (Algoverse AI Research / UC Berkeley / Meta FAIR)"
year: 2025
journal: "arXiv 2506.02000v2"
tags: [数据/评测基准, 任务/长上下文, 任务/多跳推理, 方法/评测方法]
keywords: ["NovelHopQA", "多跳推理", "长叙事", "hop depth", "关键词引导段落链", "golden-context 过滤"]
pdf_link: ""
related: ["[[2026-WildTrace]]", "[[2025-LongBench-v2]]", "[[2024-Loong]]", "[[_MOC-评测方法论]]"]
status: "已完成"
---

> 精读来源（2026-09-07 补课）：arXiv 2506.02000 **v2 官方 HTML 实验全文**（https://arxiv.org/html/2506.02000）——本机网络对 arxiv 域名层封锁导致 PDF 无法落盘（详见 `Paper/下载记录_2026-09-07.md`），改用同源 HTML 全文精读并经 WebFetch 抓取核验。

## 摘要（一句话）

**从 83 部公版小说采样 64k–128k token 连续片段，用"关键词引导段落链 + 增量 QA 再生成"构造 4,000 道 1–4 跳问答（golden-context 过滤后剩 3,842 道），测出模型准确率随跳数与长度"双重下降"——单纯扩大上下文窗口不保证长叙事多跳推理稳健。**

## 背景与问题

- 长上下文能力评测长期聚焦"检索/单跳"：模型能找回 needle，不等于能在长叙事中做**多跳推理**（把分散在多个段落的线索拼起来）。
- 现有叙事长上下文基准确少把**跳数（hop depth）与长度联合受控**并诊断推理失败模式。
- 论文问题：在 64k–128k token 的**自然叙事**上，跳数增加时模型为什么失败、失败在哪个环节？

## 核心方法

### 1. 语料与长度设计（三档受控，非自然整本书）
- 83 部公版小说（Project Gutenberg）；从连续文本**采样固定长度窗口**：64k / 96k / 128k 三档。
- 原文（§3.4）："Each 64k, 96k, or 128k window is sampled from a continuous span, with all hop paragraphs required to fall within it"——长度是**刻意设置的分桶**，所有 hop 段落须落在窗口内。
- ⚠️ 与 risk_table 备注核对：NovelHopQA 长度档是 **64k/96k/128k 三档**（不是只有 64k/128k 两档），且是"受控长度窗口采样"，非纯自然长度分层。

### 2. Hop 深度 H∈{1,2,3,4} 的四段式构造（§3）
1. **小说选择**；
2. **锚点关键词发现**：GPT-4o-mini 生成 5 个情节核心锚点（人物/地点/物品），滤掉低频词；
3. **段落链 + 增量 QA 生成（§3.4）**：Hop1 选含锚点 k₁ 的段落生成单跳 QA；Hop h 从当前上下文提新关键词 kₕ、采样同时含 k₁ 与 kₕ 的段落追加，然后让 GPT-4o **基于全部已追加上下文重新生成融合 h 段证据的新 QA**——4 跳样例经历 4 轮问题精化；段落互斥，7 次找不到匹配段落则中止重启；
4. **最终 QA 验证（§3.5 golden-context filtering）**：把全部 7 个评测模型放在生成 QA 的原始 golden context 上作答，**任一模型答错即丢弃该题**（all 7 models must get it right）。1/2/3/4-hop 各移除 37/39/40/42 题 → 过滤后剩 3,842 题（附录 B.1 Table 5）。另做无关/无上下文 sanity check（§3.6），去除上下文后准确率低至 1–7%，排除记忆泄漏。

### 3. 评测协议与指标
- 全长上下文作答 + RAG 两种设定；正确答案由 **GPT-4.1 + CoT 提示自动判定**（对错二元，非 LLM 打分）。
- 未设"拒答/IDK"输出通道。

## 结论与思考

**核心发现（Table 3）**：
- **双重下降**：从 1→4 跳准确率持续降；64k→128k 再降（1 跳 64k 平均约 86%，4 跳 128k 最强模型 <80%）。
- Gemini 2.5 Pro 与 o1 稳居前二；最难的 4 跳 + 128k 组合，顶尖模型也 <80% → 长上下文多跳推理仍未解决。
- RAG（只给 ~2.5k 检索片段）平均约 48.86%，比全长上下文低 25–35 分 → 检索式架构在长叙事多跳上反而不如全长。
- 失败模式（附录 D）四类：漏末跳整合、实体混淆、证据组合不全、上下文漂移——**全是"答了但答错"，无"承认不知道"类**。

**论文自我声明的局限（§7）**：
- 语料仅 Gutenberg 公版小说 → 历史性书面英语、纯叙事域；
- QA 由 GPT-4o 生成、GPT-4.1 评分 → 可能继承模型特有盲点，需人工/混合裁决；
- 只报 accuracy（GPT-4.1+CoT 判定），措辞灵活性有限。

**我的思考**：
- ❓ **与 WildTrace 的关系**：NovelHopQA 是"合成受控多跳链"（关键词引导、逐跳精化、golden-context 保证可答），WildTrace 是"源内自然证据轨迹"——两者都在自然文本上测多跳，但证据组织方式相反（人工引导的受控链 vs 文档自身逻辑），这正好是"可控 vs 自然"光谱上的两个点。
- ❓ **可答性处理**：NovelHopQA 与 WildTrace 一样，**把"可答"当构造期保证而非被测维度**——"任一模型答错即丢弃"比 WildTrace 的"强读者能答"更狠（7/7 模型全对才留），发布集每题都对最强模型可答 → **不可答题/该拒才拒同样无从得分**，与 LC-EVAL-01 wedge 一致。
- 💡 对 LC-EVAL-01 的意义：NovelHopQA 证明"在自然长叙事上做长度×跳数联合受控"可行，但其窗口从 64k 起且是必答型；8K–64K 的中短可控档 + 不可答判别仍是其未覆盖区间。
- 💡 它是 LC-EVAL-03（自然证据轨迹，已废弃）的**部分重叠-高**近邻：risk_table #2 判定 L2，注意不要与它撞"自然叙事多跳"卖点。

## 概念链接

- [[2026-WildTrace]] — 同为自然文本多跳评测：可控链（NovelHopQA）vs 源内自然轨迹（WildTrace）
- [[2025-LongBench-v2]] — 同为真实语境深推理评测；LongBench v2 是多任务选择题、NovelHopQA 专攻叙事多跳
- [[2024-Loong]] — "证据分散必须读全"哲学在单文档叙事上的延续
- [[极限标签分类 (Extreme-label Classification)]] — LongICLBench 防偷懒思路对照（防"局部线索"）
- [[Lost-in-the-Middle]] — 多跳失败与位置感知缺陷的关联
- [[自演化 (Self-Evolution)]] / 概念不需要全部列出，保留与本笔记论证相关者即可

## 〔2026-09-07 补课：LC-EVAL 审计接口备忘〕

- risk_table #2：NovelHopQA 2025，评测基准，**LC-EVAL-03/LC-EVAL-02 跨点，部分重叠-高**，L2。判定理由：自然叙事 × hop 深度(1-4) × 长度(64-128K) 联合可控；**但链为关键词引导生成、非纯源内证据**。
- 本次全文核对修正/补充：长度是 **64k/96k/128k 三档受控窗口**（risk_table 简写"64-128K"准确但漏 96k 档）；golden-context 过滤是 **7/7 模型全对才保留**（比"强读者可答"更严）；全文无 refusal/IDK/unanswerable 评分通道 → 与 LC-EVAL-01 "自然长文档 × 可答性评测"不构成直接撞车，但注意避免以"自然叙事多跳"作为自己的核心卖点（已被圈占）。
