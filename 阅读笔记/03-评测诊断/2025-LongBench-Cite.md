---
title: "LongCite: Enabling LLMs to Generate Fine-grained Citations in Long-Context QA"
author: "Jiajie Zhang, Yushi Bai, Xin Lv, Wanjun Gu, Danqing Liu, Minhao Zou, Shulin Cao, Lei Hou, Yuxiao Dong, Ling Feng, Juanzi Li (清华/Zhipu.AI)"
year: 2025
journal: "Findings of ACL 2025 (2025.findings-acl.264), pages 5098–5122"
tags: [方法/评测基准, 任务/长上下文, 任务/引用生成, 方法/SFT, 数据/SFT数据集]
keywords: ["LongCite", "LongBench-Cite", "LQAC", "句级引用", "CoF", "可核验性", "幻觉"]
pdf_link: "[[LongBench-Cite Findings of ACL 2025.pdf]]"
related: ["[[2025-LongBench-v2]]", "[[2025-LongPo]]", "[[2025-LongBioBench]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

> 精读来源（2026-09-07 补课）：**本地真 PDF** `Paper/LongBench-Cite Findings of ACL 2025.pdf`（ACL Anthology 2025.findings-acl.264，800,920 B，25 页，fitz 全文提取核验）。数字与引文均出自该 PDF。

## 摘要（一句话）

**提出 LongBench-Cite 基准测长上下文 QA 的"句级引用"质量（LQAC），并用 CoF 管道自动构造 LongCite-45k SFT 数据、训出 LongCite-8B/9B，使 8B/9B 模型在引用质量上超过 GPT-4o（citation F1 +6.4%/+3.6%、粒度细一倍）——用"可核验引用"缓解长上下文幻觉。**

## 背景与问题

- 长上下文 LLM 回答可信度低：输出无引用 → 用户难以在超长文本中核验 → 幻觉风险大。
- 现有引用方案两类都有缺陷（§1/Figure 1）：
  - **RAG**：上下文不完整 → 回答质量受损；引用粗（整页/粗 chunk）；
  - **Post-hoc**：管线复杂、用户等待长；引用也粗。
- 研究问题：能否让长上下文 LLM **一次生成 + 句级引用**，同时保证回答质量、引用粒度与等待时间？

## 核心方法

### 1. LongBench-Cite 基准（对 LC-EVAL-01 = 归因/引用轴近邻）
- 数据：从既有 LongBench（MultiFieldQA-en/zh、HotpotQA、DuReader、GovReport）与 LongBench-Chat（50 真实查询）**复用/改造**为"长上下文 + 句级引用"问答（Table 6）——非全新语料。
- 评测两维（§3.3）：
  1. **Correctness**：去掉引用 token 后由 GPT-4o 按 query+groundtruth 打分；新增 **correctness ratio CR = C/CLQA**，衡量加引用是否伤/助回答；
  2. **Citation quality**：citation F1（recall×precision）+ **citation length**（引用粒度，越低越细）——recall 用 GPT-4o 判 fully/partially/not support（0/0.5/1），precision 判每条引用 relevant 与否。
- 评测 7 个流行长上下文 LLM（3 闭源+4 开源，LAC-S 默认设定：一次读全文+生成句级引用）。

### 2. CoF（Coarse-to-Fine）构造管道（§4）
四段式：① 长文本上 Self-Instruct 生成 query+answer；② 用 answer 检索 chunk → LLM 加 chunk 级引用；③ LLM 从被引 chunk 中定位**证据句**做句级引用；④ 丢弃引用不足的实例。→ 产出 LongCite-45k（44,600 条，上下文 ≤128k）。

### 3. 模型
用 LongCite-45k SFT GLM-4-9B 与 Llama3.1-8B → LongCite-9B/8B（支持 128k）。

## 结论与思考

**核心发现**：
- 现成长上下文 LLM 在 LongBench-Cite 上 LQAC 表现有较大提升空间；ICL 现场加引用反而比 vanilla long-context QA 正确率略降；
- LongCite-8B/9B citation F1 超 GPT-4o 6.4%/3.6%，粒度（citation length）约细一倍；
- **SFT 带引用信息可缓解幻觉**，并让模型更均匀全面地利用上下文（而非只盯一段），回答正确率比标准长上下文 SFT 更高。

**好在哪里**：
- ✅ 把"引用可核验"变成可自动评测的维度（citation F1 + correctness ratio），且用 GPT-4o 判分替代早期 NLI 判分、与人工更一致；
- ✅ CoF 管道能低成本自动产出句级引用 SFT 数据，可扩展；
- ✅ 直接回答"引用会不会牺牲回答质量"——给出定量 CR。

**我的思考**：
- ❓ **对 LC-EVAL-01 的意义（risk_table #3 核验）**：LongCite/LongBench-Cite 覆盖"引用能否被原文支持"（LQAC），但**全文没有任何 IDK/可答性维度**——不可答题不在其构造里（CoF 要求答案可被引用支持），拒答质量也不是被测能力。它占据的是"归因/引用"轴，LC-EVAL-01 刻意不做该轴主卖点（审计 Q3 ②），两者错位：它证明"引用可核验"已有人做，反衬"该拒才拒"仍空。
- ❓ 它与 WildTrace/LongBench v2 的关系：LongBench-Cite 是"真实语料 + 引用可核验"近邻；WildTrace 是"自然证据轨迹"近邻；LongBench v2 是"深推理多任务"——三个近邻分占归因/证据/深度三轴，均不在可答性轴。
- 💡 LC-EVAL-01 若保留"幻觉受控"辅助锚点，LongBench-Cite 的 citation-F1 思路可作为其"答则有据"维度的工具参考（显式引用、不自创）。

## 概念链接

- [[2025-LongBench-v2]] — 同组工作（清华/Zhipu，Bai/Zhang 交叉作者），v2 是深推理、Cite 是引用可核验
- [[2025-LongPo]] — 长上下文 SFT/对齐数据构建对照（LongCite-45k 是另一种高质量长 SFT 配方）
- [[2025-LongBioBench]] — 其可信度 Citation/IDK 子任务与本基准"引用核验"呼应（LongBioBench 是合成简历域）
- [[LongBench-Chat]] — LongBench-Cite 数据来源之一（真实长查询）
- [[2026-WildTrace]] — "证据可核验"光谱另一端：WildTrace 隐藏证据、LongCite 让模型自己给证据
- [[Self-Instruct]] — CoF 第一段的自指令数据生成基础
- [[幻觉]]（如无概念卡可用 [[LongBench-Chat]] 等代替）— 引用作为幻觉缓解手段

## 〔2026-09-07 补课：LC-EVAL 审计接口备忘〕

- risk_table #3：LongCite（含 LongBench-Cite），Findings of ACL 2025，评测基准+模型+SFT 数据，**LC-EVAL-01 部分重叠**，L2。判定：LQAC 句级引用可核验（自然语料）；**无 IDK/可答性维度**——本次 PDF 全文核验确认。
- 对审计 §3.3/证据简报的"归因轴已拥挤"叙事：本次一手确认 LongBench-Cite 只做"答案能否被引用支撑"，不做"证据不足是否该拒"——LC-EVAL-01 避让其轴、占用可答性轴，差异清晰。
- venue/元数据：Findings of ACL 2025，DOI=10.18653/v1/2025.findings-acl.264（PDF 首页页眉 5098–5122 确认）。
