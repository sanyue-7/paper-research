---
title: "WildTrace: Benchmarking Natural Evidence Trails in Long-Context Reasoning"
author: "Zixin Chen, Peng Liu, Haobo Li, Rui Sheng, Jianhong Tu, Xiaodong Deng, Fei Huang, Kashun Shum, Dayiheng Liu, Huamin Qu (阿里巴巴等)"
year: 2026
journal: "arXiv"
tags: [数据/评测基准, 任务/长上下文, 任务/多跳推理, 方法/评测方法]
keywords: ["WildTrace", "自然证据轨迹", "source-first", "七种证据几何", "证据整合", "多阶段验证"]
pdf_link: ""
related: ["[[2024-Loong]]", "[[2025-LongBioBench]]", "[[2025-100-LongBench]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

> 精读来源（2026-09-07 补课）：arXiv 2607.09328 **v2 官方 HTML 实验全文**（https://arxiv.org/html/2607.09328v2）——本机网络对 arxiv 域名层封锁导致 PDF 无法落盘（详见 `Paper/下载记录_2026-09-07.md`），改用同源 HTML 全文精读；下方"三问确认"与数值均出自该全文并经 WebFetch 抓取核验，非摘要/记忆。


## 摘要（一句话）

**从 214 篇真实长文档自身结构中挖掘"自然证据轨迹"构建 481 道多跳推理题（13.7% 存活率），最强前沿模型仅 75.3%，诊断出模型"能找到事实但丢关系"的系统性失败模式。**

## 背景与问题

现有长上下文评测的隐蔽缺陷：**植入/逆向工程的证据**（needle、planted facts、reverse-engineered chains）与宿主文本在分布、位置、语体上不一致 → 模型可能靠"构造线索"而非真实推理得分。

真正的分析场景是：给模型一份文档，不标记任何支撑片段，让它从文档自身的因果/时间/叙事逻辑中整合分散证据。这就是 **source-internal evidence integration**。

## 核心方法

### 1. Source-first 构建管线（先挖证据，再写题）

1. 214 篇真实长文档（技术事故报告、冷门文学叙事）
2. 重叠窗口切分 → 转成证据记录（实体/事件/属性/时间标记/引用/局部关系/摘要）
3. 构建带类型的**源内图**（只有原文支持的边才加）
4. 按几何类型挖掘自然轨迹 → **轨迹确认后才写题**（问题、参考答案、关键事实、criterion-level rubric）

### 2. 七种证据几何（借鉴 Pearl 因果层级 + 多跳推理分类）

| 几何类型 | 关系需求 |
|:---|:---|
| Forward chains | 前向链式推理 |
| Intersections | 多线索交汇 |
| Comparisons | 比较 |
| Temporal reconstructions | 时间重建 |
| Causal fan-in | 因果汇聚 |
| Abductive explanations | 溯因解释 |
| Counterfactual branches | 反事实分支 |

### 3. 多阶段验证（3506 候选 → 481 通过，13.7% 存活率）

四类威胁 + 验证手段：
- **Grounding**：答案/关键事实/证据跨度/评分标准须原文支撑
- **Multi-hop necessity**：leave-one-out 消融，剔除子集即可得答案的题
- **Shortcut resistance**：geometry-specific review + no-document probe（污染检测）
- **Answerability**：证据条件化检查 + 人工/外部审计

## 结论与思考

**核心发现**：
- 18 个前沿系统全文档无证据提示下，最强仅 **75.3%**（离满分有 24.7 分鸿沟）
- 系统性失败模式：**找到实体但丢约束**、恢复单段故事但漏关键比较、列出因果要素但缺解释依赖、跟住事实路径但丢反事实分支——即"局部合理但证据关系错误"
- 表现随文档长度呈梯度下降；反事实分支类任务最弱（~49%），交汇类 ~70%
- 结论：前沿瓶颈是**保持关系的推理（relation-preserving reasoning）**，不是 token 访问

**好在哪里**：
- ✅ 直击要害：现有评测分不清"能访问"与"能整合"——WildTrace 用 source-first 设计彻底隔离了构造线索
- ✅ 七种证据几何提供了可诊断的能力剖面（比单一总分更有用）
- ✅ 验证流程极严（13.7% 存活率），质量标准很高，可信度强
- ✅ "证据-withheld 全文档评测"协议可成为未来基准的参考范式

**我的思考**：
- ❓ **与 Loong 的演进关系**：Loong 的"Leave No Document Behind"用人工构造多文档 QA 强制证据分散；WildTrace 更进一步——**单文档内部的自然证据分散**，且证据轨迹由文档自身逻辑决定而非人工拼装。这是"证据分散化"哲学的下一代
- ❓ **与 LongBioBench 的对比**：LongBioBench 用合成传记保证可控性，WildTrace 用真实文档保证自然性——**可控 vs 自然**的权衡，两者是光谱两端，中间态（半合成但证据自然）可能是空白
- ❓ 模型在反事实/因果类任务上的系统性失败，对方法论文的启示：稀疏注意力/KV 压缩如果"保持关系"能力差，在 WildTrace 上会暴露——**这可以成为评测新方法的"压力测试"**
- 💡 复刻可行性评估：数据已公开（CinderD/wildtrace），评测只需推理。但 214 篇源文档 + 图构建 + 多阶段验证的构建过程本身工程量大——**复刻成本主要在"用它的数据跑评测"而非"重建它"**。适合作为新方法的评测工具而非复刻目标

## 概念链接

- [[2024-Loong]] — 证据分散化哲学的演进：人工多文档 → 自然单文档内部
- [[2025-LongBioBench]] — 可控 vs 自然的光谱两端；WildTrace 更贴近真实分析场景
- [[2025-100-LongBench]] — 长度可控设计可迁移到 WildTrace 类评测
- [[长距离依赖 (Long-range Dependency)]] — WildTrace 证据轨迹本质是长距离依赖关系

---

# 〔2026-09-07 精读补料：三问确认 + 全文细节〕（来源=arXiv HTML v2 全文）

> 用途：为碰撞审计"LC-EVAL-01 wedge（自然长文档 × IDK/可答性评测）"提供**一手全文依据**。以下每点均回指全文原文，不凭记忆。

## 问题① 协议是否含 length-controllable（长度可控）生成？

**答：不含。WildTrace 的长度设计只是"自然文档分层"，不是"长度可控生成"。**
- 原文（§2.3）："Context length is stratified for balance and analysis, not treated as the sole definition of difficulty. We use half-octave full-document tiers: L0–L6 are the powered release tiers … while L7 contains only three ≫1M-token stress probes."（L0–L6 为主力发布层，L7 仅 3 个 >1M token 压力探针）
- 全文没有任何"生成/改写文档到指定长度"的管道描述——**长度来自源文档自然分布，管道只做分层统计**。
- 附录 Table 4（层级边界与条数）：L0 ≤128K(90) / L1 128K–181K(59) / L2 181K–256K(61) / L3 256K–362K(58) / L4 362K–512K(59) / L5 512K–724K(58) / L6 724K–1M(93) / L7 ≫1M(3)。
- ⚠️ **对 LC-EVAL-01 的重要提示**：WildTrace 最小层即 ≤128K（L0，90 条），**完全没覆盖 8K–64K 这一"典型中等长文档"区间**；LC-EVAL-01 计划的 8K/16K/32K/64K 半八度长度档落在 WildTrace 与现有真实任务基准都没系统覆盖的较短视频带（比 WildTrace 短、比 LongBench v2 的 8k–2M 中短端更聚焦），且 LC-EVAL-01 若沿用 100-LongBench 的"同任务多长度"思想属长度可控协议——与 WildTrace"只分层不控制"不同。差异化叙述可写：WildTrace 证明了"自然证据轨迹"在最真实超长档的可行性，却把可答性当清洗门、也不做 128K 以下可控不可答构造。

## 问题② answerability 是"清洗门"还是"评测维度"？

**答：是清洗门（validity gate / 发布前过滤），不是评测维度。**
- 原文（§2.5）：把验证组织成四个家族、内部编号 D1–D9（详见附录 A.5）：
  ① *Source grounding*（答案关键事实/保留线索须有源支撑）；
  ② *Multi-hop necessity and shortcut resistance*（子集/局部/分散/leave-one-out 检查，拒绝"单线索即唯一答案"的题）；
  ③ *Contamination resistance*（探测能否凭公开知识/记忆摘要回答）；
  ④ **Answerability and rubric fidelity**——"verifies that strong readers can answer when the hidden evidence windows are supplied and that the rubric scores the answer core rather than decorative details."（即：隐藏证据补足时强读者应能作答——这是"此题确实可答"的**发布前保证**，而不是去测模型会不会正确拒答。）
- 无文档探测拒绝 38% 验证池；leave-one-out/单线索审计再拒一批；最终 3,506 候选 → 481 锁定任务（13.7% 存活率）。
- **换言之**：发布集里每一题在原理上都"有答案且可答"——不存在设计意义上的"不可答题"，因此模型"该拒才拒"根本无从得分。

## 问题③ 它测了什么、没测什么（LC-EVAL-01 差异化一手依据）

**测了什么**：
1. **七种源内证据几何**（Forward/Intersections/Comparisons/Temporal/Causal fan-in/Abductive/Counterfactual）作为能力剖面；
2. 自然长度分层 L0–L7 下的**全文档推理**（模型只见全文+公开问题，证据窗口隐藏）；最强 Gemini-3.1-Pro 75.3%（95% CI [72.7,77.7]，距满分 24.7 分鸿沟）；
3. 18 个前沿系统（Gemini-3.1-Pro/Claude Opus 4.8/GPT-5.5/GLM-5.2/Qwen3.7-Max…MiniMax-M2.7 28.9%）；
4. 几何难度梯度：intersection 70%、comparative 61%、counterfactual 49%、forward/causal/temporal/abductive 中间带约 53–54%（21 分极差 → 证据几何是核心诊断维度）；
5. 失败模式：**"找到实体但丢约束/丢关系"**（local plausible answers but failing the evidence relation）——命名对实体却丢消歧约束、捡回单段故事却漏关键比较等。

**没测什么（LC-EVAL-01 可用的"没做清单"）**：
- ❌ **没有把拒答/abstention/IDK/unanswerable 作为评分维度**——全文（正文+摘要+方法+结果+讨论+局限）从未出现这些词的评测用法（WebFetch 逐词检查=0 命中）；唯一"不得分"是上下文窗口超限（L6 ~950K 超 MiniMax 窗口，item 无 route credit）——那是**被动工程限制**，不是模型主动拒答，也不作为分析维度；
- ❌ 不可答题在发布前被过滤（见问题②），因此没有"不可答组正确拒答率/选择性作答/校准"这类分数轴；
- ❌ 长度只分层不控制（见问题①），无同题多长度受控协议；
- ❌ 显式局限：不做多几何组合任务、不做检索增强/迭代/harness 系统、域仅技术事故报告+文学叙事（法律/医疗/科学/代码/企业域未覆盖）、语言以英文为主+少量中文文学。

**→ 结论（写 LC-EVAL-01 related work 时直接可用）**：WildTrace 是最彻底的自然证据评测，但它在"可答性"上的全部处理 = **发布前清洗门**（D 族）+ **超窗不计分**，从未把"该拒才拒、答则有据"变成被测维度；这正是 LC-EVAL-01 的 wedge。且其长度设计从 ≤128K 起，LC-EVAL-01 的 8K–64K 可控不可答对偶在长度带与协议性质上均与其错开。
