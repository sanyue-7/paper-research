---
title: "REFORM: Compress, Gather, and Recompute — REFORMing Long-Context Processing in Transformers"
author: "Woomin Song, Sai Muralidhar Jayanthi, Srikanth Ronanki, Kanthashree Mysore Sathyendra, Jinwoo Shin, Aram Galstyan, Shubham Katiyar, Sravan Babu Bodapati (KAIST, Amazon AGI)"
year: 2025
journal: "NeurIPS 2025"
tags: [方法/推理效率, 任务/长上下文, 技术/KV-Cache压缩, 技术/稀疏注意力]
keywords: ["REFORM", "KV-Cache压缩", "分块前向", "按需重计算", "长上下文推理", "早期退出", "跨层上下文嵌入"]
pdf_link: "[[REFORM Long-Context Processing.pdf]]"
related: ["[[2025-MoBA]]", "[[2025-SparkTransformer]]", "[[_MOC-注意力优化]]", "[[_总览-长上下文对齐研究]]"]
status: "已完成"
---

## 摘要（一句话）

**压缩-收集-重计算三段式管线：先增量处理续存压缩 KV 缓存 + 构建跨层嵌入保证不遗忘，再用相似度搜索精确召回关键 Token 重算完整注意力，在 1M 上下文长度上比基线提升 52%。**

## 背景与问题

处理超长上下文的推理面临两种方法的两难困境：

| 方法类别 | 代表 | 优势 | 致命缺陷 |
|:---|:---|:---|:---|
| **循环压缩** | H2O, StreamingLLM | 内存 O(1)，效率高 | 信息遗忘——压缩/驱逐时丢失关键信息 |
| **随机访问** | InfLLM | 灵活，可重注意任意段落 | 需保存完整 KV 缓存，内存 O(L)，长上下文时不可承受 |

REFORM 的目标：结合循环方法的效率 + 随机访问方法的精度。

## 核心方法

REFORM 的三阶段设计对应其名字的三个字母：

### Phase 1: Compress（循环分块前向）

1. 将输入切分成固定大小 chunk，逐块前向
2. 每块基于之前的 KV 缓存计算注意力
3. 从**选定的层和头**中提取 QKV 状态，构建**跨层上下文嵌入**（用保留在嵌入中的高检索能力头替代遗忘）
4. 通过 H2O 的 token 驱逐策略压缩 KV 缓存
5. **早期退出**：跳过用于嵌入收集之外的上层，节省计算

> 关键设计：选择哪些层/头来构建上下文嵌入？通过离线分析——在 pattern matching 和 multi-hop QA 两个合成任务上分别找检索性能最好的 2 个 QKV 头（共 4 个），且从深度 <70% 的层中选以配合早期退出。

### Phase 2: Gather（按需收集）

1. 用 query 嵌入（输入的最后一部分）与跨层上下文嵌入做**余弦相似度搜索**
2. 收集被判定为重要的输入 Token（默认 8k tokens 预算）
3. 混合稀疏检索（BM25）+ 稠密检索（cosine similarity），类似 hybrid retriever 的设计

### Phase 3: Recompute（按需重计算）

1. 用收集到的关键 Token 重算完整 KV 缓存
2. 后续生成基于这个精炼的缓存

> 重计算开销极小：在 256k 输入时仅占总 prefill 时间的 1.52%。

## 结论与思考

**论文结论**：

| Benchmark | 1M 上下文 | 相比基线提升 |
|:---|:---:|:---:|
| RULER | REFORM > H2O | +52% |
| BABILong | REFORM > InfiniPot | +34% |
| ∞-Bench, RepoEval, MM-NIAH | 一致优于基线 | — |
| 推理时间（256k） | 30% faster | — |
| 峰值内存 | 5% less | — |

**好在哪里**：
- ✅ 问题定义精准：准确指出了"循环压缩会遗忘"和"随机访问内存爆炸"的核心矛盾
- ✅ 三阶段每个环节都有独立的技术依据：H2O 压缩、LayerSkip 早期退出、ShadowKV 余弦相似度、BM25+Dense 混合检索——组合效果 1+1+1>3
- ✅ 离线头选择的设计巧妙：用合成任务（pattern matching + multi-hop QA）一次性选出最优嵌入头，推理时零额外开销

**我的思考**：
- ❓ REFORM 与其他方法的本质差异：MoBA/Twilight/SparkTransformer 是在**注意力计算内部**做稀疏，REFORM 是在**输入处理流程**层面做压缩-检索-重计算。前者是"算少一点"，后者是"先粗算再精算"——这是两条不同的哲学路线
- ❓ 跨层上下文嵌入的思想是否可推广？RopeToNope 发现不同层有不同的注意力模式（NoPE 检索 / RoPE 局部），REFORM 则更进一步——人工选出检索能力最强的特定头/层来当"记忆索引"。两者的交集是：并非所有层/头都擅长检索
- ❓ 局限性：(1) 离线头选择依赖合成任务，是否在所有真实任务上泛化良好？(2) 8k token 的 gather 预算是另一个"固定 k"问题——是否也能受益于 Twilight 式的动态 Top-p？
- 💡 REFORM 的"压缩-收集-重计算"管线可以看作是 RAG 在推理框架内部的实现：不是去外部检索库找信息，而是在模型自身的"压缩记忆"中找信息

## 概念链接

- [[KV-Cache 压缩]] — REFORM Phase 1 基于 H2O 做 token 驱逐压缩
- [[早期退出 (Early Exit)]] — Phase 1 跳过上层，节省计算
- [[稀疏注意力]] — REFORM 的 Phase 3 本质上是对少量收集来的 token 做全注意力而非对全量做稀疏
- [[2025-MoBA]] — 对比：MoBA 选块做注意力（算内稀疏），REFORM 收集 token 重算（先粗后精）
- [[2025-Twilight]] — REFORM 的 gather 预算也是固定的（8k），可借鉴 Twilight 的 Top-p 动态化
- [[2025-SparkTransformer]] — 同为效率优化：Spark 在 FFN+注意力内部做稀疏，REFORM 在输入流程层面做优化
