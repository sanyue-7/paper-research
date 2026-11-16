---
title: "MOC：注意力优化"
type: "MOC"
parent: "[[_总览-长上下文对齐研究]]"
created: 2026-08-02
---

# MOC：注意力优化

> 让 LLM 在长上下文中"知道该看哪里"——同时降低计算开销。

---

## 一句话定位

这 5 篇论文都在解决同一个问题：**全注意力 O(n²) 太贵了，但如何聪明地"少看"而不漏掉关键信息？**

---

## 核心对比矩阵

| 维度 | MoBA | Twilight | SparkTransformer | MoICE | REFORM |
|:---|:---|:---|:---|:---|:---|
| **核心思想** | MoE 化块注意力 | Top-p 自适应稀疏 | FFN+注意力双稀疏 | RoPE 角度专家 | 三阶段压缩 |
| **解决什么问题** | 减少计算量 | 动态确定看多少 | 同时加速 FFN 和注意力 | 提高"看"的质量 | 压缩信息 |
| **稀疏粒度** | 块级 | Token级（自适应） | 神经元+Token级 | 注意力头级 | — |
| **训练成本** | 两阶段混合 | 无需训练 | 从头预训练 | 仅训路由器 8min | 待确认 |
| **生产验证** | ✅ Kimi | ❌ | ❌ | ❌ | ❌ |
| **加速/收益** | 显著 | 1.4x | 1.4x(CPU 1.79x) | 内存为 AB 的 1/3 | 待确认 |

---

## 关键关系图

```mermaid
flowchart TD
    subgraph 计算效率线["降低计算量"]
        MoBA --> Twilight
        Twilight -->|"升级：Top-p替代Top-k"| MoBA
        SparkTransformer -->|"对比：更细粒度但成本更高"| MoBA
    end

    subgraph 感知质量线["提高注意力质量"]
        MoICE -->|"互补：一个减少计算，一个提高感知"| MoBA
    end

    subgraph 待理解["待深入"]
        REFORM
    end
```

---

## 关键洞察

### 三条技术路线的本质差异

| 路线 | 代表 | 本质 | 优势 | 代价 |
|:---|:---|:---|:---|:---|
| **块选择** | MoBA | 粗粒度跳读 | 简单、已落地 | 可能漏关键 token |
| **自适应预算** | Twilight | 动态决定看多少 | 灵活、无需训练 | Top-p 阈值需调参 |
| **神经元级稀疏** | SparkTransformer | 最细粒度跳读 | 双加速 | 需从头训练 |
| **角度感知** | MoICE | 更好利用位置信息 | 极低成本 | 挖掘已有能力上限 |

### 可行组合方向

- **MoBA + MoICE**：块选择决定"看哪些块"→ 块内用动态 RoPE 角度提高感知质量
- **MoBA + Twilight**：MoBA 粗选块 → Twilight 在选中块内自适应确定预算
- **SparkTransformer + MoICE**：Spark 的稀疏框架 + MoICE 的轻量路由器

---

## 开放问题

- [ ] Top-k（MoBA）vs Top-p（Twilight）在哪些场景下各有优势？
- [ ] MoBA + MoICE 组合能否 1+1 > 2？
- [ ] REFORM 的压缩与稀疏注意力是否重叠？能否统一？
- [ ] 稀疏注意力在 LongICLBench 174 类任务上的表现如何？（目前均只在 LongBench/RULER 上评估）

---

## 涉及论文

- [[2025-MoBA]] — MoE 化块注意力，Kimi 部署
- [[2025-Twilight]] — Top-p 自适应稀疏
- [[2025-SparkTransformer]] — FFN+注意力双稀疏
- [[2024-MOICE]] — RoPE 角度专家
- [[2025-REFORM]] — 三阶段压缩（待深读）

## Proposal V2.1 近邻补读（2026-11-03）

以下论文用于补足“多页页面选择”和“视觉 token 稀疏”的直接近邻比较，不表示研究方向已通过新颖性审计：

- [[2026-Attention-as-Selector-CAPS]] — 用 VLM 跨模态注意力做页面检索；改变送入 QA 的页面集合。
- [[2026-Doc-Vstar]] — 主动检索与取页，逐步聚合多页证据；属于 agentic 文档 QA。
- [[2025-SparseVILA]] — 解耦预填充 token 压缩与解码 KV 选择，评估多轮与长视频场景。
- [[2025-ZipVL]] — 按层动态分配视觉 token 稀疏率，同时减少 prefill attention 与保留的 KV。
- [[2025-NVILA]] — 通过 scale-then-compress 改变 VLM 视觉 token 表示和整体模型效率。
