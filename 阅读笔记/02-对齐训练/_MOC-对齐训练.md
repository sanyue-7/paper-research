---
title: "MOC：对齐训练"
type: "MOC"
parent: "[[_总览-长上下文对齐研究]]"
created: 2026-08-02
---

# MOC：对齐训练

> 让 LLM 在长上下文中"知道该学什么"——数据、训练策略与自演化。

---

## 一句话定位

这 4 篇论文覆盖了一条完整的演进链：**如何从无到有构建长上下文对齐能力。**

---

## 演进链

```mermaid
flowchart LR
    A["Effective-LC-Scaling<br/>2023·Meta<br/>RoPE ABF + 400B 持续预训练<br/>🏗️ 奠基：让模型能'看长'"] 
    
    B["LongAlign<br/>2024·清华<br/>数据构建 + Packing训练 + 评测<br/>📐 系统化：如何高效训练"]
    
    C["GATEAU<br/>2025·清华<br/>同源模型筛选10%最优数据<br/>🔍 精细化：不是所有数据都有用"]
    
    D["LongPo<br/>2025·NUS+阿里<br/>短→长自演化，不要外部数据<br/>🚀 范式跃迁：数据也可以不要"]

    A --> B
    B --> C
    B --> D
    C -.->|"互补：GATEAU 选最好的数据，LongPo 不依赖数据"| D
    
    style A fill:#f5f5f5
    style B fill:#c8e6c9
    style C fill:#bbdefb
    style D fill:#ffccbc
```

---

## 核心对比

| 维度 | Effective-LC-Scaling | LongAlign | GATEAU | LongPo |
|:---|:---|:---|:---|:---|
| **年份** | 2023 | 2024 | 2025 | 2025 |
| **核心贡献** | RoPE ABF 扩展上下文 | 系统化训练配方 | 数据筛选 | 自演化 |
| **数据需求** | 400B tokens 持续预训练 | 10k Self-Instruct 长数据 | 全量数据中选10% | **零外部长数据** |
| **训练成本** | 高（400B 持续预训练） | 中（SFT） | 低（仅需两个同源模型打分） | 中（迭代 DPO） |
| **关键创新** | base frequency 1万→50万 | Packing+Loss Weighting | HMG + CAM 双维度筛选 | 短→长偏好约束 |
| **扩展上限** | 32K | 64K | 依赖基座模型 | 128K→256K→512K 迭代 |
| **短任务影响** | 提升！ | 无损害 | 无损害 | **完全无损** |
| **最让我震撼的** | 数据质量>长度 | Loss Weighting 提升10% | 10%数据超越全量 | 7B 超 GPT-4-128K |

---

## 关键洞察

### 三条演进趋势

1. **数据效率越来越高**：400B → 10k → 10%全量 → 零外部数据
2. **训练越来越"聪明"**：蛮力预训练 → 系统化配方 → 选最优数据 → 自演化
3. **从"扩展上下文"到"长上下文对齐"的范式转变**

### 相互补充关系

| 组合 | 为什么互补 |
|:---|:---|
| **LongAlign + GATEAU** | LongAlign 生成数据 → GATEAU 筛选最优质的 10% |
| **GATEAU + LongPo** | GATEAU 选最优数据做种子 → LongPo 自演化扩展 |
| **LongAlign 配方 + MoICE 架构** | LongAlign 训练策略 + MoICE 提升上下文感知 |

---

## 开放问题

- [ ] LongPo 自演化的上限在哪里？是否迭代足够多轮就能无限扩展？
- [ ] GATEAU 的数据筛选标准（长距离依赖）是否与 LongPo 的自演化兼容？
- [ ] 数据筛选（GATEAU）和自演化（LongPo）能否组合？先用 GATEAU 选种子数据，再用 LongPo 扩展？

---

## 涉及论文

- [[2023-Effective-Long-Context-Scaling]] — 奠基：RoPE ABF + 持续预训练
- [[2024-LongAlign]] — 系统化：数据构建 + 训练配方 + 评测基准
- [[2025-GATEAU]] — 精细化：用同源模型筛选最优 10% 数据
- [[2025-LongPo]] — 范式跃迁：短→长自演化，零外部数据
