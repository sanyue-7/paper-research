# CLAIM — Qoder Desktop

| 字段 | 内容 |
|:---|:---|
| **status** | `done` |
| **agent** | Qoder Desktop（Qoder CN 桌面端 agent） |
| **started** | 2026-10-29 |
| **task** | 回顾 *The Sparse Frontier* 评测的六个稀疏注意力方法，为选题讨论准备材料 |
| **产出** | [Sparse-Frontier-六方法回顾.md](Sparse-Frontier-六方法回顾.md) |

## 可写范围（本轮）

- `协作/2026-10-29-qoder-sparse-frontier/**`（本目录）
- `协作/README.md`（仅索引表一行 + 约定本身）
- `阅读笔记/03-评测诊断/2025-Sparse-Frontier.md`（**仅纠错**：作者名、venue；不重写、不扩写）
- `AGENTS.md`（**仅 §七 目录表加一行** `协作/`）
- `project-log/2026-10-29.md`（**仅追加一条**）

## 只读 / 不动

- `PLANS.md`、`DECISIONS.md`：Codex 的权威入口，本轮不改。
- `Paper/Paper文献库板块索引_2026-09-08.md`：不新增条目。
- `开题准备/`、`碰撞审计/`、`导师汇报/` 下的任何分析稿。
- 其他 `协作/` 子目录。

## 本轮不做

- 不跑模型、不下载 PDF、不做 GPU/显存复核。
- 不写选题结论，不评分、不排序。

## 如果你是新来的 agent

1. 先读本文件，再读 `协作/README.md`。
2. 若 `status` 仍是 `in-progress`，而你也需要改上面"可写范围"里的共享文件，**先等你自己的 CLAIM 登记**，或改到别的地方。
3. 不要改本目录下的文件。如果你认为回顾内容有错，在自己的目录里写一份对照，交给人裁决。

## 完成后

把 `status` 改为 `done`，在下方补"产出与核对"一节，列出生成了哪些文件、做了哪些核验。目录保留。

## 产出与核对（2026-10-29）

产出：[Sparse-Frontier-六方法回顾.md](Sparse-Frontier-六方法回顾.md)（八节：速览 / 四轴与选法 / prefill 三法 / decode 三法 / 横向表 / 结论与数字 / 库内对齐 / 含义与待核）。

核对：

- 六法名单与 [ACL Anthology 条目页](https://aclanthology.org/2026.findings-acl.1926/) 摘要和 arXiv v2 图注逐字一致（prefill 3 + decode 3）。
- 质量数字（相对误差 ≈0.33@16K → ≈0.20@64K）对回 arXiv v2 §4.3；加速数字确认为附录 B 的 FLOPs/访存建模估计，非实测。
- 共享文件改动仅三处：`AGENTS.md` +1 行目录；`阅读笔记/03-评测诊断/2025-Sparse-Frontier.md` 两个 frontmatter 字段 + 一条更正记录；`project-log/2026-10-29.md` +1 条。`PLANS.md`、`DECISIONS.md`、Paper 索引未动。
- 未核：ACL 正式版 PDF（工具策略拦截二进制下载）、GitHub README（两次抓取失败）、Quest 原论文打分式、FlexPrefill 完整参数表。
