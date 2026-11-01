# 协作/ — Agent 工作区声明

> 本目录只解决一个问题：**多个 agent 同时改这个仓库时，谁在改什么。**
> 它不承载研究结论。研究事实仍以 `Paper/Paper文献库板块索引_2026-09-08.md`、`PLANS.md`、`DECISIONS.md` 为准。

## 约定

1. **一个工作会话一个目录**，命名 `<YYYY-MM-DD>-<agent>-<主题>/`。
2. 目录内必须有 `CLAIM.md`，写明 `status`、`started`、任务、可写范围、预期产出。
3. `status` 三态：`in-progress` / `done` / `abandoned`。
4. **只改自己的目录。** 不改别人的协作目录，即使内容有错——先在自己的 CLAIM.md 记一条，交给人来裁决。
5. 要改共享文件（`PLANS.md`、`DECISIONS.md`、`AGENTS.md`、`Paper/` 索引、`project-log/`）前，先在自家 `CLAIM.md` 登记"改哪个文件、为什么、改哪一段"。
6. 完成时把 `status` 改为 `done`，列出产出；**不删除目录**，留作追溯。
7. 出现冲突（同一文件被两个 CLAIM 声明可写）时，后到者停手，把冲突写进自己的 CLAIM.md，等人裁决。

## 索引

| 日期 | Agent | 主题 | 状态 | 入口 |
|:---|:---|:---|:---|:---|
| 2026-10-29 | Qoder Desktop | Sparse Frontier 六方法回顾 | done | [CLAIM](2026-10-29-qoder-sparse-frontier/CLAIM.md) |

_新增一行即登记。不做按日归档，不建二级索引。_
