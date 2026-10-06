# 检索执行日志（Phase 1，2026-09-06）

- 检索纪律：每条记录 日期|源|检索式|过滤|命中数|初筛入|初筛理由；T1 优先；T3 结果永不单独作证据；阴性声明回指本日志。
- 本阶段源可用性说明：本轮环境无 academic-search MCP（search_papers 等不可用），执行走 WebSearch/WebFetch 直连主源（arXiv abs 页、ACL Anthology/DOI、会议官网）+ 聚合站只作线索。周 2 深扫将改走 arXiv/DBLP/Anthology API + Semantic Scholar citations。

---

## A. 微任务 0 记录

| 日期 | 源 | 检索式/页面 | 用途 | 结果 | 核验 |
|---|---|---|---|---|---|
| 2026-09-06 | WebSearch | ACL 2027 CFP + ARR Jan 2027 cycle | DDL | ACL2027=2027-08-17~22 京都；官方 CFP TBD；ARR Jan 2027 cycle | ✅多源一致（官网 CFP 未出） |
| 2026-09-06 | WebSearch | IJCAI 2027 / SIGIR 2027 / ICML 2027 CFP | DDL | 均 TBA；聚合站估计 2027-01 中下旬 | ⚠️估计值 |
| 2026-09-06 | WebSearch+WebFetch(2026.emnlp.org) | EMNLP 2026 录用名单 | Q2 | ✅ 已公布（Notification 2026-08-20；main_papers 页在线） | ✅ |
| 2026-09-06 | WebSearch+WebFetch(neurips.cc) | NeurIPS 2026 决策日期 | Q2 | 决策 2026-09-24（晚于 T0）；在审 | ✅ |
| 2026-09-06 | WebSearch+WebFetch(github acl-org/aclrollingreview dates.md) | ARR 2027 cycle 日期 | Q2 | ACL2027 Final ARR submission = January 2027；commitment TBD | ✅主源 |
| 2026-09-06 | WebSearch | ICLR 2027 日期 | Q2 | Abstract 2026-09-18 / full 2026-09-25（T0+19 天） | ✅聚合站多源一致 |

## B. 试跑检索式（每点 ≥1 组）+ 命中

### C1 组（构念词：long-context × citation/attribution/refusal/IDK/factuality × benchmark）
| 日期 | 源 | 检索式要点 | 过滤 | 命中 | 初筛入 | 理由 |
|---|---|---|---|---|---|---|
| 2026-09-06 | WebSearch(multi) | long-context benchmark citation grounded attribution + refusal/abstention/unanswerable + hallucination faithfulness | 需评测定位 | ~10 显著 | LongCite/LongBench-Cite、L-CiteEval、FACTS、HELMET 线索、LongBioBench | 逐条进 C1 种子；多数为自然语料引用或合成域 IDK |
| 阴性/走偏日志 | WebSearch | 检索返回大量 RAG(短块检索)与 safety/jailbreak 拒答 | 排除 | — | — | 与任务书反向排除一致：RAG、安全拒答非信息拒答 → 不进池 |

### C2 组（构念词：synthetic/procedural × controllable difficulty/length × calibration/discriminative/saturation × benchmark）
| 日期 | 源 | 检索式要点 | 过滤 | 命中 | 初筛入 | 理由 |
|---|---|---|---|---|---|---|
| 2026-09-06 | WebSearch(multi) | synthetic long-context eval controllable length difficulty calibration discriminative saturation model ranking | 需"难度标定/区分度"显式 | 6 显著 | RULER、SYNC(2025.emnlp-main.1707)、LongReason、LongBioBench、NoLiMa、S3Eval/NeedleBench(参考) | C2 生态拥挤；未见"实例级难度标定+区分度统计"独立成篇 |
| 阴性/走偏日志 | WebSearch | 大量返回 needle/NIAH 单点复读、训练用合成数据、只报长度-准确率曲线 | 排除 | — | — | 支持 C2 仍需向方法论层偏移的判断 |

### C3 组（构念词：naturalistic long-document × evidence tracing/chain/multi-hop × benchmark）
| 日期 | 源 | 检索式要点 | 过滤 | 命中 | 初筛入 | 理由 |
|---|---|---|---|---|---|---|
| 2026-09-06 | WebSearch(multi)+**WebFetch(arxiv.org/abs/2607.09328)** | natural evidence trail long-context reasoning benchmark; dispersed evidence | 排除纯 needle/模板 | 4 显著 | **WildTrace(2607.09328)**、**NovelHopQA(2506.02000)**、HELMET/∞Bench/LongBenchv2 参考 | 两者经 arXiv 主源核验(T1)；WildTrace 与 C3 定位高度重合 |
| 阴性/走偏日志 | WebSearch | 大量命中 hotpotqa 短上下文多跳、检索排序任务(IR 域) | 排除 | — | — | 短上下文多跳与检索排名按任务书归 SIGIR/参考，不进 C3 池 |

### C4 watch 组（构念词：adaptive/dynamic compute × long-context × budget）
| 日期 | 源 | 检索式要点 | 过滤 | 命中 | 初筛入 | 理由 |
|---|---|---|---|---|---|---|
| 2026-09-06 | WebSearch(multi) | adaptive/dynamic compute budget early exit confidence long-context | 只记 2025-T0 重磅 | ~8 | 方法侧：CAR/DEER/FlashThink/CGR/CAT/AlphaOne、综述 2507.09662；CALM(2022 旧作) | 动态预算活跃于数学/推理模型；**未见长上下文×动态预算评测基准新作 → 阶段阴性登记** |

## C. 主源核验记录（本阶段完成）
| ID | 主源 | 结果 |
|---|---|---|
| 2025.findings-acl.264 (LongCite/LongBench-Cite) | aclanthology.org | ✅ 标题/作者/卷/页/DOI 一致（Findings ACL 2025, 5098-5122, 10.18653/v1/2025.findings-acl.264） |
| 2025.emnlp-main.1707 (SYNC) | DOI/aclanthology | ✅ EMNLP 2025 main, 33627-33648, DOI 10.18653/v1/2025.emnlp-main.1707 |
| arXiv 2410.02694 (HELMET) | arXiv/ICLR header | ✅ ICLR 2025（PDF 页眉标注），v3 2025-03-06 |
| arXiv 2502.05167 (NoLiMa) | arXiv + ICML header | ✅ ICML 2025（PMLR 267）；标题拼写 NoLiMa/NOLIMA 混用→记 ⚠️ 供 ref-verifier 处理 |
| arXiv 2607.09328 (WildTrace) | arxiv.org/abs | ✅ v1 2026-07-10, v2 2026-07-23; 10 作者；cs.CL/AI |
| arXiv 2506.02000 (NovelHopQA) | arxiv.org/abs | ✅ v1 2025-05-20, v2 2025-06-23; 5 作者; cs.CL |
| arXiv 2506.02921 (LongBioBench) | ADS arXiv | ✅ NeurIPS 2025 D&B Spotlight；2025-06 |
| arXiv 2501.15089 (LongReason)、2409.12640(Michelangelo)、2406.16264(1K pairs)、2407.00402(Is It Really…) | 聚合/搜索 | ⚠️ 主源待回（周 2） |

## D. 环境/来源局限记录（诚实声明）
1. 无 academic-search MCP → 周 2 需换 arXiv/DBLP/Anthology API 直查；本阶段命中多经 WebSearch+聚合页，凡仅聚合站见的一律 ⚠️，不以之单独主张空白。
2. 未来窗（2025H2-2026）个别条目（如 WildTrace、NovelHopQA、L-CiteEval、CAT、CGR）出现于本环境检索结果，已尽量回 arXiv 主源核验；尚未回主源的（L-CiteEval、CAT、CGR、FACTS、LOFT 精确 ID）列入周 2 必核。
3. "近 2 年未见 X"型否定句目前仅能指回 C4 阶段阴性日志（B 组 C4 行）与覆盖矩阵初稿，**不视为终判**；最终空白声明须在周 2-3 全源深扫+阴性日志完备后才可下。

## E2. 周2 记录（2026-09-06 续）

| 日期 | 源 | 检索/页面 | 结果 |
|---|---|---|---|
| 2026-09-06 | arXiv API(export.arxiv.org) | WildTrace 2607.09328 复核 | ✅ v1 2026-07-10/v2 07-23，10 作者，cs.CL/AI，无 venue 声明 |
| 2026-09-06 | Semantic Scholar | WildTrace 记录 | 无 venue、0 引用；与 OpenAlex 一致（数据滞后） |
| 2026-09-06 | OpenReview api2 | 搜 "WildTrace" / "evidence trails long-context" | 0 命中→截至 T0 无公开 OpenReview 记录（NeurIPS2026 基本排除：主赛道全文截止约 2026-05<v1；ICLR2027 截止 9/25 尚不可判） |
| 2026-09-06 | arXiv HTML(v2) | WildTrace 全文协议精读 | 见 deep card：长度自然分层 L0-L7（非可控生成）；证据链隐藏仅内部使用；无逐实例难度标定；answerability=D门清洗非评测维度；全文无 abstention/refusal/unanswerable |
| 2026-09-06 | OpenAlex | LongBench-Cite(W4412888613) citing | 10 条可见；无 2025H2-26 长上下文×IDK 基准 |
| 2026-09-06 | OpenAlex | LongBench v2 / RULER / SYNC / NovelHopQA 记录 | 版本分裂+计数滞后（LBv2=2、RULER=13、SYNC=0、NovelHopQA=0）→ citing 追踪不可靠，记局限 |
| 2026-09-06 | arXiv API(cs.CL) | long-context + (IDK/abstention/unanswerable/refusal) 近新 | 命中 2602.08874、2601.02023、2504.05607、2512.02445(安全拒答排除) 等 → 见种子增补 B |
| 2026-09-06 | WebSearch | IRT/ELO/难度标定 LLM 评测 先例 | ICML2025 Truong et al.(IRT 摊销评测)、am-ELO；AAAI2026 PSN-IRT；ICLR2026 可靠性系列 → C2 先例非近零 |
| 2026-09-06 | arXiv/主源 | L-CiteEval、FACTS 主源核验 | L-CiteEval=arXiv 2410.02115(2024-10, arXiv-only)；FACTS=arXiv 2501.03200(2025-01) |
| 2026-09-06 | 2026.emnlp.org | EMNLP2026 主会+Findings 关键词过滤 | PARTIAL（主会前~270/Findings 前~970）；无长上下文×IDK 评测标题；见种子增补 D |

### 周2 阴性/存疑记录（引向"仍空白"时必须引用）
1. EMNLP2026 已扫前缀（非全表）未见长上下文×IDK 评测标题 — **PARTIAL，不能作全表空白声明**（Anthology 未收录，待复查）。
2. WildTrace 全文词表：abstention/refusal/unanswerable 未出现；answerability 仅作 D1-D9 清洗门 — 支持"最相关近邻不覆盖 IDK 评测维度"（可作 LC-EVAL-01 wedge 证据）。
3. OpenAlex/S2 citing 因数据滞后对 2024-25 会议作不可靠 — 全量 citing 追踪降级，改语义近邻 arXiv 滚动。
4. arXiv 滚动（2602.08874、2601.02023）为 2026 年 C1 最危险语义近邻，**尚未精读，不能下任何 C1 空白结论**（周3 精读项，最高优先之一）。

## E3. 周3 记录（2026-09-06 续）

### 数据完整性告警（重要）
| 事项 | 发现 | 处置 |
|---|---|---|
| EMNLP2026 accepted 名单页(2026.emnlp.org/program/main_papers/)内容污染 | "Unstructured Evidence Attribution for Long Context QFS" 实为 **2025.emnlp-main.95(EMNLP 2025, DOI 10.18653/v1/2025.emnlp-main.95)**；页面其余命中（Long CoT 系列/ViLBench/Firewall Routing 等）同样与 EMNLP2025 卷特征一致 → 该页面内容在本环境不可信（疑似串期/陈旧索引） | 撤回 E2 中全部"EMNLP2026 命中与阴性"；EMNLP2026 官方名单不可靠且 Anthology 卷 404 → **EMNLP2026 扫描标记"不可用/待 Anthology 权威复核"，不留任何无 ID EMNLP2026 命中**（T1/T4/T5） |

### 反向补搜（C1/LC-EVAL-01）
| 日期 | 源 | 检索 | 结果 |
|---|---|---|---|
| 2026-09-06 | arXiv/WebSearch | long-context calibration abstention selective prediction | 命中方法侧：**CURE**(2604.12046,2026-04,Liu&Wang: claim级校准+选择性弃答, 长-form 生成输出侧)、**CAG "Only Say What You Know"**(2605.01749,2026-05,PKU+MSRA)、**SALT**(2607.03870,2026-07,Technion/Nvidia: 长-form 生成不确定性评测,6合成任务确定真值)、TMLR 2026 selective prediction(short-form) → 全部为**输出侧长文生成/短问答选择性预测方法**，非"长文档输入阅读×可答性/IDK 评测基准" → 与 LC-EVAL-01 不直接撞车，作 related work 方法邻域(L3/L4 参考)，且反衬 LC-EVAL-01"把 answerability 变可测维度"的空位 |
| 2026-09-06 | WebSearch | RAG refusal unanswerable long document | 未发现新"RAG×长文档×拒答/不可答"评测基准（2025H2-26）；仅早前记的 LNCS 2026 "Investigating RAG Systems on Unanswerable…Multi-hop"（RAG 路线，按任务书归排除/参考）→ RAG+拒答冒头风险低，记录阴性（语义层面，待 2 周复查） |

### E3.1 第三方确认（2026-09-06，查知微亲自抽查后裁决）
- 查知微独立抽查确认 EMNLP2026 官方 accepted 页污染：页面含 **2025.emnlp-main.95（Unstructured Evidence Attribution…，EMNLP2025）** 等旧文、且页面无版本/卷年元数据可佐证 2026 → 第三方确认本环境该页不可用作 EMNLP2026 证据。处置采纳：EMNLP2026 一律以 Anthology 为准；Anthology 卷现 404，复核转"周4 触发项 + 11-12 月 watch"双轨；周4 v1 §2 不确定性段写入"EMNLP2026 证据缺位不构成阻塞、残余不确定性有界且只触发定位微调"，防误读。
