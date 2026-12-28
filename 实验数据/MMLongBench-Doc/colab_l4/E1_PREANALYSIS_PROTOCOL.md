# E1 预分析协议（Pre-Analysis Protocol — Step A 留出评测冻结版）

> **冻结日期**：2026-12-28（对应 `D-040`、`D-045`、`D-047`、`D-048`）。
> **原则**：在触碰任何 Step A 新增留出文档与题目结果之前，锁定模型、数据口径、异常处置、评分器、方法超参数、预算档与统计检验程序；进入留出评测后不得回改。

## 1. 冻结实验底座

| 项 | 冻结取值 | 验证依据 |
| :--- | :--- | :--- |
| 主模型 | `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5` | BF16、未量化、完整 KV cache（`PreallocatedKVCache`）、Dense decode |
| 数据集 | `mayubo2333/MMLongBench-Doc` @ `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384` | 135 份 PDF / 6,529 物理页 / 1,082 题（`D-044`、`D-045`） |
| 软件栈 | Python 3.13、`transformers 5.24.1`（兼容 `cache` 参数名）、`pymupdf`、`sdpa` | Exp 10b 验证 28/28 题 Dense 与 `5.22.1` 逐字零漂移 |
| 硬件约束 | **仅限 Google Colab NVIDIA L4（22.03 GiB）** | 严禁擅自切至 A100/H100/G4；长任务须 4 分钟保活 + 增量下载 + 结束停机 |
| 视觉配置 | `add_vision_id=False`；动态 DPI 帽 `[120, 96, 72]` 使视觉+文本总长 ≤ 36K tokens（单卡 L4 安全上限） | E0.5 第二步（0 误差）与 Exp 6–10b 实测 |

## 2. 数据切分与严格防泄漏（Dev vs. Held-out）

- **开发集（已见，严禁计入留出主表）**：Exp 6–10b 使用过的 **7 份 PDF / 28 题**（`germanwingsdigitalcrisisanalysis-…`, `q1-2023-bilibili-…`, `camry_ebrochure.pdf`, `8dfc21ec…`, `c31e6580…`, `f8d3a162…`, `STEPBACK.pdf`）。所有 `P-question v3` 超参数均已在这 7 份 PDF 上定型，故留出主表必须**完全排除**这 7 份 PDF。
- **Step A 留出集目标规模与分层**：从剩余 **128 份 PDF** 中按固定随机种子（`seed=20261228`）做**文档级分层抽样**，目标：
  - 总计 **120–160 题**（约 30–40 份 PDF；每文档最多抽 4–6 题以降低文档内聚类的有效样本损失），覆盖全部 **7 个 `doc_type`**；
  - 题型分层：多页可答题、单页可答题、`Not answerable` 不可答题（从全库 223 题中单列采样 20–30 题作为独立汇报层，E0.3）；
  - **可准入规则**：仅纳入在 `[120, 96, 72]` DPI 下总 token 数 ≤ 36K 且无损坏页面的 PDF（超限文档记录在排除表，**不截页、不逐题改分辨率**，遵循 `D-039`）。若剩余可用文档中 ≤ 36K（含 72 dpi）不足，则记录实际可准入全集并在报告中公开排除分母。

## 3. 页号异常、PageLabels 与不可答题处置规则（对应 `D-045`）

1. **`PageLabels` 换算（4 道题，`san-francisco-11-contents.pdf`）**：
   - 使用 PDF `/PageLabels` 字典建立 `印刷页码 → 0-indexed 物理页索引` 映射表。
   - **算法选择侧（`P-question v3` / `G-pool` / `Uniform`）**：完全不读取 `evidence_pages`（零 gold 泄漏）。
   - **诊断指标侧（`ev_min` / `SNR`）**：经 `/PageLabels` 换算后再索引 `per_page_cov`；若该文档未准入或映射缺失，则单列标注。
2. **越界/非法页号（5 道题）**：
   - `evidence_pages=[0]`（3 题）、`[115, 116]` 超出 105 页 `PS_2018.01.09_STEM_FINAL.pdf`（1 题）、含 `1418`（1 题）。
   - **主评估（答题精度）**：保留作答并单列标注；**页覆盖诊断（`ev_min` / `SNR`）**：明确排除并写入排除日志，禁止静默截断为第 1 页或末页。
3. **不可答题（223 题，`answer_format=None` 且 `answer="Not answerable"`）**：
   - 与 228 道空 `evidence_pages` 题严格区分；在主表中单列 **UNANS 层** 报告准确率（拒答率/误答率），并与可答题合并报告整体参考分，**不得混为单一指标掩盖拒答退化**。
4. **上游改判的 10 道 “0”gold 计数题**：继续以冻结 commit `d73f0dc…` 为主口径，若抽中则在附录单列注记上游当前版本差异。

## 4. 自动评分器冻结口径（`e0_14_scorer_suite.py`）

- **主评分器：`score_prediction_v2`**（14/14 项 E0.14 确定性测试通过）：
  - `List` 格式统一使用 `ast.literal_eval`（移除 `eval`）；
  - `gold == "Not answerable"` 使用 `is_abstention_v1`（拒答得 1.0，否则 0.0）；
  - 可答题使用 `is_abstention_v2`：仅当预测为纯拒答或以明确拒答收尾时判 0.0；若含转折后的实质性答案子句则交由对应格式评分器打分（修复 `rec=730` Dense 子串误判）。
- **强制双报敏感性口径**：
  1. 同时报告 legacy **`v1`** 分数（保障与 Exp 6–10b 历史数值可比）；
  2. 对 **`Int`** 格式若预测包含“否定单一数值 + 多值列举”（如 `rec=381` Uniform 情形）且 `v2` 与 `v1` 不一致，**必须在审计附录逐条列出**并额外给出“严格末句数字”敏感性核对结果；
  3. 留出评测结束后不得针对任何失败案例修改评分规则。

## 5. 方法与超参数冻结（严禁在留出集调参）

对比四臂（严格同预算 / 同强制集合 `forced-pair set`）：

| 臂 | 冻结定义 |
| :--- | :--- |
| `dense` | 100% 稠密注意力基线（无裁剪） |
| `g_pool` | 全局 Top-K（`select_floor_guarded_mask(..., alpha=0.0)`） |
| `uniform` | 全局按页等比例保底（`select_floor_guarded_mask(..., alpha=1.0)`） |
| `pquest_v3` | `beta=0.60`, `lam_pg=0.35`, `vis_lam=0.50`, `eta=0.50`, `top_m_frac=0.28`, `floor_cov=round(0.30*keep, 4)`, `cap_cov=round(min(0.85, 2.50*keep), 4)`, `temp=1.0`, **`visual_mode="fast_z"`**, `local_cap_frac=0.75` |

> **关键核查**：`14_l4_budget_curve_full28.py` 中 `make_v3_cfg` 默认签名曾写 `visual_mode="plocal"`，但 Exp 10 实际运行 `meta` 中全部为 **`"fast_z"`**。Step A 脚本必须显式传 `visual_mode="fast_z"` 并断言写入 `meta`。

- **预算档**：
  - 主预算：**`keep = 0.20`**（约 79.5% 稀疏度）与 **`keep = 0.30`**（约 69.5% 稀疏度）；
  - 次预算：**`keep = 0.10`**（仅在 L4 预算充足或子集上补充）。
- **诱导配对与稀疏度核验**：逐题记录实际 `sparsity`、`ev_min_pg_cov`、`ev_to_nonev_ratio`、`per_page_cov`，确保同预算各稀疏臂间实测稀疏度差异 ≤ 0.2 pp。

## 6. 统计检验与效能规划

- **主要检验族（4 项，Holm-Bonferroni 校正 α=0.05）**：
  1. `pquest_v3@20%` vs `g_pool@20%`（ALL 可答题）
  2. `pquest_v3@20%` vs `uniform@20%`（ALL 可答题）
  3. `pquest_v3@30%` vs `g_pool@30%`（ALL 可答题）
  4. `pquest_v3@30%` vs `uniform@30%`（ALL 可答题）
- **次要/描述性比较**：`pquest_v3` vs `dense`、MULTI 分层、SINGLE 分层、UNANS 分层、7 域拆解、边页覆盖分布（Page 1 / Middle Ev / Middle Non-Ev / Last Page）。
- **检验方法**：
  - 精确双侧符号检验（`sign_exact_p`）
  - 带并列修正的 Wilcoxon 符号秩检验
  - **文档聚类 bootstrap**（`seed=20261228`，10,000 次重采样）95% 置信区间 + 题级配对 bootstrap 对照
- **样本量依据（基于 Exp 10 观察到的效应量粗估）**：
  - Exp 10 中 `v3` vs `g_pool` 在 `@20%` 与 `@30%` 均差为 `+9.5 pp` / `+13.1 pp`（`4W-0L` 于 `n=28`，符号检验 `p=0.125`）。
  - 在非零配对率约 15%–20%、胜率偏优（如 `10W-2L` 至 `12W-2L`）下，需要约 **70–100+ 道可答留出题**（含多页≥40 道）才有望在 Holm 校正前达到 `p<0.05`；加上 20–30 道不可答题，合计 **100–130 题** 为 Step A 合理目标。

## 7. 止损与回退边界（对齐 `D-038`）

1. 若 Step A 留出集上 `pquest_v3` 在主预算 `@20%` / `@30%` 对 `g_pool` 或 `uniform` **均无显著优势**，严禁继续调整超参数后在同一留出集重测；须如实报告负/零结果并定位机制失效点。
2. 若 **UNANS 不可答题** 出现大幅误答退化（相对 Dense 下降 > 10 pp），必须显式列为方法限制。
3. **速度表述硬约束**：在 Step C（Triton / Block-Sparse kernel）完成真实端到端墙钟测速前，所有论文稿件一律标注当前为 PyTorch 掩码模拟延迟，严禁宣称已实现 GPU 加速。
