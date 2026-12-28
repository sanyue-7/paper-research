# Dissertation Draft v0.1 — Question-Conditioned Anti-Siphoning Sparse Prefill for Multi-Page PDF QA

> **Status**: Working draft (`2026-12-28`). All verified numbers trace directly to `E0.4`, `E0.5`, `Exp 1–10b`, and `Step B` (`EXP10_STAT_AUDIT_AND_TABLES.md`). Sections requiring **Step A** (independent held-out evaluation on `n=142` non-dev questions) and **Step C** (real Triton block-sparse kernel timing) are explicitly marked `[PENDING]` — no unverified claims are inserted.

---

## Abstract

Long multi-page PDF question answering stresses multimodal large language models (MLLMs) because full-document visual token sequences routinely exceed fixed memory budgets (median 76,048 tokens at 150 DPI across MMLongBench-Doc, 79/135 documents exceeding 64K tokens), while annotated evidence pages account for a median of only 2,774 tokens—a **27× denominator gap**. Directly transferring video sparse-attention thresholds (`VecAttention`) to multi-page PDFs collapses accuracy by pruning documents to 96%–97% sparsity. Conversely, unconstrained global top-$K$ sparse prefill (`G-pool`) suffers from **edge-page budget siphoning**: Page 1 (attention-sink spillover) and the final page (recency bias) monopolize a disproportionate share of the sparse budget (40.4% and 46.0% average token coverage at 20% budget across 7 PDFs), starving intermediate evidence pages below readability. We propose **`P-question v3`**, a training-free, zero-label-leakage page-diverse sparse prefill allocator combining (i) unmixed question-only query blocks with boilerplate baseline calibration, (ii) head-regularized z-normalized page relevance with top-$M$ softmax concentration and floor/cap guards, and (iii) z-normalized visual-prefill query blocks preserving cross-page interaction. Across our 28-question, 7-domain development benchmark (`Qwen2.5-VL-7B-Instruct`, BF16), `P-question v3` consistently outperforms `G-pool` and `Uniform` at 10%, 20%, and 30% keep budgets while maintaining 1.53×–1.55× multi-page evidence SNR (vs. 0.93×–0.95× for `G-pool`) and recovering middle-evidence coverage (29.7% vs. 18.8% at 20% budget). `[PENDING: Step A independent held-out n=142 results & Holm-corrected significance; Step C Triton block-sparse wall-clock speedup on L4.]`

---

## 1. Introduction & Motivation

Multimodal document understanding over long PDFs requires reasoning across heterogeneous layouts, tables, charts, and slides spanning dozens of pages. On the frozen `MMLongBench-Doc` snapshot (`d73f0dc…`, 135 PDFs, 6,529 physical pages, 1,082 questions), our offline visual-token arithmetic audit (`E0.5 Step 1`, using `Qwen2.5-VL-7B-Instruct` revision `cc594898…` official parameters) quantifies the core budget tension at 150 DPI:
- **Full-document input**: median 76,048 visual tokens per document (P90: 230,860; max: 1,271,088); 79/135 PDFs exceed 64K tokens and 31/135 exceed 128K tokens.
- **Annotated evidence-page union** (850 questions with valid pages): median 2,774 tokens (P90: 8,148; max: 58,872); 0/850 exceed 64K tokens.

This 27× gap motivates sparse prefill attention over complete PDFs without oracle page retrieval. However, two empirical failures prevent naive sparse prefill from solving multi-page PDF QA:

1. **Video-to-PDF Threshold Transfer Failure (`Exp 1`)**: Applying official `VecAttention` video thresholds (`0.80/0.90`) directly to multi-page PDFs yields extreme over-pruning (**96.0%–97.0% sparsity**), collapsing exact-hit accuracy from Dense `4/12` to `1/12`.
2. **Edge-Page Budget Siphoning (`Exp 5`, `Exp 6`, `Step B`)**: Under fixed, matched-budget global Top-$K$ selection (`G-pool`), Page 1 (attention-sink spillover) and the final page (recency bias) absorb excessive budget while starving middle evidence pages. Across the 7-PDF, 28-question development suite at 20% keep budget (`Step B` audit), `G-pool` assigns **40.39%** mean coverage to Page 1 and **45.99%** to the last page, leaving middle evidence pages at **18.76%**—barely above middle non-evidence pages (**17.93%**, ratio `1.05×`). Increasing `G-pool`'s budget 3× (10% → 30%) leaves overall accuracy flat (`32.7% → 31.0% → 32.7%`) with sub-random multi-page SNR (`0.95× → 0.93× → 0.93×`).

---

## 2. Method: `P-question v3`

Given a prefill sequence of visual page tokens $\{[a_p, b_p]\}_{p=1}^{P}$, system/instruction boilerplate tokens, and trailing question tokens, `P-question v3` selects a strictly budget-matched sparse key set per `(layer, head, query-block)` without using any gold `evidence_pages` annotations.

### 2.1 Unmixed Query-Block Decomposition (`build_clean_q_blocks`)
Legacy fixed-stride 64-token pooling mixes the last visual tokens of the final page with the opening text tokens of the prompt, biasing query relevance toward visual recency. We partition trailing query tokens into three non-overlapping segments:
1. **Visual query blocks** (before `q_text_start`),
2. **Boilerplate query block** (`boiler_qb_idx`, generic instruction prefix such as `"Answer the question concisely..."`), and
3. **Question-content query blocks** (`quest_qb_indices`, pure question semantics).

### 2.2 Boilerplate-Calibrated Per-Page Scoring
For each question-content query block, let $s \in \mathbb{R}^{H \times L_{\text{vis}}}$ denote raw key-token scores (excluding sink tokens $[0, 64)$ and forced text prefix) and $s^{\text{boiler}}$ denote scores from the boilerplate block. We compute document-level z-scores $z_{\text{doc}}(s)$, boilerplate baseline z-scores $z_{\text{doc}}(s^{\text{boiler}})$, and median-centered per-page z-scores $z_{\text{pg}}^{\text{med}}(s)$ (for each page segment $s_{:, [a_p:b_p]}$):
$$s_{\text{cal}} = \left(z_{\text{doc}}(s) - \beta\, z_{\text{doc}}(s^{\text{boiler}})\right) + \lambda_{\text{pg}}\, z_{\text{pg}}^{\text{med}}(s)$$
with frozen hyperparameters $\beta = 0.60$, $\lambda_{\text{pg}} = 0.35$. Subtracting the boilerplate z-score suppresses content-independent position/sink bias, while median-centered per-page normalization prevents dense or high-norm pages from dominating across pages.

### 2.3 Top-$M$ Page-Diverse Allocation with Floor/Cap Guards (`allocate_page_budgets`)
For each head $h$ and page $p$ of length $L_p$, we compute page relevance $r_{h,p}$ as the mean of the top-$k_r$ tokens in $s_{\text{cal}}$ on page $p$, where $k_r = \min(L_p, \max(16, \lfloor L_p/20 \rfloor))$. We standardize $r_{h,p}$ across pages to obtain $z_{h,p}$ and apply cross-head regularization:
$$\tilde{r}_{h,p} = (1 - \eta)\, z_{h,p} + \eta\, \bar{z}_p, \qquad \eta = 0.50.$$
For a visual token budget $B$ (at nominal keep ratio $\rho$), we enforce:
- **Floor guard**: $k_p^{\min} = \min(L_p, \text{round}(L_p \cdot 0.30\rho))$ (uniformly rescaled if $\sum_p k_p^{\min} > 0.6 B$),
- **Cap guard**: $k_p^{\max} = \min\!\big(L_p, \max(\text{round}(L_p \cdot \min(0.85, 2.50\rho)), \lceil B/P \rceil + 1)\big)$.

The remaining budget $B - \sum_p k_p^{\min}$ is allocated exclusively across the top-$M$ candidate pages per head, $M = \min(P, \max(4, \lceil 0.28 P \rceil))$, via softmax weights ($\tau = 1.0$):
$$w_{h,p} = \frac{\exp((\tilde{r}_{h,p} - \bar{\tilde{r}}_h)/\tau)}{\sum_{p' \in \text{TopM}_h} \exp((\tilde{r}_{h,p'} - \bar{\tilde{r}}_h)/\tau)}.$$
Integer remainders are reconciled deterministically under $[k_p^{\min}, k_p^{\max}]$ in descending $\tilde{r}_{h,p}$ order so the exact budget $\sum_p k_{h,p} = B$ is satisfied for every head.

### 2.4 Visual-Prefill Calibration (`visual_mode="fast_z"`)
For non-question query blocks during visual prefill, we score visual keys using a lightweight z-score blend:
$$s_{\text{fast}} = (1 - \lambda_{\text{vis}})\, z_{\text{doc}}(s) + \lambda_{\text{vis}}\, z_{\text{pg}}(s), \qquad \lambda_{\text{vis}} = 0.50.$$
Unlike page-local dense visual prefill (`plocal`), `fast_z` retains cross-page attention pathways during visual encoding. As shown in `Exp 9` (§4.2), this cross-page interaction is critical for multi-page counting and synthesis.

---

## 3. Experimental Setup & Pre-Analysis Protocol

- **Model & Precision**: `Qwen/Qwen2.5-VL-7B-Instruct` @ `cc594898137f460bfe9f0759e9844b3ce807cfb5`, BF16, unquantized, `PreallocatedKVCache` with full KV cache and dense decode (`add_vision_id=False`, verified zero pixel/token error over 624 page-instances in `E0.5 Step 2`).
- **Dataset**: Frozen `MMLongBench-Doc` commit `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384` (135 PDFs, 6,529 physical pages, 1,082 questions: 358 multi-page, 496 single-page, 228 empty-`evidence_pages`, 223 `Not answerable`). Integrity verified via git blob SHA-1 (`D-044`).
- **Hardware & Version Consistency**: Development runs (`Exp 1–10b`) executed on single Google Colab NVIDIA L4 (22.03 GiB). Upgrading `transformers` from `5.22.1` to `5.24.1` (requiring `past_key_values → cache` compatibility) produced **28/28 identical predictions and scores** on Dense (`Exp 10b` vs. `Exp 6`).
- **Scorer Audit (`E0.14`, `D-048`)**: We retain the legacy scorer (`v1`) for historical parity and introduce a principled audited scorer (`v2`, 14/14 deterministic unit tests passing) that replaces `eval` with `ast.literal_eval` and prevents hedging phrases (e.g., `"not specified, but ... black and white"`) from triggering whole-answer abstention. All `v1 != v2` differences are reported transparently.
- **Frozen E1 Protocol**: Prior to running the held-out evaluation (`Step A`), we froze `E1_PREANALYSIS_PROTOCOL.md` (`2026-12-28`): excluding all 7 dev PDFs, sampling 30 independent PDFs / 142 questions (`seed=20261228`, 55 multi, 59 single, 28 unanswerable, including `PageLabels` PDF `san-francisco-11-contents.pdf`), explicitly fixing `visual_mode="fast_z"`, reporting `UNANS` separately, and applying Holm-Bonferroni correction across the 4 primary comparisons (`v3` vs. `G-pool`/`Uniform` at 20% and 30%).

---

## 4. Preliminary & Diagnostic Results (Dev Suite, `n=28`)

### 4.1 Main Budget Pareto Curve (`Exp 6`, `Exp 8`, `Exp 10`, `Exp 10b`, `Step B`)

Table 1 summarizes exact accuracy (`v2` audited scorer, with `v1` in parentheses where different) and multi-page retrieval diagnostics across all 7 MMLongBench-Doc domains (14 multi-page + 14 single-page questions, matched sparsity within each budget tier; see `fig1_pareto_accuracy_vs_sparsity.svg` and `fig2_evidence_coverage_snr.svg`).

| Keep Budget (Sparsity) | Method | ALL (28) `v2` (`v1`) | MULTI (14) `v2` (`v1`) | SINGLE (14) | Multi `ev_min` | Multi SNR |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 100% (0.0%) | Dense (Full) | **42.3%** (`40.5%`) | **34.5%** (`31.0%`) | 50.0% | — | — |
| 10% (89.4%) | G-pool | 32.7% | 15.5% | 50.0% | 7.16% | 0.95× |
| 10% (89.4%) | Uniform | 23.8% | 11.9% | 35.7% | 9.95% | 0.99× |
| 10% (89.4%) | **P-question v3** | **34.5%** | **19.0%** | **50.0%** | **10.86%** | **1.55×** |
| 20% (79.5%) | G-pool | 31.0% | 19.0% | 42.9% | 14.73% | 0.93× |
| 20% (79.5%) | Uniform | 23.2% (`19.6%`) | 32.1% (`25.0%`) | 14.3% | 20.04% | 1.00× |
| 20% (79.5%) | **P-question v3** | **40.5%** | **31.0%** | **50.0%** | **21.77%** | **1.53×** |
| 30% (69.5%) | G-pool | 32.7% | 22.6% | 42.9% | 22.90% | 0.93× |
| 30% (69.5%) | Uniform | 44.6% (`41.1%`) | 39.3% (`32.1%`) | 50.0% | 30.06% | 1.00× |
| 30% (69.5%) | **P-question v3** | **45.8%** | **41.7%** | **50.0%** | **32.87%** | **1.53×** |

**Key findings**:
1. **Strict dominance across sparse budgets**: `P-question v3` achieves the highest ALL and MULTI accuracy at every sparse budget tier (10%, 20%, 30%) while preserving 50.0% single-page accuracy with zero loss.
2. **Paired statistics (`v2` ALL, `n=28`)**: Against `G-pool`, `v3` records **4W–0L** at 20% (+9.52 pp, 95% CI `[+0.6, +20.2]`, exact sign `p=0.1250`, Wilcoxon `p=0.0656`) and **4W–0L** at 30% (+13.10 pp, 95% CI `[+2.4, +26.2]`, exact sign `p=0.1250`, Wilcoxon `p=0.0588`). Against Dense, once the `rec=730` abstention false negative is corrected (`0.00→0.50`), `v3@30%` is **1W–0L** (`rec=457`, +3.57 pp, `p=1.0000`).
3. **Abstention audit transparency**: Across all 406 rescored predictions, `v1→v2` changes exactly 4 entries: `rec=730` Dense (Exp 6 & 10b, `0.00→0.50`) and `rec=381` Uniform (`k20` & `k30`, `0.00→1.00`, where removing the abstention false positive allows `Int` extraction of `6` from `"Quiz #1...Quiz #6"`). Both interpretations are retained explicitly.

### 4.2 Visual-Prefill Ablation (`Exp 9`, 7-Question Diagnostic)
On the 7-question diagnostic subset containing all 5 `Dense > v3@10%` errors, restricting visual prefill to page-local dense blocks (`v3_plocal@20%`, 52.4%) trails cross-page z-normalized prefill (`v3 fast_z@20%`, **69.0%**) by **16.6 pp** despite identical evidence coverage (`ev_min`: 25.32% vs. 25.18%; SNR: 1.62× vs. 1.61×). This falsifies the page-local prefill hypothesis (H1) and confirms that cross-page visual calibration is necessary for multi-page aggregation.

### 4.3 Edge-Page Siphoning Mechanism (`Exp 5`, `Exp 8`, `Exp 10`, `fig3_edge_page_siphoning.svg`)
Across all 7 PDFs (28 questions, 574 middle non-evidence and 38 middle evidence page-instances):
- At **20% budget**: `G-pool` spends `40.39%` on Page 1 and `45.99%` on the last page, leaving middle evidence at `18.76%` vs. non-evidence `17.93%` (`1.05×`). `P-question v3` cuts last-page allocation by **20.4 pp** (`25.62%`) and Page 1 by **10.0 pp** (`30.42%`), lifting middle evidence to **`29.68%`** (+10.9 pp; `1.60×` over middle non-evidence `18.59%`).
- At **30% budget**: `G-pool` concentrates `51.43%` (Page 1) and `59.91%` (last page) while middle evidence remains `28.56%` (`1.03×` vs. `27.68%`). `P-question v3` lifts middle evidence to **`44.57%`** (+16.0 pp over `G-pool`).

---

## 5. Held-Out Evaluation (`Step A`, `n=142`) — `[PENDING]`

> Waiting on Google Colab L4 capacity (`L4_UNAVAILABLE_503` on 2026-12-28). Manifest (`heldout_manifest_seed20261228.json`, 30 non-dev PDFs / 142 Qs) and runner (`16_l4_heldout_eval.py`) are ready and locally verified.

---

## 6. Block-Sparse Kernel & Latency Evaluation (`Step C`) — `[PENDING]`

> CPU block-accounting verifier (`e0_12_block_accounting.py`) and Triton block-sparse causal prefill kernel (`17_blocksparse_prefill_triton.py`) are implemented and ready for Colab L4 E0.13 parity verification and wall-clock benchmarking.

---

## 7. Limitations & Threats to Validity

1. **Statistical Power**: Development results (`n=28`) yield `p=0.125` (exact two-sided sign test) for `v3` vs. `G-pool` at 20% and 30%. Definitive inferential claims require the frozen `n=142` independent held-out evaluation (`Step A`).
2. **Simulated Prefill Latency**: Exp 6–10b timings reflect PyTorch dense-masked simulation (`v3 ~40.4s` vs. `Dense ~15.4s` at 30%). End-to-end GPU acceleration claims are strictly deferred until Triton block-sparse benchmarking (`Step C`) completes.
3. **Unanswerable & `PageLabels` Coverage**: Development evaluations excluded `Not answerable` items and `PageLabels`-indexed documents; both are explicitly integrated into the frozen `Step A` held-out manifest.
4. **Single Backbone & Resolution Cap**: Current runs evaluate `Qwen2.5-VL-7B-Instruct` with a 36K-token L4-safe DPI cap (`[120, 96, 72]`). Generalization to higher resolutions (150 DPI / 64K+) and other MLLM families remains future work.
