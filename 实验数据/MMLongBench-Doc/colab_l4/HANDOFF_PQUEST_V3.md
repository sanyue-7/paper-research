# Handoff Brief: `P-question v3` (Sparse Prefill Multi-Page PDF QA)

## 1. Hard Constraints & User Preferences
- **Colab GPU**: **ONLY use Colab L4 (`--gpu L4`, 22.03 GiB)** — **NEVER A100 / H100 / G4** without explicit user permission.
- **Keepalive & Cleanup**: Colab's idle reaper kills VMs if the Jupyter kernel stays idle ~15–20 min (even when a background OS subprocess is running). Always run a 4-minute `colab exec` keepalive (`pgrep` + tail log) + incremental `colab download` during long runs, and **always run `colab stop -s <name>` + `colab sessions` immediately upon completion**.
- **Communication**: Concise Chinese with plain-language ("大白话") explanations where helpful; strict academic honesty (never overclaim; clearly distinguish existing papers from our own custom arms).
- **Workspaces**: Keep all scripts & results in `d:\colab\` and `d:\colab\results\`. Leave `c:\Users\laofen\research\paper-research\` untouched.

## 2. Pinned Experimental Stack
- **Model**: `Qwen/Qwen2.5-VL-7B-Instruct` @ revision `cc594898137f460bfe9f0759e9844b3ce807cfb5` (BF16, unquantized, `attn_implementation="sdpa"`, full KV cache via `PreallocatedKVCache`, dense decode).
- **Dataset**: `mayubo2333/MMLongBench-Doc` @ commit `d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384` (local copy: `d:\colab\samples.json`).
- **Colab Environment Notes**: Python 3.13, PyTorch 2.14+cu130, `transformers 5.22.1` (`Cache.__init__(layers=[])`, `apply_rotary_pos_emb`, `get_rope_index(..., mm_token_type_ids=...)`, `model.model.language_model.layers`, `q_len == 1` dense decode with `rope_deltas`). `pymupdf` (`fitz`) needs `pip install -q pymupdf` on fresh Colab VMs.
- **Working Reference Script**: `d:\colab\09_l4_multidoc_accuracy.py` (includes `PreallocatedKVCache`, ViT-once caching, dynamic DPI cap `[120, 96, 72]` <= 36K tokens, MMLongBench-Doc auto-scorer, and `select_floor_guarded_mask`).

## 3. Verified Findings So Far (Exp 1 → Exp 6)
1. **Exp 1 (`d:\colab\results\l4_pilot_report.json`)**: Official `VecAttention` video thresholds (`0.80/0.90`) catastrophically over-prune PDFs to **96.5% sparsity**, collapsing evidence coverage to **1.4%–2.3%** and accuracy from Dense `4/12` → `1/12`.
2. **Exp 2–4 (`d:\colab\results\l4_exp04_static64k_pquestv2.json`)**: `PreallocatedKVCache` + CPU-staged `inputs_embeds` + 2K chunked LM + 2-page ViT batching unlocked **62,139 tokens (34p @150dpi)** in `20.02 GiB` on a single L4.
3. **Exp 5 (`d:\colab\results\l4_exp05_alpha_sweep.json`)**: 7-point $\alpha \in \{0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0\}$ sweep on `2303.05039v2.pdf` (9p @150dpi, 24.5K tok, `keep=10%` / `89.29%` sparsity) revealed:
   - **Sweet spot $\alpha \in [0.5, 0.7]$** with inverted-U multi-page SNR peaking at `1.040×` (`α=0.7`) vs `1.003×` (`α=0.0`) and `0.974×` (`α=1.0`, answer collapse cliff).
   - **Root-cause mechanism — Edge-Page Siphoning**: Under unconstrained global Top-K (`α=0.0`), non-evidence **Page 1 (Attention Sink spillover)** swallows **16.5%–22.3%** (mean 18.5%) and **Last Page (recency bias)** swallows **11%–15%** of the entire sparse budget!
4. **Exp 6 (`d:\colab\results\l4_exp06_multidoc_accuracy.json`)**: 28 stratified answerable questions across **all 7 MMLongBench-Doc domains** (14 multi-page + 14 single-page, 7 PDFs, `keep=10%` / `89.3%` sparsity):
   - **Single-Page (n=14)**: `Dense = 50.0% (7/14)` → `G-pool (α=0.0) = 50.0%` (ZERO loss!) & `P-question v2 (α=0.5) = 50.0%` (ZERO loss!), while `Uniform (α=1.0)` crashed to **`35.7%` (-14.3 pp)**.
   - **Multi-Page (n=14)**: `Dense = 31.0% (5/14)` → `G-pool = 15.5%` (-15.5 pp!), `P-question v2 (α=0.5) = 15.5%`, `Uniform = 11.9%`.
   - **Overall (n=28)**: `Dense = 40.5%`, `G-pool = 32.7%`, `P-question v2 = 32.7%`, `Uniform = 23.8%` (-8.9 pp).

## 4. Exact Diagnosis for `P-question v3` (Why v2 Still Tied G-pool on Multi-Page)
On 17–27 page PDFs at `keep=10%`:
- Middle evidence pages (e.g., `#730 ep=[7,8]`, `#494 ep=[10,11]`, `#485 ep=[10,11]`, `#516 ep=[9,10]`, `#823 ep=[6,7]`) are starved to **3.6%–5.1%** under `G-pool` (`SNR = 0.41×–0.60×`) because **Page 1 & last pages absorb 20%–32%** of the global pool!
- `P-question v2 (α=0.5)` lifted `ev_min` (`7.16% → 7.90%` overall; `3.6–5.1% → 5.3–5.9%` on middle pages), **but 5.5% is still below the ~10%–15% readability threshold**, because:
  1. **Uniform floor wastes $\alpha \cdot B$ across 15–25 irrelevant background pages** (thinning the budget instead of concentrating it on candidate evidence pages);
  2. **The remaining $(1-\alpha)\cdot B$ global pool is STILL hijacked by Page 1 sink spillover & last-page recency bias**;
  3. **Last Q-block cross-modal mixing**: fixed 64-token Q-block pooling mixes the last few visual tokens of the final page with the first question text tokens, biasing `avg_q` toward visual recency rather than pure question semantics!

## 5. Immediate Next Goal: Design & Validate `P-question v3`
Design `P-question v3` (strictly matched total sparsity `keep=10%`, zero gold-label leakage!) targeting the three exact failure mechanisms above:
1. **Unmixed Question-Only Query Block**: Separate the trailing text question tokens from the final visual page tokens when forming the final Q-block (no visual-text mixing in `avg_q`).
2. **De-biased / Capped Page Allocation (Anti-Siphoning)**:
   - Suppress edge-page position bias (e.g., per-page upper cap $\gamma$ preventing any single non-sink page from monopolizing >`cap` of budget, and/or z-score / baseline-normalized per-page relevance scoring to neutralize Page-1 sink spillover & last-page recency bias);
   - Replace flat uniform floor across all $N$ pages with **Top-$M$ Page-Diverse Allocation** (or soft capped global selection + mild floor), so budget saved from over-attended Page 1/Last Page flows specifically into the top relevant middle candidate pages (pushing middle evidence pages from ~5% to **10%–18%+** without hurting Single-Page's 50.0% accuracy!).
3. **Fast Validation Protocol on Colab L4**:
   - First run a fast diagnostic / ablation on the **multi-page Dense-correct & middle-page failure subset** from Exp 6 (e.g., `#485`, `#515`, `#516`, `#823`, `#824`, `#730`, `#494`, plus single-page regression checks `#726`, `#728`, `#488`, `#454`, `#507`) to verify `P-question v3` lifts middle-page `ev_min` past 10% AND recovers multi-page accuracy (`15.5% → 25%+`) without losing single-page `50.0%`!
   - Then validate on the full 28-question 7-domain benchmark (reusing Exp 6 `Dense` / `G-pool` / `v2` / `Uniform` results directly — only running `v3` takes ~15 min on L4!).
