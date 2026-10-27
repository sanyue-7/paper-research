---
updated: 2026-10-27
skills: researchwrite; nature-academic-search
status: provisional evidence map
---

# Evidence table

| Proposal claim | Evidence/source | Strength and role | Usable in report | Limitation/status |
|---|---|---|---|---|
| Compression order can change which supporting facts survive a fixed-budget multi-context compressor, and retention changes can accompany downstream QA changes. | MORSE, arXiv:2609.27380v2, official arXiv record and body PDF; indexed in the Paper library. | Evidence-backed report from one preprint; direct near-neighbor. | Literature review, baseline and collision discussion. | Focuses on sequential likelihood compression and ordering/permutation, with pair swaps; not a full position-by-spacing factorial study as far as the reviewed experiments show. Exact differentiation remains unaudited. |
| Budgeted long-context compression can include positional reordering, token-level chunking, and multi-hop training. | LongAttnComp, arXiv:2606.01336v2, official arXiv record and body PDF; indexed in the Paper library. | Evidence-backed report from one preprint; close method neighbor. | Literature review and resource comparison. | Training configuration is 8×H200 as reported by the paper; this is not a required project setup. |
| Evidence preservation during compression has a direct benchmark with structured evidence cases. | KEEP-Bench, arXiv:2610.26827 and official dataset card; Paper index. | Evidence-backed description of benchmark scope. | Related work; dataset candidate discussion. | Access terms/data access unresolved; its input lengths are not automatically a long-context QA dataset. |
| Evidence position and distance can affect long-context QA. | LongPiBench, Findings ACL 2025; Lost in the Middle, TACL 2024. | Evidence-backed literature context. | Motivation for controlled layout factors. | They do not alone establish the proposed compression-specific question. |
| QASPER may support natural-document compression evaluation with paragraph-level evidence. | QASPER original paper and official dataset entry; project exploratory field screening. | Evidence-backed dataset fields plus preliminary project screening. | Data selection rationale. | Marked evidence may be redundant; usable count needs manual necessity screening. |
| HotpotQA may support controlled evidence relocation and multi-hop answer evaluation. | HotpotQA official data card and dataset paper; sentence-level supporting facts. | Evidence-backed dataset fields. | Data alternative or controlled pilot. | Native contexts may be too short; adding distractors creates a constructed long context and overlaps with MORSE's dataset choices. |
| Controlled absolute position × inter-evidence spacing, with both support retention and downstream QA, provides a distinct robustness question. | Synthesis of the above literature. | Hypothesis / plausible inference only. | Candidate RQ and method rationale, with explicit qualification. | Requires targeted collision audit and a verified dataset pilot before any novelty claim. |
| A single RTX 4090 can execute the core pilot. | User's planning lower bound and project estimate. | Planning assumption, not a measurement. | Feasibility plan only. | Requires pilot measurement of context length, model, compression implementation and latency. |
