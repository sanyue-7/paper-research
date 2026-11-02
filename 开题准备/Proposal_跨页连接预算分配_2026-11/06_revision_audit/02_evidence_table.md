# Proposal v2 Claim–Evidence Table

**版本：2026-11-02。** 只列可用于本轮题目裁决与正文修订的关键论据；原 PDF 为最终核对来源。

| Proposal claim | Evidence source (PDF pages) | Claim status / permitted wording |
|---|---|---|
| Dynamic sparse prefill is established; candidate is not the first query-aware prefill method. | MInference reader pp. 3–8; FlexPrefill pp. 3–8; Sparse Frontier pp. 3–9; CRISP pp. 3–8; VecAttention pp. 3–8 | Evidence-backed. Say these works establish dynamic/pattern-aware prefill families. Do not claim the field has no adaptive budget method. |
| Multimodal sparse prefill has model- and modality-specific methods/kernels. | MMInference pp. 3–9; BlindSight pp. 3–10 and appendix; Arctic-TILT pp. 2–8 | Evidence-backed. Distinguish image/text modality boundaries and fixed head masks from PDF semantic evidence-page budget. |
| Query-to-page/evidence selection for multi-page documents predates this proposal. | Kang et al. pp. 4–10; SV-RAG pp. 4–10; PDF-WuKong pp. 5–10 | Evidence-backed. Page ranking, learned multimodal retrieval, and query-conditioned evidence-block sampling already exist. Claim only the different intervention/stage: same-model sparse prefill QK connectivity, if implemented. |
| KV retention/reading is adjacent but not identical to sparse prefill QK edges. | Quest pp. 3–9; MM-ShiftKV pp. 3–10; AnchorKV pp. 3–7; SSA pp. 4–11 | Evidence-backed distinctions: decode-time KV memory page selection; KV compression/retention; stochastic sparse decode. Do not label these as PDF page-mask methods. |
| Attention mass, evidence-page coverage, and answer correctness are different quantities. | FlexPrefill/CRISP (attention mass and selected blocks); MMLongBench-Doc pp. 1–10; Kang et al. pp. 10–12; PDF-WuKong pp. 8–16 | Evidence-backed distinction. Treat evidence recall as diagnostic, not a surrogate that guarantees QA improvement. |
| MMLongBench-Doc provides long-document QA, multi-page evidence, evidence types, and unanswerable questions, but a limited benchmark scale. | MMLongBench-Doc pp. 1–10, 47–48; fixed-snapshot audit in project log 2026-11-01 / data register | Evidence-backed. Use the pinned commit and its audited page-ID convention; paper PDF counts and repository snapshot fields must not be mixed. |
| Multi-page question evidence is not always reducible to a single positive page. | MMLongBench-Doc cross-page labels pp. 1–6; Kang et al. discussion pp. 10–12 | Evidence-backed. Use a multi-page gold set for evaluation and do not train/score only against one positive page. |
| Qwen2.5-VL-7B is a plausible multimodal long-context backbone, but its image token count varies by resolution and page. | Qwen2.5-VL report pp. 3–5, 8–15 | Evidence-backed model characteristics; feasibility in the target environment remains untested. |
| Page-aware budget allocation is not yet established as a novel or superior method. | Cross-source comparison of all 18 reader documents, especially FlexPrefill/CRISP/AnchorKV plus Kang/SV-RAG/PDF-WuKong | Conditional inference from the covered corpus, not exhaustive novelty proof. Use “we test whether…” and retain a no-method-gain outcome. |
| A matched-budget evaluation can distinguish the intervention from external page retrieval or KV eviction. | Proposed protocol; distinction supported by relevant method sources above | Study design claim, not an existing empirical result. Keep exact implementation and all controls conditional on correctness gates. |
| The public VecAttention implementation uses pooled query groups and per-group key-token indices; its vision-span dispatch may leave post-vision question tokens dense. | Pinned source audit: `anminliu/VecAttention@0c0bfcd`; sparse-kernel submodule `anminliu/vllm-flash-attention@4a6393c`; source paths and exact links in `10_vecattention_code_audit_2026-11-02.md` | Static implementation evidence only. The Proposal must use query-group/key-column units, pin the code revision, and treat question-span routing/page-token mapping as adapter correctness gates. This is not an executed adapter result. |
| A pre-submission GPU pilot is not a known formal requirement in the reviewed course materials. | PSP406TC Marking Scheme and Seminar 3 copies in `03_course_evidence/`; local review recorded in PLANS 2026-11-01 | Evidence-backed within the reviewed copies. Still verify latest language/AI-disclosure instructions. |

## Rules for the revised report

- No “first”, “novel”, “unexplored literature gap”, “improves”, “accelerates”, or “4090-feasible” statements without new direct evidence.
- Report results from papers with their model, task, phase, budget, and hardware qualifier; do not transfer metrics across settings.
- Keep paper DOI/title/venue metadata aligned to the authoritative Paper index; when a preprint is not confirmed peer-reviewed, label it as a preprint.
- Every numerical dataset/hardware claim in the report must have a visible citation or a traceable project source.
- Do not describe the current VecAttention API as question-row-specific or page-aware; cite the pinned repository snapshot when discussing its native q-group/key-column interface.
