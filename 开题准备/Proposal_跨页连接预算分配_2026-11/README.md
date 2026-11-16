# Proposal workspace — evidence-first revision

## Current working title

**Query-to-Evidence Connectivity under Sparse Prefill for Long-Context Multi-Page PDF Question Answering: A Matched-Budget Study**

The project operationalizes “long-context alignment” through sparse-prefill query-group/key-column connections and their access to answer-supporting PDF pages. The page-group selector remains a conditional test, not an established novel method. The dissertation topic and contribution remain provisional pending supervisor feedback and implementation checks.

## Work sequence and files

1. `02_references/papers/PDFs/` — 18 research-paper main-text PDFs; no supplementary information.
2. `02_references/papers/readers/` — one structured Chinese full-text reading note per paper, with source-page locations.
3. `06_revision_audit/` — research framing, claim-evidence table, argument map, section contracts, and the 18-paper comparison matrix.
4. `01_source/proposal_v2_1.tex` and `01_source/references_v2_1.bib` — current V2.1 source and bibliography. `proposal.tex` / `references.bib` remain the archived V2 source.
5. `03_course_evidence/` — four course source PDFs and the requirement/hash register.
6. `05_delivery/` — V2–V2.4 report PDFs and version-specific status notes. V2.4 was submitted by the 2026-11-06 deadline; formal grade and written supervisor feedback are still pending.
7. `07_dissertation_E0/` — post-proposal E0 correctness-check execution list and offline analysis scripts/outputs (page-support statistics). GPU-dependent items are pending 4090 login access per D-043.
8. `实验数据/MMLongBench-Doc/` (repo root) — E0.4 data workspace: the 135 pinned-commit PDFs (local only, gitignored), the hash-verifying downloader, `manifest.json`, the page/render audit (`e0_4_page_audit.py` → `e0_4_page_audit/`) and the pinned-versus-current dataset version diff (`e0_4b_snapshot_version_diff.py`). Findings and re-run commands are recorded in `07_dissertation_E0/E0_正确性检查执行清单_2026-11-16.md` §6; provenance rules are in D-044 and the provisional anomaly-handling rule in D-045.
9. `实验数据/MMLongBench-Doc/model_config/` and `e0_5_visual_tokens/` — E0.5 step 1 (arithmetic only): the three Qwen2.5-VL processor/chat/tokenizer config files pinned to revision `cc594898…` and verified by git blob SHA-1 (no weights downloaded), plus per-page / per-document / per-question merged visual-token counts produced by `e0_5_visual_tokens_arithmetic.py` without rasterizing pixels, running the processor or using a GPU. The pixel geometry uses the renderer's own rounding (`(page.rect * Matrix(dpi/72)).irect`) and reproduces E0.4's measured 150 dpi raster sizes size-by-size. Findings and re-run command are in checklist §7; the parameter and geometry convention is D-046. Step 2 (real processor output, fidelity spot-checks on the 28 warning documents) still needs the processor environment and has not been started.

## Current state

- All 18 cited paper bodies are downloaded, integrity-checked, and structured into reading notes. The notes are analytical documents, not word-for-word translations.
- The evidence bundle is uploaded to the private [`sanyue-7/paper-research` repository](https://github.com/sanyue-7/paper-research/commit/5078c4ca1524585701fb5c5e2953fb0b8a889958): 18 paper-body PDFs, 18 reading notes, four course PDFs, and the V2 report PDF. Supplementary Information was not downloaded or uploaded. V2.1 report, source, scoring and method-audit records were added in [commit `ed3bd1b`](https://github.com/sanyue-7/paper-research/commit/ed3bd1b89fb315fa8b7296631813b378673dabe3); the paper PDFs were not re-uploaded.
- V2.1 is a 20-page working draft against the 20-page maximum, including cover and references. See [V2.1 delivery status](05_delivery/status_v2_1.md) and [V2.1 rubric assessment](06_revision_audit/14_rubric_assessment_v2_1.md). Do not submit unchanged while its cover placeholders remain.
- Current candidate title and method are conditional. No GPU pilot, PDF adapter validation, or RTX 4090 feasibility run is claimed.
- The reviewed course materials do not specify report language or an AI-use declaration rule. Check the latest formal instructions before submission; other unsettled format rules are listed in `06_revision_audit/08_format_rule_search_log.md`.
- Root `PLANS.md`, `DECISIONS.md`, and `project-log/` remain the project-level status and decision authorities.

## Reading order

- [Paper source register](02_references/source-register.md)
- [Paper reading-note index](02_references/papers/readers/README.md)
- [Course evidence register](03_course_evidence/evidence-register.md)
- [Research canon](06_revision_audit/01_research_canon.md)
- [Literature comparison matrix](06_revision_audit/05_literature_matrix_18.md)
- [V2.1 中文全文阅读稿](06_revision_audit/15_Proposal_v2_1_中文全文阅读稿_2026-11-02.md)
- [V2.1 章节摘要与要求对应](06_revision_audit/16_Proposal_v2_1_章节摘要与要求对应_2026-11-02.md)
- [V2.1 delivery status](05_delivery/status_v2_1.md)
- [Archived V2 delivery status](05_delivery/status.md)
