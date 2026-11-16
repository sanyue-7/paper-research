# Proposal v2 delivery status (archived)

V2 remains preserved as the original 20-page delivery. V2.1 is the current method-description revision; see [`status_v2_1.md`](status_v2_1.md) for its PDF, source, build, and rubric status.

- **Artifact:** English Proposal v2 working draft.
- **Working title:** *Query-to-Evidence Connectivity under Sparse Prefill for Long-Context Multi-Page PDF Question Answering: A Matched-Budget Study*.
- **Source of truth:** `../01_source/proposal.tex` and `../01_source/references.bib`.
- **PDF:** `Proposal_Report_EN_v2_2026-11-02.pdf`, 20 A4 pages including the cover and references; within the 20-page maximum. It contains 19 bibliography entries (18 research papers plus one pinned dataset-repository snapshot).
- **Build and review:** MiKTeX LaTeX → BibTeX → LaTeX passes → dvipdfmx completed. Final LaTeX pass has no undefined citation/reference, overfull-box, or LaTeX error messages. A non-fatal duplicate `@page.1` anchor warning remains from the example template's page-number reset; the report has no table of contents or page-number cross-reference relying on that anchor. Cover and last reference page were visually reviewed.
- **SHA-256:** `4329FF77ECBFBA61AA98EBA9A4863BF7B3AEE4B946A9F9ABF0D2DBA6B3C71AFD`.
- **Source evidence:** 18/18 research-paper body PDFs were downloaded from the official source or the official author preprint and verified; one structured Chinese full-text reading note exists for each. Supplementary Information was not downloaded. Four course PDFs used for the rubric/format check are copied with hashes in `../03_course_evidence/evidence-register.md`.
- **Page cap:** the current PDF uses all 20 pages. Keep any final declaration or requested material within the limit unless the course clarifies a different counting rule.
- **Estimated rubric score:** 73/100 (rough uncertainty range 69–77; internal estimate, not an official mark). Criterion-level reasoning: `../06_revision_audit/06_rubric_assessment.md`.
- **Not ready to submit unchanged:** author name/student ID and lecturer/supervisor remain placeholders. The checked course copies do not settle language, required template/layout details, AI-use declaration, or submission/file-name procedure; see `../06_revision_audit/08_format_rule_search_log.md`.
- **Research limits:** title and method remain provisional; the 18-paper comparison is not exhaustive. The page-group selector is a conditional experiment. No GPU pilot, PDF adapter correctness result, matched-budget runtime, or RTX 4090 feasibility result is claimed.
- **GitHub upload:** uploaded to the private [`sanyue-7/paper-research` repository](https://github.com/sanyue-7/paper-research/commit/5078c4ca1524585701fb5c5e2953fb0b8a889958), branch `main`, commit `5078c4ca1524585701fb5c5e2953fb0b8a889958`. The remote tree contains 23 PDFs (18 research-paper bodies, four course documents, one final report) and 18 structured full-text reading notes. Total PDF size is about 125 MB (119.2 MiB). Supplementary Information was not downloaded or uploaded.
