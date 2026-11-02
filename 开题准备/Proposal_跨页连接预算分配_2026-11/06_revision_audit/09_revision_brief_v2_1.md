# Proposal V2.1 revision brief

**日期：** 2026-11-02  
**输入：** Proposal v2 source/PDF, research canon, claim-evidence table, argument map, section contracts, 18-paper matrix, and the official VecAttention source snapshot audited below.

## Overall assessment

The current report has a defensible problem framing and appropriately conditional novelty claims, but one central method description is more specific than the code interface currently supports. It models sparse candidates as query-tile/key-tile edges and says query groups can be split at the question-span boundary; the audited VecAttention path instead shares selected key columns across fixed-size pooled query groups. A vision-span dispatch can also leave post-vision question text on dense attention. The next revision should align the algorithm with the native index representation and describe question-span routing as a custom adapter gate, not an existing capability.

Current course-rubric estimate before revision: **73/100** (rough range 69–77; internal, not an official mark). Target status remains a supervisor-review proposal, not a verified method or final submission copy.

## Priority problems

### P0 — Correct the native sparse unit and budget definition

**Locations:** Abstract; §1.2; RQ2/H2; §§3.1–3.5; correctness gates; resource table.

Replace the generic query-tile/key-tile edge as the executable unit with the audited interface: a pooled query group and selected key-token columns, plus the same forced block set in every sparse arm. Define the primary cost as the count of causally legal scalar QK pairs induced by those indices. Report selected columns, unique 64-key compute blocks, block utilization, and latency separately. Equal token-pair count does not imply equal kernel work.

### P0 — Remove the unsupported claim of exact question-row isolation

**Locations:** Abstract; §1.2; RQ2/H2; §§3.1–3.3; correctness gates; risks.

The official path pools consecutive query rows at size 64 or 128 and reuses one selected-column list for that group. The report must state that a group may include both PDF-content and question tokens unless the custom adapter proves otherwise. The current wrapper's vision-span mode applies dense attention after `vision_end`; it cannot be used unchanged if the question follows the rendered pages and the research intervention is meant to affect question-bearing rows. Call the intervention question-conditioned only if the exact question vectors drive its score and the group-level spill is logged; call it exact question-row connectivity only after a custom boundary-aware kernel passes the stated gate.

### P0 — Make failure outcomes explicit and feasible

**Locations:** §3.6 correctness gates; §§5.4–5.5 decision rules; §6 risks and schedule.

Before any QA run, verify the pinned wrapper path, question span and q-group intersection, page-to-key-token map, causal index validity, forced-block parity, and exact induced token-pair budgets. If question-bearing groups cannot be isolated or their mixed-row spill cannot be bounded, drop the page-group method claim and report the sparse-versus-dense evidence-span boundary analysis only. This fallback must not be described as testing exact question-row alignment.

## What not to change

- Keep the topic provisional and the novelty wording conditional.
- Keep all PDF pages and all KV entries in the input; retain dense decode.
- Keep Qwen2.5-VL-7B-Instruct and the pinned MMLongBench-Doc snapshot as the planned primary setting, with hardware feasibility explicitly unverified.
- Keep answer quality as the primary outcome and coverage as a separate diagnostic.
- Keep global sparse, same-score/no-page-reward, random, uniform, static, and offline oracle controls, subject to faithful implementation and equal induced costs.

## Suggested revision order

1. Add a pinned, source-linked code audit to the evidence base.
2. Rewrite the abstract, operational definition, budget, selector and correctness gates in native q-group/key-column terms.
3. Reconcile RQ2, hypotheses, controls, stop rules, and the schedule with the adapter gate.
4. Add the code snapshot to the bibliography and verify all references.
5. Rebuild and inspect the report; keep it within 20 pages.
6. Re-score against the course rubric and update delivery status.

## Completion record — 2026-11-02

The requested V2.1 revision is complete. The editable copy and bibliography are `01_source/proposal_v2_1.tex` and `01_source/references_v2_1.bib`; `01_source/build_v2_1.ps1` builds into the isolated `04_build_v2_1/` directory so the archived V2 build is preserved. The report cites the pinned VecAttention code snapshot and now uses native `(query group, key-token column)` candidates, exact induced legal-pair accounting, separate block-work measures, explicit mixed-row spill, and the conditional adapter/fallback gates. The source snapshot establishes a code interface only; it does not establish a working PDF adapter or experiment.

The final PDF is 20 A4 pages including cover and references. MiKTeX, BibTeX, and dvipdfmx completed; there are no undefined citations/references, LaTeX errors, or overfull boxes. The rendered method page, experiment table, schedule, cover, and final bibliography page were inspected. Internal rubric estimate after revision: **74/100** (rough range 70–78; not an official mark), up one point from V2 only for better alignment between the stated method, native code interface, cost definition, and validation gate. Submission fields and course-format unknowns remain. No adapter, model, GPU, or RTX 4090 execution is claimed. See `06_revision_audit/14_rubric_assessment_v2_1.md` and `05_delivery/status_v2_1.md`.
