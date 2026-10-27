---
updated: 2026-10-27
skills: researchwrite; nature-academic-search
status: provisional; evidence base under targeted review
---

# Research canon

## User and course constraints

- The supervisor confirmed the broad area, long-context capability development; no specific method or exact research question is confirmed.
- The current direction is user-defined as: effective use of long-context information, evidence-preserving compression, and evaluation under evidence position/dispersion.
- Proposal Report is due 2026-11-06 23:59 and is limited to 20 pages. Source: course requirements checklist, Week 2 Seminar p. 3.
- Plan resources using at least one RTX 4090 with 24GB; exact school access, duration, and scheduling remain unknown.
- The current project must not require obtaining additional GPU capacity midstream.

## Relevant literature facts

1. MORSE (arXiv:2609.27380v2, 2026-09-27) studies how permutations of the same multi-context set alter evidence retention in sequential likelihood-based compression. It uses random-order baselines and controlled pair swaps, evaluates supporting-fact recall and downstream Answer F1/EM, and reports HotpotQA, 2WikiMultiHopQA, TRUE-20 and 4×/8×/16× compression. Source: official arXiv record and body PDF; details and resource citation are in the Paper index.
2. LongAttnComp (arXiv:2606.01336v2, 2026-06-19) combines token-level chunking, a token-budget top-p compressor, positional reordering, and two-stage training. Its training data covers multiple context lengths and front/middle/end needle positions; the paper reports compressor training on 8×H200. Source: official arXiv record and body PDF.
3. KEEP-Bench (arXiv:2610.26827) evaluates whether compression preserves evidence propositions across parallel, conditional, and imbalanced evidence structures. It is a direct evidence-preservation benchmark; its conditional data card reports CC BY-NC 4.0 and says access requires login and acceptance of terms. Access remains unresolved.
4. LongPiBench (Findings ACL 2025) examines evidence position and spacing for long-context question answering. Position and spacing are established evaluation factors and cannot alone be claimed as novel.
5. HotpotQA provides sentence-level supporting facts and multi-document reasoning questions; it supports controlled evidence relocation but requires context expansion for long-input experiments. Its license is CC BY-SA 4.0.
6. QASPER provides research-paper documents, questions, answers, evidence paragraphs, and highlighted evidence; it offers natural long documents but evidence labels do not guarantee that every marked paragraph is necessary. Project exploratory validation screening found candidate counts, but those counts are not a finalized usable sample estimate.

## Current inference, not established fact

- A controlled analysis that independently varies absolute support position and inter-support spacing, then reports both compressor evidence retention and reader QA performance, may distinguish compression loss from downstream evidence-use failure.
- This is only a candidate contribution. MORSE, LongAttnComp, KEEP-Bench, and LongPiBench overlap strongly with its components; novelty is not confirmed.

## Unresolved

- Which dataset supports enough manually verified examples with usable evidence labels.
- Whether KEEP-Bench data access is available and what exact terms apply.
- Which compression method can be implemented or run reproducibly on one RTX 4090.
- The fixed source length and compression budget.
- Whether the proposed controlled position-by-spacing design is sufficiently distinct from existing order and evidence-structure studies.
- Whether the report's 20-page count includes references.

## Forbidden claims

- Do not say that evidence-preserving compression, position robustness, evidence dispersion, or downstream QA under compression is unstudied.
- Do not claim a new compressor or benchmark unless the project actually implements one and completes an audit.
- Do not equate evidence-label recall with successful answer generation.
- Do not call the current candidate a confirmed final topic until the user confirms it after data and collision review.
- Do not describe 4090 feasibility as measured; it is a planning baseline until a pilot is run.
