---
updated: 2026-10-27
skills: researchwrite
status: current scope; specific question and method provisional
---

# Proposal scope

- Project: Long Context Alignment in LLMs; supervisor-confirmed broad area is long-context capability development.
- Current user-confirmed direction: effective use of long-context information + evidence-preserving compression + evaluation under evidence-position/dispersion changes.
- Current working title, not frozen: Evidence-Preserving Compression for Long-Context QA: Effects of Evidence Position and Dispersion on Retention and Downstream Answer Quality.
- Deliverable: full MSc AI Dissertation Project Proposal Report, currently drafted in English in LaTeX.
- Target reader: supervisor and course assessors.
- Course limit: due 2026-11-06 23:59; no more than 20 pages. Whether references count toward the limit is unconfirmed.
- Resource planning lower bound: 1×RTX 4090, 24GB; actual school GPU availability and hours remain unverified.
- Core work should be a bounded, reproducible evaluation that can run within that single-card planning baseline. Training and large-scale benchmark sweeps are not required unless later evidence makes them essential and they still fit the resource plan.
- The previous written proposal on evidence-sufficiency calibration is historical and must not set this scope. Its 23-page PDF and claims are not the current draft base.
- Current output stage: establish a defensible question, data, compression comparisons, controlled factors, metrics, feasibility, risks, and a proposal structure before drafting a replacement report.

## Scope boundary

The proposal concerns how budgeted compression affects evidence retention and downstream information use when support location and spacing change. It does not claim to extend a model's native context window, propose a new metric by default, or promise a new compression algorithm. It is not a full reproduction of MORSE or LongAttnComp.

## Acceptance conditions

1. Research question maps to a controlled experiment.
2. Data contains usable evidence annotations or an explicit, auditable evidence construction protocol.
3. Source length and compressed token budget are held constant across matched conditions.
4. The analysis measures both evidence retained by the compressor and downstream QA use.
5. The core experiment fits the 4090 planning baseline, with measured pilot gates before the full run.
6. Novelty claims are limited to what remains after a targeted collision audit.
