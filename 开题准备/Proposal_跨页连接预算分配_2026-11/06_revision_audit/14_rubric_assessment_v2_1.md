# Proposal v2.1 rubric assessment and submission readiness

**Assessment date:** 2026-11-02  
**Basis:** V2.1 source/PDF, pinned VecAttention static code audit, 18 full-text reading notes, and the locally available course marking scheme. This is an internal estimate, not an instructor mark.

## Estimated score

| Criterion | Weight | Estimate | Reasoning |
|---|---:|---:|---|
| Problem Specification & Research Objectives | 20 | **15** | Scope, objectives, and falsifiable questions remain clear. The significance is plausible, while the independent research increment is still conditional. |
| Literature Review & Background | 20 | **14** | Eighteen cited paper bodies have structured reading notes and are compared by intervention and task. The review is not an exhaustive audit; close neighbors remain and the distinction is narrow. The code audit improves implementation grounding, not the literature-gap score. |
| Methodology & Technical Approach | 25 | **19** | The executable candidate unit now matches the pinned native query-group/key-column interface. The report defines legal-pair accounting, separates pair cost from compute-block work, logs possible question/non-question group spill, and specifies correctness gates and a fallback. The PDF adapter and hardware execution are unverified. |
| Project Planning & Feasibility | 15 | **10** | The schedule, dependencies, risks, mitigations, and Gantt-style plan are present. Feasibility remains conditional because no target RTX 4090, PDF adapter, or pilot result is available. |
| Report Quality & Presentation | 20 | **16** | The report is coherent, cited, visually checked, and exactly 20 pages including cover and references. Personal cover fields and formal course-policy checks remain outstanding. |
| **Total** | **100** | **74/100** | **Very Good band (70–84)** under the available course rubric; rough uncertainty range **70–78**. |

## Change from V2

The internal estimate changes from 73/100 to 74/100, solely from a one-point increase in Methodology & Technical Approach. V2 described query tiles that could be split at the question boundary; the pinned implementation instead shares selected key columns across pooled query groups. V2.1 aligns its candidate and budget descriptions with that interface and adds an explicit adapter gate and fallback. This makes the planned method more technically coherent, but it does not demonstrate that the adapter works, that the method is novel, or that the method improves answers.

## Submission readiness

**Can serve as a proposal-review basis:** yes.  
**Ready to submit unchanged:** no.

Fill the author name/student ID and lecturer/supervisor fields, and check the latest formal course instructions for report language, AI-use disclosure, layout, page-count treatment, file name, and submission portal. The local course copies support a 20-page maximum; this version conservatively counts cover and references. The prior status remains provisional, and no GPU or hardware feasibility claim is made.

## Method and validation boundary

The candidate is `(query group, key-token column)`. A selected key column applies to every row in its group, which may include both question and non-question rows. The question-conditioned page weights use exact question-query scores only if a custom adapter implements that path and logs the mixed-row spill. If the adapter cannot affect question-bearing groups or verify the page map, causal mask, synthetic dense/sparse behavior, and induced legal-pair budget, the page-group arm is dropped; the planned fallback is a sparse-versus-dense evidence-span boundary analysis without an exact question-row alignment claim.

The 18-paper reading set and VecAttention code audit do not prove a literature gap. No GPU pilot, model run, kernel run, PDF adapter, RTX 4090 peak memory, speed, or stability has been verified.
