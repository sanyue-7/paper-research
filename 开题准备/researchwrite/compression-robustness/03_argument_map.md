---
updated: 2026-10-27
skills: researchwrite
status: provisional; pending data and collision gates
---

# Proposal argument map

## Scientific tension

Long-context QA systems compress inputs to fit a limited token budget. A compressed result can retain some highly relevant content while losing one of several necessary supporting pieces. Evidence preservation and final answer accuracy are related but not identical: the compressor may drop support, or the reader may fail to use support that remains. Existing work directly covers ordering-sensitive compression (MORSE), position-aware budget compression (LongAttnComp), evidence-structure preservation (KEEP-Bench), and position/distance effects in long-context QA (LongPiBench).

## Central research question

At a fixed source length and compression budget, how do the absolute position and inter-evidence spacing of necessary support affect evidence retention and downstream multi-hop QA across selected compression strategies?

Operationally, define normalized support positions \(p_i\), evidence-group center \(c=\mathrm{mean}(p_i)\), and mean pairwise spacing \(d=\mathrm{mean}_{i<j}|p_i-p_j|\). Position and spacing may be treated as separate factors only if matched examples exist within each position band; otherwise narrow to the factor supported by the data.

## Central thesis to test

The effect of a compression strategy may depend on where supporting evidence occurs and whether the necessary pieces are clustered or dispersed; measuring both retained support and downstream answers can identify whether errors arise during compression or reading.

## Supporting arguments

1. **Evidence placement is controllable.** Sentence/paragraph support annotations in candidate datasets may allow matched examples in which the same evidence and distractors are rearranged. Limitation: labels may contain redundant or incomplete evidence.
2. **Evidence retention is a distinct observable outcome.** Supporting-fact or evidence-paragraph recall measures what survived compression, while answer EM/F1 measures downstream task utility. Limitation: neither alone establishes causal mechanism; oracle-evidence and full-context references are needed.
3. **Compression methods may respond differently to layout.** MORSE shows order-sensitive evidence retention; LongAttnComp includes position reordering and budget selection. Limitation: the proposed factors are close to those works and require a final collision audit.
4. **A bounded evaluation is resource-feasible in principle.** A single model, one fixed length, one fixed budget, few representative extractive methods, and a pilot can bound the work. Limitation: single-card feasibility is unmeasured.

## Counterarguments and responses

- **The question is already covered by MORSE.** MORSE directly studies ordering and evidence retention with downstream QA. The candidate must distinguish systematic absolute position × evidence spacing from permutation search; otherwise reframe as a replication with a clearly stated extension.
- **The experiment only measures retrieval, not long-context understanding.** The proposal should state that the method concerns compression-mediated information access and reader use, not native-window expansion.
- **Evidence labels are not gold necessity.** Manually audit a subset and include an oracle-evidence condition; report annotation limitations.
- **Synthetic padding makes the context artificial.** Prefer a natural long-document dataset if enough validated cases exist; if not, explicitly limit causal results to controlled constructed contexts.
- **The compressor may use labels or exceed budget.** Keep gold support labels out of practical method inputs, account for every token, and report oracle selection only as an upper bound.

## Final move for the reader

The proposal should establish a narrow, testable robustness evaluation rather than announce a new compression algorithm. It should show that data, layout interventions, retention metrics, reader outcomes, baselines, resource estimates, and stop conditions form one closed experimental loop.
