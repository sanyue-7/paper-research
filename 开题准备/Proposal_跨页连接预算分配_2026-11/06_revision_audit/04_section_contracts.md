# Proposal v2 Section Contracts

| Report section | Purpose | Allowed claims | Forbidden / validation requirements |
|---|---|---|---|
| Title / Abstract | Name the operational object, stage, task, and study type. | Query-to-evidence page alignment during sparse prefill; matched-budget study. | Do not claim a new method or proven efficiency. Define “alignment” in the abstract. |
| Background | Explain long PDF multimodal context and sparse attention cost. | Cite measured prior results with model/stage qualifiers. | No unsupported claim that all QA failures come from attention or context length. |
| Literature review | Synthesize the field by intervention and stage. | Four families: sparse prefill masks; multimodal masks/kernels; pre-answer retrieval; KV retention/decode. | Do not list papers without contrasts; do not say “no prior work” after this corpus. |
| Gap / motivation | State the conditional empirical distinction. | Same-model full-input sparse QK mask vs retrieval/eviction; evidence page span as a factor under matched budget. | “No one has studied” or “first” requires a broader dated search and must not be inferred from 18 papers. |
| RQs / hypotheses | Make each question observable and falsifiable. | Associations, paired method differences, net costs. | No promise the proposed allocation improves scores. Distinguish hypothesis from known fact. |
| Methods | Specify input, page-token mapping, score, legal mask, budget, controls, selector, stopping criteria. | Detailed planned algorithm if each operation is implementable. | Gold page labels cannot enter a deployable selector. All methods must share exact budget/prompt/KV/decode. |
| Evaluation | Measure answer, evidence, correctness, and cost separately. | Frozen evaluator, document-level holdout, evidence-span/type strata. | Do not use evidence coverage as answer-quality proxy; no unpaired comparison across contexts/hardware. |
| Feasibility / risk | Separate known setup from future validation. | Literature/code inspection done; GPU runtime unknown; pilot after approval. | No “fits 4090” based on paper reports. State condition and fallback if mask mapping fails. |
| Outcomes / contribution | State bounded possible outcomes and contribution level. | Matched-budget result, boundary characterization, conditional method evidence. | Do not guarantee a positive result or novelty. |
| Schedule / references / format | Show milestones and reproducibility. | <=20 page report; consistent reference style; current author placeholders where identities unknown. | Verify latest language/AI declaration/template instructions and final page-count convention. |
