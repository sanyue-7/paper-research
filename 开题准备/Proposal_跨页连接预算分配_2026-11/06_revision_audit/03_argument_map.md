# Proposal v2 Argument Map

## One-sentence thesis

This proposal tests whether the span and type of answer-supporting PDF pages are associated with greater answer-quality loss under sparse prefill, and whether page-group allocation changes that loss when the multimodal input, model, KV cache, decoding path, and total sparse QK budget are held constant.

## Argument chain

1. **Applied problem:** multi-page PDF QA places visual pages and mixed text/chart/table evidence in a long prefill sequence.
2. **Established capability:** sparse prefill methods already reduce selected attention computation; dynamic and multimodal variants use head/query patterns, score estimates, or modality structure.
3. **Task-level context:** document systems already retrieve pages/evidence blocks before answer generation; these methods change the input evidence set and commonly train a retriever.
4. **Intervention distinction:** this study keeps every page and KV entry in the model input, then changes only the sparse prefill QK-connection allocation. This is narrower than generic PDF evidence retrieval.
5. **Open empirical question:** under matched connection budgets, does sparse QA loss depend on supporting-page span/evidence type, and does page-group allocation provide a measurable change beyond global score selection or simple quotas?
6. **Design:** use a pinned multi-page document benchmark; hold Qwen2.5-VL weights, page rendering, prompt, full input, dense decoding, and per-layer/head induced legal-QK-pair budget fixed. Represent the implementation in native query-group/key-column terms, with a pinned VecAttention code revision and explicit question-group/page-token mapping gates; compare dense, global sparse, uniform/random/static page controls, a conditional query-conditioned page-group arm, and an offline gold-page diagnostic only.
7. **Measurement:** answer quality is primary; evidence-page/tile coverage, selector cost, attention latency, total TTFT, and correctness are separately measured. Evidence coverage is not assumed to imply answer correctness.
8. **Decision outcomes:** (a) page-group rule improves matched-budget QA and has acceptable net cost → limited method evidence for tested setting; (b) span effect exists but rule does not help → boundary analysis only; (c) no span effect → page span alone is insufficient to explain sparse error; (d) correctness/resource gate fails → stop or narrow the implementation.

## Main research questions

- **RQ1:** Under fixed model/input and matched sparse QK budgets, is sparse-minus-dense answer-quality loss associated with the number and type of gold evidence pages after accounting for input length and page tokenization?
- **RQ2:** If the boundary-aware adapter passes correctness, does query-conditioned page-group allocation change answer quality and gold-evidence coverage relative to global score-based sparsity, uniform page quotas, and random/static controls at the same total induced legal QK pairs?
- **RQ3:** What selector overhead and end-to-end prefill cost accompany any quality change, and under what input lengths (if any) is the trade-off favorable?

## Claims intentionally excluded

- That page coverage is equivalent to answer evidence sufficiency.
- That a proposed rule is novel, optimal, or superior before experiments.
- That long-context alignment means preference/policy alignment.
- That publication hardware numbers transfer to the local target GPU.
- That the public VecAttention code already isolates exact question rows or maps PDF page IDs to key positions.
- That an oracle gold-page setting is an implementable inference method.
